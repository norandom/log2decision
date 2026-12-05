//! A saved candidate reopens in another server and allocates there as here.

use super::*;

#[test]
fn a_saved_candidate_reopens_in_another_server_and_allocates_there_as_here() {
    let entries = auth_entries();
    let universe = oracle(&entries, ".log");
    let options = options(&universe);
    let first = Host::new(&entries, options.clone());
    let sets = reduce(&first);
    let named = json!({"a": sets.a, "b": sets.b, "c": sets.c});
    let regions_here = first.ok(
        "triager_inspect",
        json!({"v": 1, "handle": sets.d, "view": "regions", "sets": named}),
    );
    let records_here = first.all_records(&sets.d, named.clone(), 7);
    let sibling = |host: &Host, snapshot: &str, d: &str, c: &str, is: Value| -> Value {
        host.ok(
            "triager_compose",
            json!({"v": 1, "mode": "view", "snapshot": snapshot, "scope": d,
                   "sets": {"d": d, "c": c}, "expr": {"intersection": ["d", is]}}),
        )
    };
    let recommended_here = sibling(&first, &sets.snapshot, &sets.d, &sets.c, json!("c"));
    let unknown_here = sibling(
        &first,
        &sets.snapshot,
        &sets.d,
        &sets.c,
        json!({"state": {"set": "c", "is": "not_evaluated"}}),
    );
    let saved = first.ok(
        "triager_save",
        json!({"v": 1, "handle": sets.d, "sets": {"c": sets.c}, "idempotency_key": "hunt-one"}),
    );
    let receipt = saved["receipt"].as_str().unwrap().to_string();
    assert_eq!(saved["kind"], "candidate");
    assert_eq!(
        saved["retained"]["distinct_originals"],
        records_here.len() as u64
    );
    assert_eq!(saved["retained"]["sets"], 4);
    assert!(saved["contains"].as_array().unwrap().len() > 5);
    assert!(
        saved["excludes"]
            .as_array()
            .unwrap()
            .contains(&json!("source text and excerpts"))
    );
    assert_eq!(saved["recipe"]["replayable"], true);
    // A second save of the same view is the same receipt; one without C is another.
    let again = first.ok(
        "triager_save",
        json!({"v": 1, "handle": sets.d, "sets": {"c": sets.c}}),
    );
    assert_eq!(again["receipt"], saved["receipt"]);
    assert_eq!(again["cost"]["receipt_published"], false);
    let without = first.ok("triager_save", json!({"v": 1, "handle": sets.d}));
    assert_ne!(without["receipt"], saved["receipt"]);
    assert_eq!(without["retained"]["sets"], 3);
    // The receipt holds no host path and no text of the source.
    let text = std::fs::read_to_string(
        first
            .dir
            .path()
            .join("receipts")
            .join(format!("{receipt}.receipt")),
    )
    .unwrap();
    let root = first.dir.path().to_string_lossy().replace('\\', "\\\\");
    assert!(!text.contains(&root), "a host path in the receipt");
    for original in &universe {
        assert!(!text.contains(&format!("\"{}\"", original.text)));
    }
    let here = allocate(&first, &sets.snapshot, &sets.d, &sets.c);
    let here_set = work_set(&first, here["set"].as_str().unwrap());

    // A second server reopens the candidate: no source read, no score, no file.
    let second = second(&first, &options);
    let opened = second.ok("triager_open", json!({"v": 1, "receipt": receipt}));
    assert_eq!(opened["kind"], "candidate");
    assert_eq!(opened["saved_as"], sets.d);
    assert_eq!(opened["origin"]["snapshot"], sets.snapshot);
    assert_eq!(
        opened["origin"]["distinct_originals"],
        universe.len() as u64
    );
    let snapshot = opened["snapshot"].as_str().unwrap().to_string();
    let reopened = |saved_as: &str| -> String {
        opened["sets"]
            .as_array()
            .unwrap()
            .iter()
            .find(|set| set["saved_as"] == saved_as)
            .unwrap_or_else(|| panic!("{saved_as} in {opened}"))["handle"]
            .as_str()
            .unwrap()
            .to_string()
    };
    let (a, b, c, d) = (
        reopened(&sets.a),
        reopened(&sets.b),
        reopened(&sets.c),
        reopened(&sets.d),
    );
    assert_eq!(opened["set"], d);
    // The source, the saved counts and the coverage of every set, as they were saved.
    let opened_here = first.ok(
        "triager_inspect",
        json!({"v": 1, "handle": sets.snapshot, "view": "overview"}),
    );
    let mut source_there = opened["source"].clone();
    source_there.as_object_mut().unwrap().remove("attached");
    assert_eq!(source_there, opened_here["artifact"]["source"]);
    assert_eq!(
        opened["origin"]["revision"],
        opened_here["artifact"]["revision"]
    );
    for (here, there) in [(&sets.c, &c), (&sets.d, &d)] {
        let made = first.ok(
            "triager_inspect",
            json!({"v": 1, "handle": here, "view": "overview"}),
        );
        let kept = second.ok(
            "triager_inspect",
            json!({"v": 1, "handle": there, "view": "overview"}),
        );
        assert_eq!(
            kept["artifact"]["retained_from"]["counts"],
            made["artifact"]["counts"]
        );
        assert_eq!(
            kept["artifact"]["retained_from"]["occurrence_counts"],
            made["artifact"]["occurrence_counts"]
        );
        assert_eq!(
            kept["artifact"]["retained_from"]["revision"],
            made["artifact"]["revision"]
        );
        assert_eq!(
            kept["artifact"]["saved_coverage"],
            made["artifact"]["coverage"]
        );
    }
    let activity = second.activity(&snapshot);
    for counter in [
        "archive_scans",
        "bytes_unpacked",
        "rows_scored",
        "scorer_loads",
        "membership_reads",
        "rows_encoded",
        "genai_rows_issued",
        "genai_rows_submitted",
    ] {
        assert_eq!(activity[counter], 0, "{counter}: {activity}");
    }
    assert_eq!(activity["receipts_opened"], 1);
    let renamed = json!({"a": a, "b": b, "c": c});
    let regions_there = second.ok(
        "triager_inspect",
        json!({"v": 1, "handle": d, "view": "regions", "sets": renamed}),
    );
    for field in ["regions", "unknown_regions", "unknown", "complete"] {
        assert_eq!(regions_there[field], regions_here[field], "{field}");
    }
    let records_there = second.all_records(&d, renamed.clone(), 5);
    assert_eq!(records_there, records_here);
    // The evidence the receipt retains: the score and its producer, a membership not
    // evaluated with its reason; an excerpt only from the registered source (3.2).
    let row = &records_here[0]["id"];
    let evidence = second.ok(
        "triager_inspect",
        json!({"v": 1, "handle": d, "view": "evidence", "record": row, "sets": renamed}),
    );
    let explained = evidence["explanation"].as_array().unwrap();
    assert!(explained[1]["score"].is_number(), "{evidence}");
    assert_eq!(explained[1]["producer"]["kind"], "score");
    assert!(
        evidence["excerpt_estimate"]["requires"]
            .as_str()
            .unwrap()
            .contains("registered source"),
        "{evidence}"
    );
    assert_eq!(
        opened["source"]["attached"]["as"], "ref private",
        "{opened}"
    );
    assert_eq!(opened["capabilities"]["excerpts"], true);
    // The excerpt of the reopened record is the one the first server reads: one read
    // of the registered archive, checked against the receipt's SHA-256.
    let excerpt_here = first.ok(
        "triager_inspect",
        json!({"v": 1, "handle": sets.d, "view": "evidence", "record": row,
               "projection": ["id", "excerpt"]}),
    );
    let excerpt_there = second.ok(
        "triager_inspect",
        json!({"v": 1, "handle": d, "view": "evidence", "record": row,
               "projection": ["id", "excerpt"]}),
    );
    assert_eq!(
        excerpt_there["excerpt"], excerpt_here["excerpt"],
        "{excerpt_there}"
    );
    assert!(
        excerpt_there["excerpt"]["text"].is_string(),
        "{excerpt_there}"
    );
    assert_eq!(second.activity(&snapshot)["archive_scans"], 1);
    // The sibling views under the reopened D: recommended and unknown, as here.
    let recommended = sibling(&second, &snapshot, &d, &c, json!("c"));
    let unknown = sibling(
        &second,
        &snapshot,
        &d,
        &c,
        json!({"state": {"set": "c", "is": "not_evaluated"}}),
    );
    for (there, here) in [(&recommended, &recommended_here), (&unknown, &unknown_here)] {
        assert_eq!(there["counts"], here["counts"]);
        assert_eq!(there["occurrence_counts"], here["occurrence_counts"]);
        assert_eq!(there["parent"], d);
    }
    // Allocated once from the reopened D: the work set allocated from D here.
    let there = allocate(&second, &snapshot, &d, &c);
    let f = there["set"].as_str().unwrap().to_string();
    assert_eq!(work_set(&second, &f), here_set);
    // What reads the source is refused by name, and changes nothing.
    for (tool, args) in [
        (
            "triager_select",
            json!({"v": 1, "scope": snapshot, "producer": {"kind": "score", "model": "sum",
                   "top_k": 3, "ties": "record_id_ascending"}}),
        ),
        (
            "triager_select",
            json!({"v": 1, "scope": snapshot, "producer": {"kind": "membership", "ref": "c"}}),
        ),
        (
            "triager_refine",
            json!({"v": 1, "set": b, "action": {"kind": "patterns"}}),
        ),
    ] {
        let (code, message) = second.err(tool, args);
        assert_eq!(code, "source_not_retained", "{tool}: {message}");
        assert!(message.contains(&receipt), "{message}");
    }
    assert_eq!(second.activity(&snapshot)["archive_scans"], 1);

    // The final work set saved by the second server reopens in a third one: the same
    // ordered IDs, slots, reasons and deferred counts.
    let final_receipt = second.ok("triager_save", json!({"v": 1, "handle": f}));
    assert_eq!(final_receipt["kind"], "final");
    let third = second_of(&first, &options);
    let opened = third.ok(
        "triager_open",
        json!({"v": 1, "receipt": final_receipt["receipt"]}),
    );
    assert_eq!(opened["kind"], "final");
    let reopened_f = opened["set"].as_str().unwrap();
    assert_eq!(work_set(&third, reopened_f), here_set);
    let audited = &here_set["ids"][here_set["ids"].as_array().unwrap().len() - 1];
    let explained = third.ok(
        "triager_inspect",
        json!({"v": 1, "handle": reopened_f, "view": "evidence", "record": audited}),
    );
    assert_eq!(
        explained["explanation"][0]["allocation"]["allocation"],
        "audit"
    );
    let third_snapshot = opened["snapshot"].as_str().unwrap();
    assert_eq!(third.activity(third_snapshot)["archive_scans"], 0);
    assert_eq!(third.activity(third_snapshot)["rows_scored"], 0);
}
