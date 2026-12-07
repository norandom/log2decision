//! Requirements 2.2 and 3.3: the evidence of every producer and the model judgments
//! survive a receipt.

use super::*;

/// A saved policy report as `l2d triage` writes one with an incompatible profile: every
/// decision is routed to review as unsupported, and the first three hold slots of the
/// policy's own allocation, so that the route codes of the records differ.
pub(super) fn policy_report(source_path: &str, content_sha256: &Value, decided: &[&Orig]) -> Value {
    let mut rows: Vec<(String, &Orig)> = decided
        .iter()
        .map(|original| (l2d_store::log_id(source_path, &original.text), *original))
        .collect();
    rows.sort_by(|a, b| a.0.cmp(&b.0));
    let decisions: Vec<Value> = rows
        .iter()
        .enumerate()
        .map(|(index, (id, original))| {
            json!({
                "input": {"id": id, "text": original.text, "group": null},
                "score": {"kind": "mark-set", "revision": "rev-1",
                          "comparison_class_assumed": true,
                          "diagnostic_ratio": 0.75, "actionable_ratio": null},
                "vector": null, "queue": "Review", "reason": "Unsupported",
                "explanation": "incompatible exploration profile; actionable ratio withheld",
                "allocation": match index { 0 => json!("UnknownConflict"),
                                            1 | 2 => json!("General"), _ => Value::Null },
            })
        })
        .collect();
    let entries = vec!["*.log".to_string()];
    let zip = l2d_core::ZipInputSettings {
        entries: entries.clone(),
        ..l2d_core::ZipInputSettings::default()
    };
    json!({
        "format": 1,
        "query_source": {
            "path": source_path,
            "content_sha256": content_sha256,
            "archive_entries": entries,
            "interpretation": l2d_core::marks::InputInterpretation::archive(&zip),
        },
        "policy": {
            "version": "test-v1", "selection_provenance": "synthetic test", "low": 0.2, "high": 0.8,
            "corroboration": 1,
            "reach": {"radius": 0.2, "top_k": 2, "minimum_labelled_support": 1,
                      "expected_profile": "expected"},
            "require_calibration": false, "review_budget": 4, "unknown_slots": 1,
            "audit_slots": 1, "audit_seed": 5
        },
        "eligibility": l2d_decide::policy::ELIGIBILITY,
        "allocation_rule": l2d_decide::policy::ALLOCATION,
        "scorer_revision": "rev-1", "evidence_revision": "history-v1",
        "actual_profile": "incompatible",
        "calibration": "Missing",
        "qualification": "Exploratory; qualification incomplete. Policy mechanics and local support do not establish deployment quality.",
        "decisions": decisions,
        "unknown": {"configured": 1, "selected": 1, "unused": 0},
        "general": {"configured": 2, "selected": 2, "unused": 0},
        "audit": {"configured": 1, "selected": 0, "unused": 1},
        "deferred": decided.len() - 3
    })
}

/// What an explanation says of a record that a receipt must keep: the state and its
/// reason, the Venn route, the distance, the pattern, and the model judgments.
fn kept_evidence(explained: &Value) -> Value {
    json!({
        "state": explained["state"],
        "reason": explained["reason"],
        "venn": explained["venn"],
        "distance": explained["distance"],
        "pattern": explained["pattern"],
        "matched": explained["matched"],
        "outcome": explained["recommendation"]["outcome"],
        "judgments": explained["recommendation"]["judgments"],
    })
}

/// Requirements 2.2 and 3.3: the evidence of every producer survives a receipt. A view
/// saved with a Venn C, a pattern set, a neighbour set and an issued-batch C beside it
/// reopens in another server with the same Venn routes (from the f32 route codes), the
/// same distances and pattern membership, and the same model judgments with their
/// reasons, the caller-reported model and prompt revision; nothing is inferred again,
/// and the recipe says why it cannot be replayed.
#[test]
fn producer_evidence_and_model_judgments_survive_a_receipt() {
    let entries = auth_entries();
    let universe = oracle(&entries, ".log");
    let options = HostOptions {
        policies: vec!["v1".into()],
        ..options(&universe)
    };
    let first = Host::new(&entries, options.clone());
    let opened = first.open("private");
    let snapshot = opened["snapshot"].as_str().unwrap().to_string();
    let path = first.dir.path().join("private.zip");
    // Decisions over the members of B only, so that the ones the policy allocated are
    // among the records the saved view retains, whatever order their IDs take.
    let decided: Vec<&Orig> = universe
        .iter()
        .filter(|original| original.text.contains("login failed"))
        .step_by(2)
        .collect();
    std::fs::write(
        first.dir.path().join("policy-v1.json"),
        policy_report(
            &path.to_string_lossy(),
            &opened["source"]["content_sha256"],
            &decided,
        )
        .to_string(),
    )
    .unwrap();
    let venn = first.ok(
        "triager_select",
        json!({"v": 1, "scope": snapshot, "producer": {
            "kind": "recommend", "method": "venn", "policy": "v1",
            "membership": "investigate_or_review"}}),
    )["set"]
        .clone();
    let b = first.select_filter(&snapshot, "literal", "login failed")["set"].clone();
    let members: Vec<String> = ids(&first.all_records(b.as_str().unwrap(), json!({}), 100));
    let refinement = first.ok(
        "triager_refine",
        json!({"v": 1, "set": b, "action": {"kind": "patterns"}}),
    );
    let pattern = first.ok(
        "triager_select",
        json!({"v": 1, "scope": snapshot, "producer": {
            "kind": "filter", "syntax": "pattern", "refinement": refinement["refinement"],
            "pattern": refinement["patterns"][0]["pattern"]}}),
    )["set"]
        .clone();
    let near = first.ok(
        "triager_refine",
        json!({"v": 1, "refinement": refinement["refinement"], "action": {
            "kind": "neighbours", "exemplar": members[2], "method": "character_trigram",
            "top_k": 7, "radius": 0.7}}),
    )["set"]
        .clone();
    let issue = |producer: Value| {
        let mut producer = producer;
        producer["kind"] = json!("recommend");
        producer["method"] = json!("issued_batch");
        first.ok(
            "triager_select",
            json!({"v": 1, "scope": b, "producer": producer}),
        )
    };
    let batch = issue(json!({"action": "issue", "limit": 6}));
    let issued: Vec<String> = batch["records"]
        .as_array()
        .unwrap()
        .iter()
        .map(|record| record["id"].as_str().unwrap().to_string())
        .collect();
    issue(
        json!({"action": "submit", "batch": batch["batch"], "expected_revision": 1,
                 "model": "dev/model@1", "prompt_revision": "p1",
                 "items": [{"id": issued[0], "outcome": "recommend", "reason": "repeated failures"},
                           {"id": issued[1], "outcome": "pass", "reason": "a known user"},
                           {"id": issued[3], "outcome": "abstain"}]}),
    );
    let judged = issue(json!({"action": "collect"}))["set"].clone();
    let view = first.ok(
        "triager_compose",
        json!({"v": 1, "mode": "view", "snapshot": snapshot, "sets": {"b": b}, "expr": "b"}),
    )["view"]
        .clone();
    let sets = json!({"v": venn, "p": pattern, "n": near, "c": judged});
    let evidence = |host: &Host, handle: &Value, sets: &Value, record: &str| -> Vec<Value> {
        let read = host.ok(
            "triager_inspect",
            json!({"v": 1, "handle": handle, "view": "evidence", "record": record,
                   "sets": sets}),
        );
        read["explanation"].as_array().unwrap()[1..]
            .iter()
            .map(kept_evidence)
            .collect()
    };
    let here: Vec<Vec<Value>> = members
        .iter()
        .map(|record| evidence(&first, &view, &sets, record))
        .collect();
    // The fixture reaches every kind of evidence the receipt must keep.
    let flat: Vec<&Value> = here.iter().flatten().collect();
    assert!(
        flat.iter()
            .any(|kept| kept["venn"]["allocation"] == "general")
    );
    assert!(
        flat.iter()
            .any(|kept| kept["venn"]["deferred_by_policy"] == true)
    );
    assert!(flat.iter().any(|kept| kept["distance"].is_number()));
    assert!(flat.iter().any(|kept| kept["matched"] == true));
    assert!(
        flat.iter()
            .any(|kept| kept["judgments"][0]["reason"] == "repeated failures")
    );
    assert!(flat.iter().any(|kept| kept["outcome"] == "omitted"));

    let saved = first.ok(
        "triager_save",
        json!({"v": 1, "handle": view, "sets": {"v": venn, "p": pattern, "n": near, "c": judged}}),
    );
    assert_eq!(saved["recipe"]["replayable"], false);
    assert!(
        saved["recipe"]["reason"]
            .as_str()
            .unwrap()
            .contains("model client's judgments"),
        "{saved}"
    );
    assert!(
        saved["contains"]
            .as_array()
            .unwrap()
            .iter()
            .any(|item| item.as_str().unwrap().starts_with("model judgments"))
    );

    let second = second(&first, &options);
    let reopened = second.ok("triager_open", json!({"v": 1, "receipt": saved["receipt"]}));
    assert_eq!(reopened["recipe"]["replayable"], false);
    let handle = |saved_as: &Value| -> Value {
        reopened["sets"]
            .as_array()
            .unwrap()
            .iter()
            .find(|set| set["saved_as"] == *saved_as)
            .unwrap()["handle"]
            .clone()
    };
    let sets_there = json!({"v": handle(&venn), "p": handle(&pattern), "n": handle(&near),
                            "c": handle(&judged)});
    let view_there = handle(&view);
    let there: Vec<Vec<Value>> = members
        .iter()
        .map(|record| evidence(&second, &view_there, &sets_there, record))
        .collect();
    assert_eq!(there, here);
    // The run of the judgments, as it was reported.
    let read = second.ok(
        "triager_inspect",
        json!({"v": 1, "handle": view_there, "view": "evidence", "record": issued[0],
               "sets": {"c": handle(&judged)}}),
    );
    let run = &read["explanation"][1]["recommendation"]["run"];
    assert_eq!(run["model"], "dev/model@1");
    assert_eq!(run["prompt_revision"], "p1");
    assert_eq!(run["model_identity"], "caller-reported");
    assert_eq!(
        read["explanation"][1]["recommendation"]["kind"],
        "model suggestion; not a reviewed outcome"
    );
    let activity = second.activity(reopened["snapshot"].as_str().unwrap());
    for counter in [
        "archive_scans",
        "rows_scored",
        "rows_encoded",
        "genai_rows_issued",
        "genai_rows_submitted",
    ] {
        assert_eq!(activity[counter], 0, "{counter}");
    }
    // The receipt saved again from the reopened sets keeps the same judgments.
    let again = second.ok(
        "triager_save",
        json!({"v": 1, "handle": view_there, "sets": sets_there}),
    );
    let third = second_of(&first, &options);
    let reopened = third.ok("triager_open", json!({"v": 1, "receipt": again["receipt"]}));
    let handle = |saved_as: &Value| -> Value {
        reopened["sets"]
            .as_array()
            .unwrap()
            .iter()
            .find(|set| set["saved_as"] == *saved_as)
            .unwrap()["handle"]
            .clone()
    };
    let sets_third = json!({"v": handle(&sets_there["v"]), "p": handle(&sets_there["p"]),
                            "n": handle(&sets_there["n"]), "c": handle(&sets_there["c"])});
    let again_there: Vec<Vec<Value>> = members
        .iter()
        .map(|record| evidence(&third, &handle(&view_there), &sets_third, record))
        .collect();
    assert_eq!(again_there, here);
}
