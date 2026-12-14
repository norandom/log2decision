//! Check disk-backed drilldown and review
//! of issued pattern batches.

use super::*;

/// Triager task 1.3 through the real server, on the small archive: the reduction
/// with its relation, membership and scores kept on disk (`--tables-on-disk`,
/// deduplication forced to disk, another batch size) is the reduction with them in
/// memory; a registered membership stands in for C with its unknown states; and
/// thirty warm interactions on the prepared sets read no source and score nothing.
/// `tools/triager-scale` runs the same checks on the multi-million fixture.
#[test]
fn an_mcp_client_drills_prepared_sets_on_disk_as_in_memory_without_another_read() {
    let scratch = fitted("drill");
    let entries = web_entries();
    let archive = scratch.archive("logs.zip", &entries);
    // The stand-in for C: of the originals of the first entry, by first occurrence,
    // a quarter each is in, out, abstained and not assessed.
    let mut seen = std::collections::HashSet::new();
    let mut membership = String::new();
    let mut assessed = [0u64; 3];
    for (line, text) in entries[0].1.iter().enumerate() {
        if !seen.insert(text.as_str()) || seen.len() % 4 == 3 {
            continue;
        }
        let outcome = seen.len() % 4;
        assessed[outcome] += 1;
        let state = ["in", "out", "abstain"][outcome];
        membership.push_str(&format!(
            "{}\n",
            json!({"id": record_id(line as u64 + 1), "state": state})
        ));
    }
    std::fs::write(scratch.path("c.jsonl"), membership).unwrap();
    let source = format!("logs={archive}");
    let registered = format!("c={}", scratch.arg("c.jsonl"));

    let mut outcomes = Vec::new();
    for on_disk in [false, true] {
        let mut args = vec![
            "--source",
            source.as_str(),
            "--membership",
            registered.as_str(),
        ];
        let mut global = vec!["--memory-limit", "512MB"];
        if on_disk {
            args.extend(["--tables-on-disk", "--dedup-set-texts", "20"]);
            global.extend(["--batch-rows", "64"]);
        }
        let mut client = Client::spawn(&scratch, &global, &args);
        let opened = client.ok(
            "triager_open",
            json!({"v": 1, "source": {"ref": "logs", "entries": ["*.log"]}}),
        );
        let snapshot = opened["snapshot"].as_str().unwrap().to_string();
        assert_eq!(opened["cost"]["index_on_disk"], on_disk);
        assert_eq!(opened["cost"]["dedup_on_disk"], on_disk);
        assert!(opened["cost"]["bytes_unpacked"].as_u64().unwrap() > 0);
        let a = client.ok(
            "triager_select",
            json!({"v": 1, "scope": snapshot, "producer": {
                "kind": "score", "model": "web", "top_k": 25, "ties": "record_id_ascending"}}),
        );
        let b = client.ok(
            "triager_select",
            json!({"v": 1, "scope": snapshot,
                   "producer": {"kind": "filter", "syntax": "glob", "query": "*login*"}}),
        );
        let c = client.ok(
            "triager_select",
            json!({"v": 1, "scope": snapshot, "producer": {"kind": "membership", "ref": "c"}}),
        );
        assert_eq!(c["counts"]["in"], assessed[0]);
        assert_eq!(c["counts"]["out"], assessed[1]);
        assert_eq!(c["coverage"]["reasons"][0]["reason"], "abstained");
        assert_eq!(
            c["coverage"]["reasons"][0]["distinct_originals"],
            assessed[2]
        );
        assert_eq!(
            c["coverage"]["reasons"][1]["reason"],
            "outside_producer_coverage"
        );
        let sets = json!({"a": a["set"], "b": b["set"], "c": c["set"]});
        let d = client.ok(
            "triager_compose",
            json!({"v": 1, "mode": "view", "snapshot": snapshot, "sets": sets,
                   "expr": {"difference": ["a", "b"]}}),
        );
        for made in [&a, &b, &c, &d] {
            assert_eq!(made["cost"]["tables_on_disk"], on_disk, "{made}");
            assert!(made["cost"]["server_process_peak_bytes"].is_u64() || !cfg!(windows));
        }
        assert_eq!(a["cost"]["dedup_on_disk"], on_disk);
        assert_eq!(a["cost"]["spilled_bytes"].as_u64().unwrap() > 0, on_disk);

        // Warm: the overlap with its unknown combinations, pages, a row, another
        // rule of the prepared scorer. Nothing of it reads the source.
        let before = client.activity(&snapshot);
        let d_view = d["view"].as_str().unwrap().to_string();
        let mut interactions = 0;
        let mut regions = Value::Null;
        let mut rows = Vec::new();
        for round in 0..6 {
            regions = client.ok(
                "triager_inspect",
                json!({"v": 1, "handle": snapshot, "view": "regions", "sets": sets}),
            );
            assert_eq!(regions["regions"].as_array().unwrap().len(), 8);
            assert!(!regions["unknown_regions"].as_array().unwrap().is_empty());
            rows = client.records(&d_view, sets.clone());
            let page = client.ok(
                "triager_inspect",
                json!({"v": 1, "handle": c["set"], "view": "records", "limit": 3 + round}),
            );
            assert_eq!(page["cost"]["archive_scans"], 0);
            let evidence = client.ok(
                "triager_inspect",
                json!({"v": 1, "handle": d_view, "view": "evidence", "record": rows[0]["id"],
                       "sets": sets}),
            );
            assert!(evidence["explanation"][1]["rank"].is_u64(), "{evidence}");
            let derived = client.ok(
                "triager_select",
                json!({"v": 1, "scope": snapshot, "producer": {
                    "kind": "score", "model": "web", "top_k": 10 + round,
                    "ties": "record_id_ascending"}}),
            );
            assert_eq!(derived["cost"]["archive_scans"], 0, "{derived}");
            assert_eq!(derived["cost"]["rows_scored"], 0, "{derived}");
            assert_eq!(derived["cost"]["reused"]["set"], a["set"]);
            interactions += 5;
        }
        assert!(interactions >= 30);
        let after = client.activity(&snapshot);
        for counter in ["archive_scans", "bytes_unpacked", "rows_scored"] {
            assert_eq!(after[counter], before[counter], "{counter}");
        }
        outcomes.push(json!({
            "counts": opened["counts"],
            "revisions": [a["revision"], b["revision"], c["revision"], d["revision"]],
            "counts_of": [a["counts"], b["counts"], c["counts"], d["counts"]],
            "regions": regions["regions"], "unknown_regions": regions["unknown_regions"],
            "rows": rows,
        }));
        client.close();
    }
    assert_eq!(outcomes[1], outcomes[0], "on disk and in memory");
}

/// Triager task 2.1 through the real binary: a development client on an explicit
/// public fixture lists the patterns `l2d discover search` builds, takes one as a
/// set, and plays the model client of the issued-batch protocol with a partial, a
/// duplicate and a foreign submission. The private registration of the same archive
/// cannot be opened, so nothing of it can be issued.
#[test]
fn an_mcp_client_on_a_public_fixture_refines_patterns_and_submits_to_issued_batches() {
    let scratch = Scratch::new("drill");
    let entries = web_entries();
    let archive = scratch.archive("logs.zip", &entries);
    // The existing command path on the same archive, entry filter and query.
    let seed = scratch.arg("seed");
    let searched = scratch.run(&[
        "discover",
        "search",
        "--input",
        &archive,
        "--entry",
        "*.log",
        "--glob",
        "*login*",
        "--name",
        "triager",
        "--max-members",
        "100000",
        "--out",
        &seed,
    ]);
    assert_eq!(
        searched.status.code(),
        Some(0),
        "{}",
        support::diagnostics(&searched)
    );
    let native: Value = serde_json::from_slice(
        &std::fs::read(scratch.path("seed").join("refinement.json")).unwrap(),
    )
    .unwrap();
    let native_groups = native["groups"].as_array().unwrap();
    assert!(native_groups.len() >= 2, "{}", native_groups.len());

    let source = format!("logs={archive}");
    let fixture = format!("fixture={archive}");
    let mut client = Client::spawn(
        &scratch,
        &["--memory-limit", "1GB"],
        &[
            "--disclosure",
            "public-development",
            "--source",
            &source,
            "--public-fixture",
            &fixture,
            "--evidence-allowance-bytes",
            "4096",
        ],
    );
    let listed = client.request("tools/list", json!({}));
    let names: Vec<&str> = listed["result"]["tools"]
        .as_array()
        .unwrap()
        .iter()
        .map(|tool| tool["name"].as_str().unwrap())
        .collect();
    assert!(names.contains(&"triager_refine"), "{names:?}");
    let (refused, is_error) =
        client.tool("triager_open", json!({"v": 1, "source": {"ref": "logs"}}));
    assert!(is_error);
    assert_eq!(refused["error"]["code"], "disclosure_refused");
    let opened = client.ok(
        "triager_open",
        json!({"v": 1, "source": {"ref": "fixture", "entries": ["*.log"]}}),
    );
    let snapshot = opened["snapshot"].clone();
    let b = client.ok(
        "triager_select",
        json!({"v": 1, "scope": snapshot,
               "producer": {"kind": "filter", "syntax": "glob", "query": "*login*"}}),
    );
    let members = b["counts"]["in"].as_u64().unwrap();
    assert_eq!(members, native["rows"].as_array().unwrap().len() as u64);

    // The refinement is the one the command saved, revision for revision.
    let p = client.ok(
        "triager_refine",
        json!({"v": 1, "set": b["set"], "action": {"kind": "patterns"}}),
    );
    assert_eq!(p["revision"], native["revision"], "{p}");
    assert_eq!(p["groups"], native_groups.len() as u64);
    let first = native_groups[0]["id"].as_u64().unwrap();
    let selected = client.ok(
        "triager_select",
        json!({"v": 1, "scope": snapshot, "producer": {
            "kind": "filter", "syntax": "pattern", "refinement": p["refinement"],
            "pattern": first}}),
    );
    let mut expected: Vec<String> = native["rows"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|row| row["pattern"] == first)
        .map(|row| record_id(row["member"]["value"].as_u64().unwrap()))
        .collect();
    expected.sort();
    assert_eq!(
        ids(&client.records(selected["set"].as_str().unwrap(), json!({}))),
        expected
    );
    assert_eq!(selected["counts"]["out"], members - expected.len() as u64);

    // The model client: one batch, a duplicate and a foreign submission refused
    // whole, a partial one taken.
    let issued = |producer: Value| {
        let mut producer = producer;
        producer["kind"] = json!("recommend");
        producer["method"] = json!("issued_batch");
        json!({"v": 1, "scope": b["set"], "producer": producer})
    };
    let batch = client.ok(
        "triager_select",
        issued(json!({"action": "issue", "limit": 4, "projection": ["excerpt"]})),
    );
    let records = batch["records"].as_array().unwrap();
    assert_eq!(records.len(), 4);
    assert!(
        records
            .iter()
            .all(|record| record["excerpt"].as_str().unwrap().contains("login"))
    );
    assert_eq!(batch["disclosure"]["source_class"], "public_fixture");
    let disclosed = batch["disclosure"]["excerpt_bytes"].as_u64().unwrap();
    assert_eq!(
        batch["disclosure"]["remaining_evidence_bytes"],
        4096 - disclosed
    );
    let all = ids(&client.records(b["set"].as_str().unwrap(), json!({})));
    let submit = |items: Value| {
        issued(
            json!({"action": "submit", "batch": batch["batch"], "expected_revision": 1,
                      "model": "dev-provider/model@rev", "prompt_revision": "p1",
                      "items": items}),
        )
    };
    let (refused, is_error) = client.tool(
        "triager_select",
        submit(json!([{"id": records[0]["id"], "outcome": "recommend"},
                      {"id": records[0]["id"], "outcome": "pass"}])),
    );
    assert!(is_error);
    assert_eq!(refused["error"]["code"], "duplicate_item");
    let (refused, is_error) = client.tool(
        "triager_select",
        submit(json!([{"id": records[0]["id"], "outcome": "recommend"},
                      {"id": all[5], "outcome": "recommend"}])),
    );
    assert!(is_error);
    assert_eq!(refused["error"]["code"], "foreign_item");
    let c = client.ok(
        "triager_select",
        submit(json!([{"id": records[0]["id"], "outcome": "recommend",
                       "reason": "Repeated sign-in failures"},
                      {"id": records[1]["id"], "outcome": "pass"}])),
    );
    assert_eq!(c["counts"]["in"], 1);
    assert_eq!(c["counts"]["out"], 1);
    assert_eq!(c["counts"]["unknown"], members - 2);
    assert_eq!(c["run_coverage"]["omitted"], 2);
    assert_eq!(c["producer"]["model"]["identity"], "caller_reported");
    assert_eq!(
        ids(&client.records(c["set"].as_str().unwrap(), json!({}))),
        [records[0]["id"].as_str().unwrap()]
    );
    let activity = client.activity(snapshot.as_str().unwrap());
    assert_eq!(activity["genai_rows_issued"], 4);
    assert_eq!(activity["genai_rows_submitted"], 2);
    client.close();
    // A suggestion creates no analyst mark (requirement 3.2): after a session that
    // took a recommendation the project holds no mark set.
    assert!(
        !scratch.root.join("project").join("marks").exists(),
        "a recommendation wrote into the project's marks"
    );
}
