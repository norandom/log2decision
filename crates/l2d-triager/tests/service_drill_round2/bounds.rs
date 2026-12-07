//! The bounds of the protocol: the 65th batch and an oversized report are refused,
//! cancelled jobs commit nothing, and selections on disk hold what they hold in memory.

use super::*;

/// The bounds the first round left untested: the 65th batch of a run, and a policy
/// report beyond the size that is read.
#[test]
fn the_65th_batch_and_a_report_over_16_mib_are_refused_with_the_figures() {
    let entries = auth_entries();
    let options = HostOptions {
        policies: vec!["big".into()],
        ..HostOptions::default()
    };
    let host = Host::new(&entries, options);
    let snapshot = host.open("private")["snapshot"]
        .as_str()
        .unwrap()
        .to_string();
    let b = host.select_filter(&snapshot, "literal", "user=");
    let b_set = b["set"].as_str().unwrap();
    let ids = ids_of(&host, b_set);
    assert!(ids.len() > 65, "{}", ids.len());
    for index in 0..64 {
        let batch = issued(&host, b_set, json!({"action": "issue", "limit": 1}));
        assert_eq!(batch_ids(&batch), ids[index..=index]);
    }
    let before = host.activity(&snapshot);
    let (code, message) = host.err(
        "triager_select",
        issued_args(b_set, json!({"action": "issue", "limit": 1})),
    );
    assert_eq!(code, "refused");
    assert!(message.contains("64 batches"), "{message}");
    assert_eq!(
        host.activity(&snapshot)["genai_rows_issued"],
        before["genai_rows_issued"]
    );
    // Another run of the same scope is not affected.
    let other = issued(
        &host,
        b_set,
        json!({"action": "issue", "run": "second", "limit": 2}),
    );
    assert_eq!(batch_ids(&other), ids[..2]);

    let report = host.dir.path().join("policy-big.json");
    let file = std::fs::File::create(&report).unwrap();
    file.set_len(16 * MIB + 1).unwrap();
    drop(file);
    let (code, message) = host.err("triager_select", venn_args(&snapshot, "big"));
    assert_eq!(code, "refused");
    assert!(
        message.contains("16777217") && message.contains("16777216"),
        "{message}"
    );
}

/// A refine job and a recommendation job that are cancelled while they wait end as
/// cancelled and leave nothing: the refinement and the batch are made when they are
/// asked for again.
#[test]
fn a_cancelled_refine_or_recommend_job_commits_nothing() {
    let entries = auth_entries();
    // A host whose calls return their job at once and whose scorer takes its time:
    // jobs queue up behind a score.
    let options = HostOptions {
        inline_wait: Some(Duration::ZERO),
        delay: Duration::from_millis(40),
        batch_rows: Some(16),
        ..HostOptions::default()
    };
    let host = Host::new(&entries, options);
    let opened = host.ok(
        "triager_open",
        json!({"v": 1, "source": {"ref": "private", "entries": ["*.log"]}}),
    );
    let snapshot = opened["snapshot"].as_str().unwrap().to_string();
    let b = host.ok(
        "triager_select",
        json!({"v": 1, "scope": snapshot,
               "producer": {"kind": "filter", "syntax": "literal", "query": "login failed"}}),
    );
    let b_set = b["set"].as_str().unwrap().to_string();
    let slow = host.reply(
        "triager_select",
        json!({"v": 1, "scope": snapshot, "producer": {
            "kind": "score", "model": "sum", "top_k": 5, "ties": "record_id_ascending"}}),
    );
    let slow: Value = serde_json::from_str(&slow.json).unwrap();
    assert_eq!(slow["status"], "running", "{slow}");
    let refine = json!({"v": 1, "set": b_set, "action": {"kind": "patterns"}});
    let issue = issued_args(&b_set, json!({"action": "issue", "limit": 3}));
    let mut jobs = Vec::new();
    for (tool, args) in [("triager_refine", &refine), ("triager_select", &issue)] {
        let queued: Value = serde_json::from_str(&host.reply(tool, args.clone()).json).unwrap();
        assert_eq!(queued["status"], "running", "{queued}");
        let job = queued["job"].as_str().unwrap().to_string();
        assert_eq!(host.job(&job, "cancel")["status"], "cancel_requested");
        jobs.push(job);
    }
    for job in &jobs {
        let ended = host.wait_status(job);
        assert_eq!(ended["status"], "cancelled", "{ended}");
        assert!(ended.get("result").is_none());
    }
    host.wait(slow["job"].as_str().unwrap());
    let activity = host.activity(&snapshot);
    assert_eq!(activity["genai_rows_issued"], 0);
    // Asked again, both are made from the start.
    let p = host.ok("triager_refine", refine);
    assert_eq!(p["parent"], Value::Null);
    assert_eq!(p["cost"]["archive_scans"], 2, "{p}");
    let batch = host.ok("triager_select", issue);
    assert_eq!(batch["issued"]["batch_index"], 0);
}

/// With the tables on disk a pattern, a neighbourhood, a Venn selection and a
/// collected set say they are there and hold the members they hold in memory.
///
/// Both placements read one archive at one path with one policy file: a policy report
/// derives its IDs from the archive's path and fills its slots in ID order, so a
/// second path would allocate other records and make the two runs differ by input.
#[test]
fn listed_selections_on_disk_hold_the_members_they_hold_in_memory() {
    let entries = auth_entries();
    let universe = oracle(&entries, ".log");
    let decided: Vec<&Orig> = universe.iter().step_by(5).collect();
    let shared = tempfile::tempdir().unwrap();
    let path = shared.path().join("private.zip");
    let policy = shared.path().join("policy-v1.json");
    write_archive(&path, &entries);
    let run = |tables: TablePlacement| -> Vec<(String, Vec<String>, Value)> {
        let options = HostOptions {
            tables,
            policies: vec!["v1".into()],
            ..HostOptions::default()
        };
        let host = host_with(&entries, options, |config, _| {
            config.sources[0].path = path.clone();
            config.policies[0].path = policy.clone();
        });
        let opened = host.open("private");
        let snapshot = opened["snapshot"].as_str().unwrap().to_string();
        std::fs::write(
            &policy,
            policy_report(
                &path.to_string_lossy(),
                &opened["source"]["content_sha256"],
                &["*.log".to_string()],
                &decided,
            )
            .to_string(),
        )
        .unwrap();
        let b = host.select_filter(&snapshot, "literal", "login failed");
        let b_set = b["set"].as_str().unwrap();
        let ids = ids_of(&host, b_set);
        let p = host.ok(
            "triager_refine",
            json!({"v": 1, "set": b_set, "action": {"kind": "patterns"}}),
        );
        let pattern = host.ok(
            "triager_select",
            json!({"v": 1, "scope": snapshot, "producer": {
                "kind": "filter", "syntax": "pattern", "refinement": p["refinement"],
                "pattern": p["patterns"][0]["pattern"]}}),
        );
        let near = host.ok(
            "triager_refine",
            json!({"v": 1, "refinement": p["refinement"], "action": {
                "kind": "neighbours", "exemplar": ids[2], "method": "character_trigram",
                "top_k": 7, "radius": 0.7}}),
        );
        let venn = host.ok("triager_select", venn_args(&snapshot, "v1"));
        let batch = issued(&host, b_set, json!({"action": "issue", "limit": 6}));
        let collected = issued(
            &host,
            b_set,
            json!({"action": "submit", "batch": batch["batch"], "expected_revision": 1,
                   "model": "dev/model@1", "prompt_revision": "p1",
                   "items": [{"id": ids[0], "outcome": "recommend"},
                             {"id": ids[1], "outcome": "pass"},
                             {"id": ids[3], "outcome": "abstain"}]}),
        );
        let on_disk = tables == TablePlacement::Disk;
        let mut made = Vec::new();
        for (name, set) in [
            ("pattern", pattern),
            ("neighbours", near),
            ("venn", venn),
            ("collected", collected),
        ] {
            assert_eq!(set["cost"]["tables_on_disk"], on_disk, "{name}");
            let handle = set["set"].as_str().unwrap();
            let read = host.ok(
                "triager_inspect",
                json!({"v": 1, "handle": handle, "view": "overview"}),
            );
            assert_eq!(read["tables"]["on_disk"], on_disk, "{name}");
            assert_eq!(
                read["tables"]["memory_bytes"].as_u64() == Some(0),
                on_disk,
                "{name}"
            );
            // The value kept beside a record reads the same from either placement.
            let first = ids_of(&host, handle).remove(0);
            let mut evidence = host.ok(
                "triager_inspect",
                json!({"v": 1, "handle": handle, "view": "evidence", "record": first}),
            );
            let explained = evidence["explanation"][0].take();
            made.push((
                name.to_string(),
                ids_of(&host, handle),
                json!({"counts": set["counts"], "revision": set["revision"],
                       "state": explained["state"], "distance": explained["distance"],
                       "venn": explained["venn"], "matched": explained["matched"],
                       "outcome": explained["recommendation"]["outcome"]}),
            ));
        }
        made
    };
    let memory = run(TablePlacement::MemoryWhenAdmitted);
    let disk = run(TablePlacement::Disk);
    assert_eq!(memory.len(), 4);
    assert_eq!(disk, memory);
}
