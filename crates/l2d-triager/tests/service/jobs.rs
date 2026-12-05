//! Jobs: what needs the budget is checked at the start of the job, a replayed request
//! returns its result, an interrupted or abnormal job commits nothing, a changed
//! archive is refused, and a busy host refuses or waits.

use super::*;

/// A pattern is compiled and a scorer is loaded where the budget is: at the start of
/// the job. A pattern that does not compile and a scorer that does not exist end
/// the job there, before the source is read.
#[test]
fn what_needs_the_budget_is_checked_at_the_start_of_its_job_before_the_source_is_read() {
    let entries = auth_entries();
    let host = Host::new(&entries, HostOptions::default());
    let opened = host.open("private");
    let snapshot = opened["snapshot"].as_str().unwrap();
    let before = host.activity(snapshot);
    for (producer, code, needle) in [
        (
            json!({"kind": "score", "model": "absent", "top_k": 5, "ties": "record_id_ascending"}),
            "missing",
            "absent",
        ),
        (
            json!({"kind": "filter", "syntax": "regex", "query": "("}),
            "invalid_arguments",
            "selection query",
        ),
    ] {
        let (found, message) = host.err(
            "triager_select",
            json!({"v": 1, "scope": snapshot, "producer": producer}),
        );
        assert_eq!(found, code, "{message}");
        assert!(message.contains(needle), "{message}");
    }
    let after = host.activity(snapshot);
    assert_eq!(
        after["jobs_started"].as_u64(),
        Some(before["jobs_started"].as_u64().unwrap() + 2)
    );
    assert_eq!(after["archive_scans"], before["archive_scans"]);
}

#[test]
fn a_replayed_request_returns_its_original_result_without_a_second_run() {
    let entries = auth_entries();
    let host = Host::new(&entries, HostOptions::default());
    let open = json!({"v": 1, "source": {"ref": "private", "entries": ["*.log"]},
                      "idempotency_key": "open-1"});
    let opened = host.reply("triager_open", open.clone());
    let again = host.reply("triager_open", open);
    assert_eq!(opened.json, again.json);
    let snapshot = serde_json::from_str::<Value>(&opened.json).unwrap()["snapshot"]
        .as_str()
        .unwrap()
        .to_string();

    let select = json!({"v": 1, "scope": snapshot, "idempotency_key": "a-1", "producer": {
        "kind": "score", "model": "sum", "top_k": 40, "ties": "record_id_ascending"}});
    let first = host.reply("triager_select", select.clone());
    assert!(!first.is_error, "{}", first.json);
    let scans = host.activity(&snapshot)["archive_scans"].as_u64().unwrap();
    let jobs = host.activity(&snapshot)["jobs_started"].as_u64().unwrap();
    let replay = host.reply("triager_select", select.clone());
    assert_eq!(replay.json, first.json);
    assert_eq!(host.activity(&snapshot)["archive_scans"], scans);
    assert_eq!(host.activity(&snapshot)["jobs_started"], jobs);

    // The key with another payload conflicts, and nothing runs.
    let mut other = select.clone();
    other["producer"]["top_k"] = json!(41);
    let (code, message) = host.err("triager_select", other);
    assert_eq!(code, "idempotency_conflict", "{message}");
    assert_eq!(host.activity(&snapshot)["archive_scans"], scans);

    // Without a key the committed set is found by its identity: no second scan.
    let mut keyless = select;
    keyless.as_object_mut().unwrap().remove("idempotency_key");
    let found = host.ok("triager_select", keyless);
    let first: Value = serde_json::from_str(&first.json).unwrap();
    assert_eq!(found["set"], first["set"]);
    assert_eq!(found["revision"], first["revision"]);
    assert_eq!(host.activity(&snapshot)["archive_scans"], scans);

    // An excerpt is read by a job, so it takes a key too: the replay returns the
    // result that was read and reads nothing again.
    let universe = oracle(&entries, ".log");
    let excerpt = json!({"v": 1, "handle": snapshot, "view": "evidence",
        "record": universe[3].id(), "projection": ["id", "excerpt"], "idempotency_key": "row-3"});
    let shown = host.reply("triager_inspect", excerpt.clone());
    assert!(!shown.is_error, "{}", shown.json);
    assert_eq!(host.activity(&snapshot)["archive_scans"], scans + 1);
    assert_eq!(
        host.reply("triager_inspect", excerpt.clone()).json,
        shown.json
    );
    assert_eq!(host.activity(&snapshot)["archive_scans"], scans + 1);
    let mut other = excerpt;
    other["record"] = json!(universe[4].id());
    assert_eq!(host.err("triager_inspect", other).0, "idempotency_conflict");
}

/// Many distinct lines in three entries, so that deduplication goes on on disk.
fn spill_entries() -> Vec<(String, Vec<String>)> {
    (0..3)
        .map(|entry| {
            let lines = (0..20_000)
                .map(|line| format!("event {entry} login step {line} of the long run"))
                .collect();
            (format!("run/part-{entry}.log"), lines)
        })
        .collect()
}

#[test]
fn a_job_interrupted_during_spill_leaves_committed_revisions_usable() {
    let entries = spill_entries();
    let host = Host::new(
        &entries,
        HostOptions {
            inline_wait: Some(Duration::ZERO),
            batch_rows: Some(1_024),
            dedup_set_texts: Some(2_000),
            delay: Duration::from_millis(4),
            ..HostOptions::default()
        },
    );
    let opened = host.open("private");
    let snapshot = opened["snapshot"].as_str().unwrap();
    assert_eq!(opened["counts"]["distinct_originals"], 60_000);
    assert_eq!(opened["cost"]["dedup_on_disk"], true);
    let committed = host.select_filter(snapshot, "glob", "*step 1999 of*");
    let handle = committed["set"].as_str().unwrap();
    assert_eq!(count(&committed, "counts", "in"), 3);

    // A long score run is started, seen spilling, and cancelled.
    let select = json!({"v": 1, "scope": snapshot, "idempotency_key": "long-a", "producer": {
        "kind": "score", "model": "sum", "top_k": 500, "ties": "record_id_ascending"}});
    let started: Value =
        serde_json::from_str(&host.reply("triager_select", select.clone()).json).unwrap();
    assert_eq!(started["status"], "running", "{started}");
    let job = started["job"].as_str().unwrap();
    // The same key and payload names the job in progress.
    let same: Value =
        serde_json::from_str(&host.reply("triager_select", select.clone()).json).unwrap();
    assert_eq!(same["job"], job);
    let begun = std::time::Instant::now();
    loop {
        let status = host.job(job, "status");
        // Other tests of this binary may hold the host for a moment.
        assert!(
            matches!(status["status"].as_str(), Some("waiting" | "running")),
            "{status}"
        );
        assert_eq!(status["tool"], "triager_select");
        if status["progress"]["spilled"] == true && status["progress"]["batches"].as_u64() > Some(2)
        {
            break;
        }
        assert!(begun.elapsed() < Duration::from_secs(60), "{status}");
        std::thread::sleep(Duration::from_millis(1));
    }
    let cancel = host.job(job, "cancel");
    assert!(
        matches!(
            cancel["status"].as_str().unwrap(),
            "cancel_requested" | "cancelled"
        ),
        "{cancel}"
    );
    let ended = host.wait_status(job);
    assert_eq!(ended["status"], "cancelled", "{ended}");
    assert!(ended.get("result").is_none(), "no partial set: {ended}");
    assert_eq!(ended["progress"]["spilled"], true);

    // No partial final set, nothing left in the work directory beside the snapshot.
    let left: Vec<String> = std::fs::read_dir(host.work())
        .unwrap()
        .map(|entry| entry.unwrap().file_name().to_string_lossy().into_owned())
        .collect();
    assert!(
        left.iter().all(|name| name.starts_with("snapshot-")),
        "{left:?}"
    );
    // The committed revisions answer as before.
    let rows = host.all_records(handle, json!({}), 25);
    assert_eq!(rows.len(), 3);
    let overview = host.ok(
        "triager_inspect",
        json!({"v": 1, "handle": handle, "view": "overview"}),
    );
    assert_eq!(overview["artifact"]["revision"], committed["revision"]);
    // Cancelling again reports the state it ended in.
    assert_eq!(host.job(job, "cancel")["status"], "cancelled");

    // The key of the cancelled job starts the run again, which now completes.
    let rerun: Value = serde_json::from_str(&host.reply("triager_select", select).json).unwrap();
    let rerun_job = rerun["job"].as_str().unwrap();
    assert_ne!(rerun_job, job);
    let done = host.wait(rerun_job);
    assert_eq!(count(&done, "counts", "in"), 500);
    assert_eq!(done["cost"]["dedup_on_disk"], true);
    // A cancel that arrives after completion reports the committed result.
    let late = host.job(rerun_job, "cancel");
    assert_eq!(late["status"], "completed");
    assert_eq!(late["result"]["set"], done["set"]);
}

#[test]
fn a_job_that_ends_abnormally_is_interrupted_and_commits_nothing() {
    let entries = auth_entries();
    let host = Host::new(
        &entries,
        HostOptions {
            inline_wait: Some(Duration::ZERO),
            ..HostOptions::default()
        },
    );
    let opened = host.open("private");
    let snapshot = opened["snapshot"].as_str().unwrap();
    let committed = host.select_top(snapshot, 10);
    let started: Value = serde_json::from_str(
        &host
            .reply(
                "triager_select",
                json!({"v": 1, "scope": snapshot, "producer": {
                    "kind": "score", "model": "boom", "top_k": 10, "ties": "record_id_ascending"}}),
            )
            .json,
    )
    .unwrap();
    let ended = host.wait_status(started["job"].as_str().unwrap());
    assert_eq!(ended["status"], "interrupted", "{ended}");
    assert_eq!(ended["error"]["code"], "interrupted");
    assert!(ended.get("result").is_none());
    // The worker goes on, the budget holds what it held, and nothing is left behind.
    let rows = host.all_records(committed["set"].as_str().unwrap(), json!({}), 25);
    assert_eq!(rows.len(), 10);
    let again = host.select_top(snapshot, 11);
    assert_eq!(count(&again, "counts", "in"), 11);
    let left: Vec<String> = std::fs::read_dir(host.work())
        .unwrap()
        .map(|entry| entry.unwrap().file_name().to_string_lossy().into_owned())
        .collect();
    assert!(
        left.iter().all(|name| name.starts_with("snapshot-")),
        "{left:?}"
    );
}

#[test]
fn a_changed_archive_is_refused_and_the_snapshot_keeps_its_counts() {
    let entries = auth_entries();
    let host = Host::new(&entries, HostOptions::default());
    let opened = host.open("private");
    let snapshot = opened["snapshot"].as_str().unwrap();
    let mut changed = entries.clone();
    changed[0].1.push("login from a new place".into());
    support::write_archive(&host.dir.path().join("private.zip"), &changed);
    let (code, message) = host.err(
        "triager_select",
        json!({"v": 1, "scope": snapshot,
               "producer": {"kind": "filter", "syntax": "glob", "query": "*login*"}}),
    );
    assert_eq!(code, "refused");
    assert!(message.contains("changed"), "{message}");
    let overview = host.ok(
        "triager_inspect",
        json!({"v": 1, "handle": snapshot, "view": "overview"}),
    );
    assert_eq!(overview["artifact"]["counts"], opened["counts"]);
}

#[test]
fn a_busy_host_refuses_with_the_holder_or_waits() {
    let entries = auth_entries();
    let host = Host::new(
        &entries,
        HostOptions {
            busy: BusyChoice::Refuse,
            ..HostOptions::default()
        },
    );
    let (release, held) = std::sync::mpsc::channel::<()>();
    let (ready, is_ready) = std::sync::mpsc::channel::<()>();
    let holder = std::thread::spawn(move || {
        let guard = ResourceGuard::enter("a test that holds the host", BusyChoice::Wait).unwrap();
        ready.send(()).unwrap();
        held.recv().unwrap();
        drop(guard);
    });
    is_ready.recv().unwrap();
    let (code, message) = host.err(
        "triager_open",
        json!({"v": 1, "source": {"ref": "private"}}),
    );
    release.send(()).unwrap();
    holder.join().unwrap();
    assert_eq!(code, "refused");
    assert!(message.contains("a test that holds the host"), "{message}");
    // Once the host is free the same request is admitted. Another test of this
    // binary may hold the host meanwhile: that is refused with its holder too.
    let started = std::time::Instant::now();
    loop {
        let reply = host.reply(
            "triager_open",
            json!({"v": 1, "source": {"ref": "private"}}),
        );
        if !reply.is_error {
            break;
        }
        assert!(reply.json.contains("\"refused\""), "{}", reply.json);
        assert!(
            started.elapsed() < Duration::from_secs(120),
            "{}",
            reply.json
        );
        std::thread::sleep(Duration::from_millis(20));
    }
}
