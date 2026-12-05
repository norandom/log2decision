//! Every job states its cost in the units of the gate, and evidence without room for an
//! excerpt is refused before the read.

use super::*;

#[test]
fn every_job_states_its_cost_in_the_units_of_the_gate() {
    let entries = auth_entries();
    let host = Host::new(&entries, HostOptions::default());
    let universe = oracle(&entries, ".log");
    let records: u64 = entries[..2]
        .iter()
        .map(|(_, lines)| lines.len() as u64)
        .sum();

    let reply = host.reply(
        "triager_open",
        json!({"v": 1, "source": {"ref": "private", "entries": ["*.log"]}}),
    );
    let opened: Value = serde_json::from_str(&reply.json).unwrap();
    let cost = &opened["cost"];
    assert_eq!(cost["archive_scans"], 1);
    assert_eq!(cost["entries_read"], 2);
    assert_eq!(cost["entries_skipped"], 1);
    assert_eq!(cost["records_scanned"], records);
    assert_eq!(cost["records_skipped"], 0);
    assert_eq!(cost["accepted_occurrences"], records);
    assert_eq!(cost["distinct_originals"], universe.len() as u64);
    assert_eq!(cost["rows_scored"], 0);
    let unpacked: u64 = entries[..2]
        .iter()
        .flat_map(|(_, lines)| lines.iter().map(|line| line.len() as u64 + 1))
        .sum();
    assert_eq!(cost["bytes_unpacked"], unpacked);
    assert!(cost["bytes_packed"].as_u64().unwrap() > 0, "{cost}");
    assert_eq!(cost["spilled_bytes"], 0);
    assert_eq!(cost["dedup_on_disk"], false);
    for counter in [
        "elapsed_ms",
        "queue_ms",
        "memory_limit_bytes",
        "server_counted_peak_bytes",
        "disk_bytes",
        "disk_peak_bytes",
    ] {
        assert!(cost[counter].is_u64(), "{counter}: {cost}");
    }
    // The process peak is observed where the operating system gives it, and a
    // counter that is not available says so.
    if cfg!(windows) {
        assert!(cost["server_process_peak_bytes"].as_u64().unwrap() > 1024 * 1024);
        assert_eq!(cost["unavailable"], json!([]));
    } else if cost["server_process_peak_bytes"].is_null() {
        assert_eq!(cost["unavailable"], json!(["server_process_peak_bytes"]));
    }
    assert_eq!(
        cost["response_bytes"],
        l2d_triager::service::transport_bytes(&reply.json) as u64
    );

    let snapshot = opened["snapshot"].as_str().unwrap();
    let reply = host.reply(
        "triager_select",
        json!({"v": 1, "scope": snapshot, "producer": {
            "kind": "score", "model": "sum", "top_k": 20, "ties": "record_id_ascending"}}),
    );
    let a: Value = serde_json::from_str(&reply.json).unwrap();
    let cost = &a["cost"];
    assert_eq!(cost["archive_scans"], 1);
    assert_eq!(cost["bytes_unpacked"], unpacked);
    assert_eq!(cost["records_scanned"], records);
    assert_eq!(cost["accepted_occurrences"], records);
    assert_eq!(cost["candidates"], universe.len() as u64);
    assert_eq!(cost["output"], 20);
    assert_eq!(cost["rows_scored"], universe.len() as u64);
    assert_eq!(cost["tables_on_disk"], false);
    assert_eq!(
        cost["response_bytes"],
        l2d_triager::service::transport_bytes(&reply.json) as u64
    );

    let b = host.select_filter(snapshot, "literal", "login");
    let reply = host.reply(
        "triager_compose",
        json!({"v": 1, "mode": "view", "snapshot": snapshot,
               "sets": {"a": a["set"], "b": b["set"]}, "expr": {"difference": ["a", "b"]}}),
    );
    let view: Value = serde_json::from_str(&reply.json).unwrap();
    let cost = &view["cost"];
    assert_eq!(cost["archive_scans"], 0);
    assert_eq!(cost["bytes_unpacked"], 0);
    assert_eq!(cost["rows_scored"], 0);
    assert_eq!(cost["candidates"], universe.len() as u64);
    assert_eq!(cost["output"], view["counts"]["in"]);
    assert_eq!(cost["index_rows_read"], universe.len() as u64);
    assert!(
        cost["queue_ms"].is_u64() && cost["server_process_peak_bytes"].is_u64() == cfg!(windows)
    );
    assert_eq!(
        cost["response_bytes"],
        l2d_triager::service::transport_bytes(&reply.json) as u64
    );

    // A page states what it read of the index and what it returns.
    let reply = host.reply(
        "triager_inspect",
        json!({"v": 1, "handle": view["view"], "view": "records", "limit": 3}),
    );
    let page: Value = serde_json::from_str(&reply.json).unwrap();
    assert_eq!(page["cost"]["archive_scans"], 0);
    assert_eq!(page["cost"]["rows_scored"], 0);
    assert_eq!(
        page["cost"]["response_bytes"],
        l2d_triager::service::transport_bytes(&reply.json) as u64
    );
}

/// The open test gap of task 1.2: an evidence request whose retained part alone
/// leaves no room for an excerpt is refused before the source is read.
#[test]
fn evidence_that_leaves_no_room_for_an_excerpt_is_refused_before_the_read() {
    let entries = auth_entries();
    let host = Host::new(&entries, HostOptions::default());
    let opened = host.open("private");
    let snapshot = opened["snapshot"].as_str().unwrap();
    let set = host.select_filter(snapshot, "literal", "login");
    let mut sets = serde_json::Map::new();
    for (at, name) in ["a", "b", "c", "d", "e"].iter().enumerate() {
        let view = host.ok(
            "triager_compose",
            json!({"v": 1, "mode": "view", "snapshot": snapshot, "sets": {"s": set["set"]},
                   "expr": {"union": vec![json!("s"); 60 - at]}}),
        );
        sets.insert((*name).to_string(), view["view"].clone());
    }
    let page = host.ok(
        "triager_inspect",
        json!({"v": 1, "handle": set["set"], "view": "records", "limit": 1}),
    );
    let record = page["rows"][0]["id"].clone();
    let before = host.activity(snapshot);
    let request = |projection: Value| {
        json!({"v": 1, "handle": set["set"], "view": "evidence", "record": record,
               "sets": sets, "projection": projection})
    };
    // Without an excerpt the evidence of these sets fits.
    let retained = host.ok(
        "triager_inspect",
        request(json!([
            "id",
            "locator",
            "occurrences",
            "membership",
            "explanation"
        ])),
    );
    assert_eq!(retained["explanation"].as_array().unwrap().len(), 6);
    let (code, message) = host.err(
        "triager_inspect",
        request(json!([
            "id",
            "locator",
            "occurrences",
            "membership",
            "explanation",
            "excerpt"
        ])),
    );
    assert_eq!(code, "invalid_arguments");
    assert!(
        message.contains("leaves no room for an excerpt") && message.contains("was not read"),
        "{message}"
    );
    // Nothing was scheduled and nothing was read.
    let after = host.activity(snapshot);
    assert_eq!(after["archive_scans"], before["archive_scans"]);
    assert_eq!(after["jobs_started"], before["jobs_started"]);
    // With fewer sets the same record has room for its excerpt.
    let fewer = host.ok(
        "triager_inspect",
        json!({"v": 1, "handle": set["set"], "view": "evidence", "record": record,
               "sets": {"a": sets["a"]}, "projection": ["id", "explanation", "excerpt"]}),
    );
    assert!(fewer["excerpt"]["text"].as_str().unwrap().contains("login"));
}
