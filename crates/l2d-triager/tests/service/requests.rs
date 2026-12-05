//! Requests are validated before anything is scheduled.

use super::*;

#[test]
fn requests_are_validated_before_anything_is_scheduled() {
    let entries = auth_entries();
    let host = Host::new(&entries, HostOptions::default());
    let opened = host.open("private");
    let snapshot = opened["snapshot"].as_str().unwrap();
    let before = host.activity(snapshot);
    let set = host.select_filter(snapshot, "literal", "login");
    let handle = set["set"].as_str().unwrap();
    let scans = host.activity(snapshot)["archive_scans"].as_u64().unwrap();
    assert_eq!(scans, before["archive_scans"].as_u64().unwrap() + 1);
    let jobs = host.activity(snapshot)["jobs_started"].as_u64().unwrap();
    let first_login = host.all_records(handle, json!({}), 1)[0]["id"].clone();

    let score = |producer: Value| json!({"v": 1, "scope": snapshot, "producer": producer});
    for (tool, args, code, needle) in [
        (
            "triager_open",
            json!({"source": {"ref": "private"}}),
            "invalid_arguments",
            "`v`",
        ),
        (
            "triager_open",
            json!({"v": 2, "source": {"ref": "private"}}),
            "unsupported_version",
            "1",
        ),
        (
            "triager_open",
            json!({"v": 1, "source": {"ref": "private"}, "profile": "private_local"}),
            "invalid_arguments",
            "profile",
        ),
        (
            "triager_open",
            json!({"v": 1, "source": {"ref": "private", "disclosure": "public"}}),
            "invalid_arguments",
            "disclosure",
        ),
        (
            "triager_open",
            json!({"v": 1, "source": {"ref": "nowhere"}}),
            "unknown_source",
            "nowhere",
        ),
        (
            "triager_open",
            json!({"v": 1, "source": {"ref": "private", "path": "x.zip"}}),
            "invalid_arguments",
            "one of",
        ),
        (
            "triager_open",
            json!({"v": 1, "source": {"ref": "private", "adapter": "lines"}}),
            "unsupported_operation",
            "lines",
        ),
        (
            "triager_open",
            json!({"v": 1, "receipt": "H1"}),
            "invalid_arguments",
            "rcpt-",
        ),
        (
            "triager_open",
            json!({"v": 1, "receipt": format!("rcpt-{}", "0".repeat(32))}),
            "unknown_receipt",
            "rcpt-",
        ),
        (
            "triager_open",
            json!({"v": 1, "receipt": format!("rcpt-{}", "0".repeat(32)), "source": {"ref": "private"}}),
            "invalid_arguments",
            "source",
        ),
        (
            "triager_open",
            json!({"v": 1, "source": {"ref": "private", "max_record_bytes": 0}}),
            "invalid_arguments",
            "max_record_bytes",
        ),
        (
            "triager_select",
            score(json!({"kind": "score", "model": "sum", "top_k": 5})),
            "invalid_arguments",
            "ties",
        ),
        (
            "triager_select",
            score(
                json!({"kind": "score", "model": "sum", "top_k": 5, "threshold": 0.5,
                      "ties": "record_id_ascending"}),
            ),
            "invalid_arguments",
            "either",
        ),
        (
            "triager_select",
            score(
                json!({"kind": "score", "model": "sum", "top_k": 0, "ties": "record_id_ascending"}),
            ),
            "invalid_arguments",
            "top_k",
        ),
        (
            "triager_select",
            score(json!({"kind": "score", "model": "sum", "top_k": 5, "ties": "random"})),
            "invalid_arguments",
            "record_id_ascending",
        ),
        (
            "triager_open",
            json!({"v": 1, "source": {"ref": "private", "entries": ["a".repeat(600), "b".repeat(600)]}}),
            "invalid_arguments",
            "source.entries",
        ),
        (
            "triager_open",
            json!({"v": 1, "source": {"ref": "private", "entries": ["\u{1}".repeat(400)]}}),
            "invalid_arguments",
            "source.entries",
        ),
        (
            "triager_inspect",
            json!({"v": 1, "handle": handle, "view": "evidence", "record": first_login,
                   "idempotency_key": "no-job"}),
            "invalid_arguments",
            "idempotency_key",
        ),
        (
            "triager_select",
            score(json!({"kind": "filter", "syntax": "pattern", "query": "P1"})),
            "invalid_arguments",
            "producer.query",
        ),
        (
            "triager_select",
            score(
                json!({"kind": "recommend", "method": "venn", "policy": "V1",
                         "membership": "investigate"}),
            ),
            "unknown_policy",
            "V1",
        ),
        (
            "triager_select",
            score(json!({"kind": "recommend", "method": "local_model"})),
            "unsupported_operation",
            "local_model",
        ),
        (
            "triager_select",
            json!({"v": 1, "scope": "snap-0000", "producer": {"kind": "filter", "syntax": "glob", "query": "*"}}),
            "unknown_handle",
            "snap-0000",
        ),
        (
            "triager_compose",
            json!({"v": 1, "mode": "allocate", "snapshot": snapshot, "sets": {"a": handle},
                "expr": "a", "budget": {"total": 3}}),
            "invalid_arguments",
            "duplicate_rule",
        ),
        (
            "triager_compose",
            json!({"v": 1, "mode": "allocate", "snapshot": snapshot, "sets": {"a": handle},
                "expr": "a", "budget": {"total": 3, "duplicate_rule": "first_pool_wins",
                "shortfall": "leave_unfilled", "pools": [
                    {"name": "general", "limit": 2, "from": "a", "order": ["record_id_ascending"]}]}}),
            "invalid_arguments",
            "add up to 2",
        ),
        (
            "triager_compose",
            json!({"v": 1, "mode": "allocate", "snapshot": snapshot, "sets": {"a": handle},
                "expr": "a", "budget": {"total": 2, "duplicate_rule": "first_pool_wins",
                "shortfall": "leave_unfilled", "pools": [
                    {"name": "audit", "limit": 2, "from": "a", "order": ["seeded_hash", "record_id_ascending"]}]}}),
            "invalid_arguments",
            "seed",
        ),
        (
            "triager_compose",
            json!({"v": 1, "mode": "allocate", "snapshot": snapshot, "sets": {"a": handle},
                "expr": "a", "budget": {"total": 2, "duplicate_rule": "first_pool_wins",
                "shortfall": "leave_unfilled", "pools": [
                    {"name": "general", "limit": 2, "from": "a", "order": ["record_id_ascending", "seeded_hash"], "seed": 1}]}}),
            "invalid_arguments",
            "ends with",
        ),
        (
            "triager_compose",
            json!({"v": 1, "mode": "view", "snapshot": handle, "sets": {"a": handle}, "expr": "a"}),
            "wrong_handle_kind",
            "snapshot",
        ),
        (
            "triager_compose",
            json!({"v": 1, "mode": "view", "snapshot": snapshot, "sets": {"a": handle},
                "expr": {"difference": ["a", "b"]}}),
            "invalid_arguments",
            "`b`",
        ),
        (
            "triager_compose",
            json!({"v": 1, "mode": "view", "snapshot": snapshot, "sets": {"a": handle},
                "expr": {"difference": ["a"]}}),
            "invalid_arguments",
            "two",
        ),
        (
            "triager_compose",
            json!({"v": 1, "mode": "view", "snapshot": snapshot, "sets": {"a": handle},
                "expr": {"state": {"set": "a", "is": "maybe"}}}),
            "invalid_arguments",
            "state",
        ),
        (
            "triager_inspect",
            json!({"v": 1, "handle": handle, "view": "records", "limit": 101}),
            "invalid_arguments",
            "100",
        ),
        (
            "triager_inspect",
            json!({"v": 1, "handle": handle, "view": "lineage"}),
            "unsupported_operation",
            "lineage",
        ),
        (
            "triager_inspect",
            json!({"v": 1, "handle": handle, "view": "records", "cursor": "zz"}),
            "stale_cursor",
            "cursor",
        ),
        (
            "triager_inspect",
            json!({"v": 1, "handle": handle, "view": "records", "sort": ["score_desc"]}),
            "unsupported_operation",
            "score_desc",
        ),
        (
            "triager_inspect",
            json!({"v": 1, "handle": handle, "view": "evidence", "record": "R1"}),
            "invalid_arguments",
            "record",
        ),
        (
            "triager_job",
            json!({"v": 1, "job": "job-none", "action": "status"}),
            "unknown_handle",
            "job-none",
        ),
        (
            "triager_job",
            json!({"v": 1, "job": "job-none", "action": "restart"}),
            "invalid_arguments",
            "action",
        ),
        (
            "triager_refine",
            json!({"v": 1, "set": handle, "action": {"kind": "region"}}),
            "unsupported_operation",
            "region",
        ),
        (
            "triager_save",
            json!({"v": 1, "handle": handle, "idempotency_key": "k"}),
            "wrong_handle_kind",
            "selection",
        ),
        (
            "triager_save",
            json!({"v": 1, "handle": snapshot}),
            "wrong_handle_kind",
            "snapshot",
        ),
    ] {
        let (found, message) = host.err(tool, args.clone());
        assert_eq!(found, code, "{tool} {args}: {message}");
        assert!(message.contains(needle), "{tool} {args}: {message}");
    }
    // None of them was scheduled, read the archive or left anything behind.
    assert_eq!(host.activity(snapshot)["jobs_started"], jobs);
    assert_eq!(host.activity(snapshot)["archive_scans"], scans);

    // The entry patterns are bounded so that the result that states them fits: the
    // most that is taken opens, with the patterns stated whole.
    let patterns = vec!["*.log".to_string(), "x".repeat(1_019)];
    let opened = host.ok(
        "triager_open",
        json!({"v": 1, "source": {"ref": "private", "entries": patterns}}),
    );
    assert_eq!(opened["source"]["entries"], json!(patterns));

    // An excerpt must fit beside what the evidence states of the named sets: when it
    // cannot, the call is refused before the source is read.
    let mut sets = serde_json::Map::new();
    for (at, name) in ["a", "b", "c", "d", "e", "f", "g", "h"].iter().enumerate() {
        // Sixty-three operands: the largest expression, each stated in the evidence.
        let mut operands = vec![json!("s"); 62];
        operands.push(json!({"complement": [{"union": ["s", "s"]}]}));
        operands.truncate(60 - at);
        let view = host.ok(
            "triager_compose",
            json!({"v": 1, "mode": "view", "snapshot": snapshot, "sets": {"s": handle},
                   "expr": {"union": operands}}),
        );
        sets.insert((*name).to_string(), view["view"].clone());
    }
    let started = host.activity(snapshot);
    let (code, message) = host.err(
        "triager_inspect",
        json!({"v": 1, "handle": handle, "view": "evidence", "record": first_login,
               "sets": sets, "projection": ["id", "explanation", "excerpt"]}),
    );
    assert_eq!(code, "invalid_arguments", "{message}");
    assert!(message.contains("fewer sets"), "{message}");
    let ended = host.activity(snapshot);
    assert_eq!(ended["jobs_started"], started["jobs_started"]);
    assert_eq!(ended["archive_scans"], started["archive_scans"]);
}
