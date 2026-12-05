//! What a client reads: cursors and handles bound to what they were issued for, bounded
//! rows, bytes and excerpts, and disclosure by host profile and source class.

use super::*;

#[test]
fn a_cursor_is_bound_to_what_it_was_issued_for() {
    let entries = auth_entries();
    let host = Host::new(&entries, HostOptions::default());
    let opened = host.open("private");
    let snapshot = opened["snapshot"].as_str().unwrap();
    let set = host.select_filter(snapshot, "literal", "login");
    let handle = set["set"].as_str().unwrap();

    // A cursor is bound to its handle, its membership columns and its projection.
    let page = host.ok(
        "triager_inspect",
        json!({"v": 1, "handle": handle, "view": "records", "limit": 2}),
    );
    let cursor = page["page"]["next_cursor"].as_str().unwrap();
    for other in [
        json!({"v": 1, "handle": snapshot, "view": "records", "limit": 2, "cursor": cursor}),
        json!({"v": 1, "handle": handle, "view": "records", "limit": 2, "cursor": cursor,
               "sets": {"a": handle}}),
        json!({"v": 1, "handle": handle, "view": "records", "limit": 2, "cursor": cursor,
               "projection": ["id"]}),
    ] {
        assert_eq!(host.err("triager_inspect", other).0, "stale_cursor");
    }
    host.ok(
        "triager_inspect",
        json!({"v": 1, "handle": handle, "view": "records", "limit": 5, "cursor": cursor}),
    );
}

#[test]
fn handles_resolve_only_in_their_project_and_snapshot() {
    let entries = auth_entries();
    let host = Host::new(&entries, HostOptions::default());
    let first = host.open("private");
    let snapshot = first["snapshot"].as_str().unwrap();
    let set = host.select_filter(snapshot, "literal", "login");

    // The same bytes at another place are another snapshot, and their sets do not mix.
    let other = host.ok(
        "triager_open",
        json!({"v": 1, "source": {"path": host.dir.path().join("allowed").join("mine.zip"),
                                  "entries": ["*.log"]}}),
    );
    let other_snapshot = other["snapshot"].as_str().unwrap();
    assert_ne!(other_snapshot, snapshot);
    let other_set = host.select_filter(other_snapshot, "literal", "login");
    let (code, message) = host.err(
        "triager_compose",
        json!({"v": 1, "mode": "view", "snapshot": snapshot,
               "sets": {"a": set["set"], "b": other_set["set"]},
               "expr": {"union": ["a", "b"]}}),
    );
    assert_eq!(code, "mixed_snapshots", "{message}");

    // Another entry filter is another snapshot too.
    let all = host.ok(
        "triager_open",
        json!({"v": 1, "source": {"ref": "private"}}),
    );
    assert_ne!(all["snapshot"], first["snapshot"]);
    assert_eq!(all["completeness"]["entries_excluded"], 0);

    // A path outside the allowed roots is refused, whatever it holds.
    let (code, _) = host.err(
        "triager_open",
        json!({"v": 1, "source": {"path": host.dir.path().join("private.zip")}}),
    );
    assert_eq!(code, "path_not_allowed");

    // The same archive under another project gives other handles.
    let dir = tempfile::tempdir().unwrap();
    std::fs::copy(
        host.dir.path().join("private.zip"),
        dir.path().join("private.zip"),
    )
    .unwrap();
    std::fs::copy(
        host.dir.path().join("public.zip"),
        dir.path().join("public.zip"),
    )
    .unwrap();
    let second = support::start(dir.path(), "project-two", &HostOptions::default()).unwrap();
    let reply = second.call(
        "triager_inspect",
        &json!({"v": 1, "handle": snapshot, "view": "overview"}),
    );
    assert!(reply.is_error);
    assert!(reply.json.contains("unknown_handle"), "{}", reply.json);
}

#[test]
fn rows_bytes_and_excerpts_are_bounded_and_clipping_is_reported() {
    let mut entries = auth_entries();
    // A long record with terminal controls, and many originals with long entry names.
    let long = format!("\u{1b}[31mlogin \u{202e}{}\u{7}", "é".repeat(3000));
    let wide: Vec<String> = (0..400)
        .map(|index| format!("login probe {index}"))
        .collect();
    entries.insert(0, (format!("{}/wide.log", "d".repeat(200)), wide));
    entries[1].1.push(long.clone());
    let universe = oracle(&entries, ".log");
    let host = Host::new(&entries, HostOptions::default());
    let opened = host.open("private");
    let snapshot = opened["snapshot"].as_str().unwrap();
    let set = host.select_filter(snapshot, "glob", "*login*");
    let handle = set["set"].as_str().unwrap();
    let total = count(&set, "counts", "in");
    assert!(total > 400);

    // The default is 25 rows; the most is 100, cut earlier where the bytes run out.
    let page = host.ok(
        "triager_inspect",
        json!({"v": 1, "handle": handle, "view": "records"}),
    );
    assert_eq!(page["rows"].as_array().unwrap().len(), 25);
    assert_eq!(page["applied_limits"]["max_rows"], MAX_ROWS as u64);
    assert_eq!(
        page["applied_limits"]["max_result_bytes"],
        MAX_RESULT_BYTES as u64
    );
    let reply = host.reply(
        "triager_inspect",
        json!({"v": 1, "handle": handle, "view": "records", "limit": 100,
               "sets": {"b": handle}}),
    );
    assert!(transport_bytes(&reply.json) <= MAX_RESULT_BYTES);
    let page: Value = serde_json::from_str(&reply.json).unwrap();
    let returned = page["rows"].as_array().unwrap().len();
    assert!(returned < 100, "the long entry names do not fit 100 rows");
    assert_eq!(page["clipping"]["rows_by_bytes"], true);
    assert_eq!(page["clipping"]["clipped"], true);
    // The total is the set's, never the page's.
    assert_eq!(page["page"]["total"]["distinct_originals"], total);
    assert!(page["page"]["next_cursor"].is_string());
    let every = host.all_records(handle, json!({"b": handle}), 100);
    assert_eq!(every.len() as u64, total);

    // A long query is kept whole and shown in part, named by its length and hash.
    let query = format!("(login){}", "|(a text that occurs nowhere)".repeat(200));
    let same = host.ok(
        "triager_select",
        json!({"v": 1, "scope": snapshot,
               "producer": {"kind": "filter", "syntax": "regex", "query": query}}),
    );
    assert_eq!(count(&same, "counts", "in"), total);
    assert_eq!(same["revision"], set["revision"]);
    assert_eq!(same["producer"]["query_clipped"], true);
    assert_eq!(same["producer"]["query_bytes"], query.len() as u64);
    assert_eq!(same["producer"]["query"].as_str().unwrap().len(), 512);
    assert_eq!(same["producer"]["query_sha256"].as_str().unwrap().len(), 64);

    // The excerpt is cut on a character boundary, with the controls escaped.
    let original = universe
        .iter()
        .find(|original| original.text == long)
        .unwrap();
    let evidence = host.ok(
        "triager_inspect",
        json!({"v": 1, "handle": handle, "view": "evidence", "record": original.id(),
               "projection": ["id", "excerpt"]}),
    );
    let text = evidence["excerpt"]["text"].as_str().unwrap();
    assert!(text.len() <= MAX_EXCERPT_BYTES, "{} bytes", text.len());
    assert!(text.starts_with("\\u{1b}[31mlogin \\u{202e}é"), "{text}");
    assert!(!text.contains('\u{1b}') && !text.contains('\u{202e}'));
    assert_eq!(evidence["excerpt"]["clipped"], true);
    assert_eq!(evidence["excerpt"]["source_bytes"], long.len() as u64);
    assert_eq!(evidence["clipping"]["clipped"], true);
    assert!(evidence.get("membership").is_none(), "{evidence}");
}

#[test]
fn disclosure_follows_the_host_profile_and_the_source_class() {
    let entries = auth_entries();
    let universe = oracle(&entries, ".log");
    let host = Host::new(
        &entries,
        HostOptions {
            profile: DisclosureProfile::PublicDevelopment,
            evidence_allowance_bytes: 40,
            ..HostOptions::default()
        },
    );
    // Private evidence does not reach this profile: neither a registered private
    // source nor a path the client names.
    for source in [
        json!({"ref": "private"}),
        json!({"path": host.dir.path().join("allowed").join("mine.zip")}),
    ] {
        let (code, message) = host.err("triager_open", json!({"v": 1, "source": source}));
        assert_eq!(code, "disclosure_refused", "{message}");
    }
    let opened = host.open("public-fixture");
    assert_eq!(opened["disclosure"]["profile"], "public_development");
    assert_eq!(opened["disclosure"]["source_class"], "public_fixture");
    assert_eq!(opened["disclosure"]["remaining_evidence_bytes"], 40);
    let snapshot = opened["snapshot"].as_str().unwrap();

    // Excerpts count against the session's allowance, which is shown and enforced.
    let first = &universe[0];
    let evidence = |record: &Orig| {
        json!({"v": 1, "handle": snapshot, "view": "evidence", "record": record.id(),
               "projection": ["id", "excerpt"]})
    };
    let shown = host.ok("triager_inspect", evidence(first));
    assert_eq!(shown["excerpt"]["text"], first.text.as_str());
    assert_eq!(
        shown["disclosure"]["excerpt_bytes"],
        first.text.len() as u64
    );
    assert_eq!(
        shown["disclosure"]["remaining_evidence_bytes"],
        40 - first.text.len() as u64
    );
    let second = host.ok("triager_inspect", evidence(&universe[1]));
    assert_eq!(second["excerpt"]["clipped"], true);
    assert_eq!(second["disclosure"]["remaining_evidence_bytes"], 0);
    let (code, message) = host.err("triager_inspect", evidence(&universe[2]));
    assert_eq!(code, "disclosure_refused", "{message}");
    // Counts and handles stay available.
    host.ok(
        "triager_inspect",
        json!({"v": 1, "handle": snapshot, "view": "evidence", "record": universe[2].id()}),
    );

    // The private profile shows excerpts of a private source without an allowance.
    let local = Host::new(&entries, HostOptions::default());
    let opened = local.open("private");
    assert_eq!(opened["disclosure"]["profile"], "private_local");
    assert_eq!(opened["disclosure"]["source_class"], "private");
    assert_eq!(
        opened["disclosure"]["remaining_evidence_bytes"],
        Value::Null
    );
    let shown = local.ok(
        "triager_inspect",
        json!({"v": 1, "handle": opened["snapshot"], "view": "evidence",
               "record": first.id(), "projection": ["excerpt"]}),
    );
    assert_eq!(shown["excerpt"]["text"], first.text.as_str());
}
