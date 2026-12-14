//! Check archive reduction, row explanations
//! and interruption during spill.

use super::*;

#[test]
fn an_mcp_client_reduces_an_archive_to_a_minus_b_and_explains_one_row() {
    let scratch = fitted("reduce");
    let entries = web_entries();
    let archive = scratch.archive("logs.zip", &entries);

    // The existing command paths on the same archive and entry filter.
    let scored = scratch.json(&[
        "baseline",
        "score",
        "--input",
        &archive,
        "--baseline",
        "web",
        "--entry",
        "*.log",
        "--limit",
        "100000",
        "--work-dir",
        &scratch.arg("scored"),
    ]);
    let entry_index = |path: &str| entries.iter().position(|(name, _)| name == path).unwrap();
    // (position, ratio, text), in the order of the top-k rule.
    let mut ranked: Vec<(u64, f32, String)> = scored["scores"]
        .as_array()
        .unwrap()
        .iter()
        .map(|row| {
            let position = ArchivePosition {
                entry: entry_index(row["entry"].as_str().unwrap()) as u32,
                line: row["line"].as_u64().unwrap(),
            }
            .pack();
            (
                position,
                row["ratio"].as_f64().unwrap() as f32,
                row["text"].as_str().unwrap().to_string(),
            )
        })
        .collect();
    assert_eq!(scored["rows_omitted"], 0);
    let originals = ranked.len() as u64;
    ranked.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
    let k = 25;
    let mut native_a: Vec<u64> = ranked[..k].iter().map(|row| row.0).collect();
    native_a.sort_unstable();
    scratch.json(&[
        "discover",
        "search",
        "--input",
        &archive,
        "--entry",
        "*.log",
        "--glob",
        "*login*",
        "--out",
        &scratch.arg("selected"),
    ]);
    let mut budget =
        MemoryBudget::observe_with(&MemorySettings::default(), || Ok(8 * GIB)).unwrap();
    let selection =
        SelectionSet::load(&scratch.path("selected").join("selection.json"), &budget).unwrap();
    let native_b: Vec<u64> = selection
        .members()
        .iter()
        .map(|member| match member {
            Member::Position(position) => *position,
            Member::StoreId(id) => panic!("a store member {id}"),
        })
        .collect();
    let native_d: Vec<u64> = native_a
        .iter()
        .copied()
        .filter(|position| !native_b.contains(position))
        .collect();
    let overlap = native_a.len() - native_d.len();
    assert!(
        overlap > 0 && !native_d.is_empty(),
        "the fixture has both regions"
    );

    // The same reduction from an MCP client.
    let mut client = Client::spawn(
        &scratch,
        &["--memory-limit", "512MB"],
        &["--source", &format!("logs={archive}")],
    );
    let listed = client.request("tools/list", json!({}));
    assert_eq!(listed["result"]["tools"].as_array().unwrap().len(), 7);
    let opened = client.ok(
        "triager_open",
        json!({"v": 1, "source": {"ref": "logs", "entries": ["*.log"]}}),
    );
    let snapshot = opened["snapshot"].as_str().unwrap().to_string();
    // Resource figures and source identity are those of the existing command.
    assert_eq!(opened["counts"]["distinct_originals"], originals);
    assert_eq!(
        opened["counts"]["distinct_originals"],
        scored["input"]["distinct_texts"]
    );
    assert_eq!(
        opened["completeness"]["records_scanned"],
        scored["input"]["records"]
    );
    assert_eq!(
        opened["completeness"]["skipped_records"],
        scored["input"]["skipped_count"]
    );
    assert_eq!(
        opened["completeness"]["entries_read"],
        scored["input"]["entries_read"]
    );
    assert_eq!(
        opened["source"]["content_sha256"],
        scored["input"]["content_sha256"]
    );
    assert_eq!(opened["counts"]["occurrences"], scored["input"]["records"]);

    let select_a = json!({"v": 1, "scope": snapshot, "idempotency_key": "set-a", "producer": {
        "kind": "score", "model": "web", "top_k": k, "ties": "record_id_ascending"}});
    let set_a = client.ok("triager_select", select_a.clone());
    assert_eq!(
        set_a["producer"]["scorer"]["revision"],
        scored["scorer"]["revision"]
    );
    assert_eq!(
        set_a["producer"]["scorer"]["kind"],
        scored["scorer"]["kind"]
    );
    assert_eq!(set_a["cost"]["records_scanned"], scored["input"]["records"]);
    assert_eq!(set_a["cost"]["rows_scored"], scored["scored"]);
    let set_b = client.ok(
        "triager_select",
        json!({"v": 1, "scope": snapshot,
               "producer": {"kind": "filter", "syntax": "glob", "query": "*login*"}}),
    );
    let (a, b) = (
        set_a["set"].as_str().unwrap().to_string(),
        set_b["set"].as_str().unwrap().to_string(),
    );
    let expect = |positions: &[u64]| positions.iter().map(|p| record_id(*p)).collect::<Vec<_>>();
    assert_eq!(ids(&client.records(&a, json!({}))), expect(&native_a));
    assert_eq!(ids(&client.records(&b, json!({}))), expect(&native_b));

    // Counts first: the overlap, then A minus B.
    let regions = client.ok(
        "triager_inspect",
        json!({"v": 1, "handle": snapshot, "view": "regions", "sets": {"a": a, "b": b}}),
    );
    let both = regions["regions"]
        .as_array()
        .unwrap()
        .iter()
        .find(|row| row["membership"] == json!({"a": "in", "b": "in"}))
        .unwrap();
    assert_eq!(both["distinct_originals"], overlap as u64);
    let view = client.ok(
        "triager_compose",
        json!({"v": 1, "mode": "view", "snapshot": snapshot, "sets": {"a": a, "b": b},
               "expr": {"difference": ["a", "b"]}}),
    );
    let d = view["view"].as_str().unwrap().to_string();
    assert_eq!(view["counts"]["parent"], originals);
    assert_eq!(view["counts"]["in"], native_d.len() as u64);
    assert_eq!(view["counts"]["unknown"], 0);
    assert_eq!(
        view["occurrence_counts"]["parent"],
        scored["input"]["records"]
    );
    let rows = client.records(&d, json!({"a": a, "b": b}));
    assert_eq!(ids(&rows), expect(&native_d));

    // One explanatory row, with the score and the text the existing command gave.
    let first = ranked
        .iter()
        .find(|row| row.0 == native_d[0])
        .unwrap()
        .clone();
    let evidence = client.ok(
        "triager_inspect",
        json!({"v": 1, "handle": d, "view": "evidence", "record": record_id(first.0),
               "sets": {"a": a, "b": b},
               "projection": ["id", "locator", "occurrences", "membership", "explanation", "excerpt"]}),
    );
    assert_eq!(evidence["excerpt"]["text"], first.2.as_str());
    assert_eq!(
        evidence["membership"],
        json!({"a": {"state": "in"}, "b": {"state": "out"}})
    );
    let explained = evidence["explanation"].as_array().unwrap();
    let of_a = explained.iter().find(|item| item["set"] == "a").unwrap();
    assert!(
        (of_a["score"].as_f64().unwrap() as f32 - first.1).abs() < 1e-6,
        "{of_a}"
    );
    let rank = ranked.iter().position(|row| row.0 == first.0).unwrap() + 1;
    assert_eq!(of_a["rank"], rank as u64);
    let position = ArchivePosition::unpack(first.0);
    assert_eq!(
        evidence["record"]["locator"]["entry"],
        entries[position.entry as usize].0.as_str()
    );
    assert_eq!(evidence["record"]["locator"]["line"], position.line);

    // A completed request replayed with its key: the same result, no second run.
    let before = client.activity(&snapshot);
    let (replayed, _) = client.tool("triager_select", select_a);
    assert_eq!(replayed, set_a);
    assert_eq!(client.activity(&snapshot), before);
    client.close();

    // The manifest of the existing score run names the same source: its rows join to
    // the same originals in a scope over the archive, and another archive is refused.
    let manifest =
        ScoreManifest::load(&scratch.path("scored").join("manifest.json"), &budget).unwrap();
    assert_eq!(
        manifest.scorer.revision,
        scored["scorer"]["revision"].as_str().unwrap()
    );
    assert_eq!(manifest.rows, originals);
    let zip = ZipInputSettings {
        entries: vec!["*.log".into()],
        ..ZipInputSettings::default()
    };
    let (scope, _summary) = Scope::open_archive(
        Path::new(&archive),
        &zip,
        &ScopeSettings::new(scratch.path("scope")),
        &mut budget,
    )
    .unwrap();
    let mut joined = Vec::new();
    scope
        .join_keys(
            &manifest.source,
            native_a
                .iter()
                .map(|position| NativeKey::Position(*position)),
            &mut budget,
            |_, original| {
                joined.push(record_id(original.id.0));
                Ok(())
            },
        )
        .unwrap();
    assert_eq!(joined, expect(&native_a));
    let mut changed = entries.clone();
    changed[0].1.push("GET /page/new 200".into());
    let other = scratch.archive("other.zip", &changed);
    let (other_scope, _summary) = Scope::open_archive(
        Path::new(&other),
        &zip,
        &ScopeSettings::new(scratch.path("other-scope")),
        &mut budget,
    )
    .unwrap();
    let refused = other_scope
        .join_keys(
            &manifest.source,
            [NativeKey::Position(native_a[0])],
            &mut budget,
            |_, _| Ok(()),
        )
        .unwrap_err();
    assert!(
        refused.to_string().contains("the source changed"),
        "{refused}"
    );
}

#[test]
fn an_mcp_client_interrupts_a_job_during_spill_and_keeps_what_was_committed() {
    let scratch = fitted("interrupt");
    let entries: Vec<(String, Vec<String>)> = (0..3)
        .map(|entry| {
            let lines = (0..20_000)
                .map(|line| format!("GET /page/{entry}/{line}?login={} 200", line % 13))
                .collect();
            (format!("run/part-{entry}.log"), lines)
        })
        .collect();
    let archive = scratch.archive("long.zip", &entries);
    let mut client = Client::spawn(
        &scratch,
        &["--memory-limit", "512MB", "--batch-rows", "1024"],
        &[
            "--source",
            &format!("long={archive}"),
            "--inline-wait-ms",
            "0",
            "--dedup-set-texts",
            "2000",
            "--work-dir",
            &scratch.arg("work"),
        ],
    );
    let opened = client.ok("triager_open", json!({"v": 1, "source": {"ref": "long"}}));
    let snapshot = opened["snapshot"].as_str().unwrap().to_string();
    assert_eq!(opened["counts"]["distinct_originals"], 60_000);
    assert_eq!(opened["cost"]["dedup_on_disk"], true);
    let committed = client.ok(
        "triager_select",
        json!({"v": 1, "scope": snapshot,
               "producer": {"kind": "filter", "syntax": "glob", "query": "*/1999?login=*"}}),
    );
    let handle = committed["set"].as_str().unwrap().to_string();
    assert_eq!(committed["counts"]["in"], 3);

    let (started, is_error) = client.tool(
        "triager_select",
        json!({"v": 1, "scope": snapshot, "idempotency_key": "long-a", "producer": {
            "kind": "score", "model": "web", "top_k": 500, "ties": "record_id_ascending"}}),
    );
    assert!(!is_error, "{started}");
    assert_eq!(started["status"], "running");
    let job = started["job"].as_str().unwrap().to_string();
    let begun = Instant::now();
    loop {
        let status = client.job(&job, "status");
        // Another test's command may hold the host for a moment.
        assert!(
            matches!(status["status"].as_str(), Some("waiting" | "running")),
            "{status}"
        );
        if status["progress"]["spilled"] == true {
            break;
        }
        assert!(begun.elapsed() < Duration::from_secs(120), "{status}");
        std::thread::sleep(Duration::from_millis(1));
    }
    let cancel = client.job(&job, "cancel");
    assert!(
        matches!(
            cancel["status"].as_str().unwrap(),
            "cancel_requested" | "cancelled"
        ),
        "{cancel}"
    );
    let ended = client.wait(&job);
    assert_eq!(ended["status"], "cancelled", "{ended}");
    assert!(ended.get("result").is_none(), "no partial set: {ended}");

    // What was committed before stays usable, and nothing of the job is left.
    let rows = client.records(&handle, json!({}));
    assert_eq!(rows.len(), 3);
    let left: Vec<String> = std::fs::read_dir(scratch.path("work"))
        .unwrap()
        .map(|entry| entry.unwrap().file_name().to_string_lossy().into_owned())
        .collect();
    assert!(
        left.iter().all(|name| name.starts_with("snapshot-")),
        "{left:?}"
    );
    client.close();
    assert!(
        std::fs::read_dir(scratch.path("work")).map_or(true, |mut left| left.next().is_none()),
        "the work directory is emptied when the server ends"
    );
}
