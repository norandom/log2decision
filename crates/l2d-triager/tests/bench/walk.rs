//! The keyboard walk: the workbench makes the calls of an MCP client, and drawing makes
//! none.

use super::*;

#[test]
fn the_keyboard_walk_makes_the_calls_of_an_mcp_client_and_drawing_makes_none() {
    let entries = auth_entries();
    let universe = oracle(&entries, ".log");
    let options = options(&universe);
    let dir = tempfile::tempdir().unwrap();
    write_archive(&dir.path().join("private.zip"), &entries);
    write_archive(&dir.path().join("public.zip"), &entries);
    let (service, bound) = opened(dir.path(), &options);
    let get = |name: &str| {
        bound
            .iter()
            .find(|(bound, _)| bound == name)
            .unwrap()
            .1
            .as_str()
            .unwrap()
            .to_string()
    };
    let (s, a, b, c) = (get("S"), get("A"), get("B"), get("C"));
    let start_at = Start::from_bindings(&bound).unwrap();
    assert_eq!(start_at.named.len(), 3);
    let trace = dir.path().join("trace.jsonl");
    let mut bench = Workbench::new(service, start_at, Some(&trace)).unwrap();
    bench.settle();
    assert_eq!(bench.active_handle(), s);
    let root = bench.render_text(120, 32);
    assert!(
        root.contains(&format!("{} originals", universe.len())),
        "{root}"
    );

    // A − B by key, against the same composition made as an MCP client.
    press(&mut bench, KeyCode::Char('1'));
    bench.settle();
    let d = bench.active_handle().to_string();
    let direct = call(
        bench.service(),
        "triager_compose",
        json!({"v": 1, "mode": "view", "snapshot": s, "sets": {"a": a, "b": b},
               "expr": {"intersection": [{"state": {"set": "a", "is": "in"}},
                                         {"state": {"set": "b", "is": "out"}}]}}),
    );
    assert_eq!(direct["view"], d, "the key composes the same view");
    let difference = call(
        bench.service(),
        "triager_compose",
        json!({"v": 1, "mode": "view", "snapshot": s, "sets": {"a": a, "b": b},
               "expr": {"difference": ["a", "b"]}}),
    );
    assert_eq!(direct["counts"], difference["counts"]);
    let counts = &direct["counts"];
    let screen = bench.render_text(120, 32);
    let header = format!(
        "{}/{} originals",
        counts["in"].as_u64().unwrap(),
        counts["parent"].as_u64().unwrap()
    );
    assert!(screen.contains(&header), "{header} in\n{screen}");
    let page = bench.summary();
    let shown: Vec<&str> = page["page"]["rows"]
        .as_array()
        .unwrap()
        .iter()
        .map(|row| row["id"].as_str().unwrap())
        .collect();
    let all = ids(bench.service(), &d);
    assert_eq!(shown, all[..shown.len()]);

    // Drawing at other sizes, resizing the panes and redrawing make no call.
    let (before, calls_before) = work(bench.service(), &s);
    for (width, height) in [(80, 24), (200, 60), (60, 18), (120, 32)] {
        bench.render_text(width, height);
    }
    for key in [']', ']', '[', '+', '+', '-'] {
        press(&mut bench, KeyCode::Char(key));
        bench.render_text(80, 24);
    }
    assert!(!bench.busy());
    let (after, calls_after) = work(bench.service(), &s);
    assert_eq!(after, before, "work counters after resizing");
    assert_eq!(
        calls_after,
        calls_before + 1,
        "only the second overview was called"
    );

    // The siblings inside D: C in, then back and C not evaluated.
    press(&mut bench, KeyCode::Char('i'));
    bench.settle();
    let recommended = bench.active_handle().to_string();
    assert_ne!(recommended, d);
    press(&mut bench, KeyCode::Char('b'));
    assert_eq!(bench.active_handle(), d, "back returns to D");
    press(&mut bench, KeyCode::Char('u'));
    bench.settle();
    let unknown = bench.summary();
    let direct_unknown = call(
        bench.service(),
        "triager_compose",
        json!({"v": 1, "mode": "view", "snapshot": s, "scope": d, "sets": {"c": c},
               "expr": {"state": {"set": "c", "is": "not_evaluated"}}}),
    );
    assert_eq!(unknown["view"]["handle"], direct_unknown["view"]);
    press(&mut bench, KeyCode::Char('b'));

    // A search inside D: a filter selection scoped to D, then its overlap with D.
    press(&mut bench, KeyCode::Char('/'));
    type_text(&mut bench, "*failed*");
    press(&mut bench, KeyCode::Enter);
    bench.settle();
    let searched = bench.active_handle().to_string();
    let selection = call(
        bench.service(),
        "triager_select",
        json!({"v": 1, "scope": d, "producer": {"kind": "filter", "syntax": "glob",
               "query": "*failed*"}}),
    );
    let overlap = call(
        bench.service(),
        "triager_compose",
        json!({"v": 1, "mode": "view", "snapshot": s, "scope": d,
               "sets": {"p": d, "s": selection["set"]}, "expr": {"intersection": ["p", "s"]}}),
    );
    assert_eq!(overlap["view"], searched);
    assert!(
        ids(bench.service(), &searched)
            .iter()
            .all(|id| all.contains(id))
    );
    press(&mut bench, KeyCode::Char('b'));

    // A field drill from the sidebar: the values of `user`, then one value.
    press(&mut bench, KeyCode::Tab);
    press(&mut bench, KeyCode::Tab);
    let fields = bench.render_text(120, 32);
    assert!(fields.contains("user"), "{fields}");
    // The built-in `source` comes first, then the declared `user`.
    press(&mut bench, KeyCode::Down);
    press(&mut bench, KeyCode::Enter);
    bench.settle();
    let menu = bench.render_text(120, 32);
    assert!(
        menu.contains("user · ") && menu.contains("values by occurrences"),
        "{menu}"
    );
    press(&mut bench, KeyCode::Enter);
    bench.settle();
    let drilled = bench.summary();
    assert_eq!(drilled["view"]["kind"], "view", "{drilled}");
    let title = drilled["view"]["title"].as_str().unwrap();
    let action = match title.strip_prefix("user = ") {
        Some(value) => json!({"kind": "field", "field": "user", "value": value}),
        None => {
            assert_eq!(title, "user missing", "{drilled}");
            json!({"kind": "field", "field": "user", "missing": true})
        }
    };
    let refined = call(
        bench.service(),
        "triager_refine",
        json!({"v": 1, "set": d, "action": action}),
    );
    assert_eq!(drilled["view"]["handle"], refined["view"], "{refined}");
    assert_eq!(
        drilled["members"]["distinct_originals"],
        refined["counts"]["in"]
    );
    press(&mut bench, KeyCode::Char('b'));
    press(&mut bench, KeyCode::Tab);

    // Evidence of the first original of D, then its excerpt from the source.
    press(&mut bench, KeyCode::Enter);
    bench.settle();
    let evidence = bench.render_text(120, 40);
    assert!(evidence.contains("Why it is here"), "{evidence}");
    let (scans_before, _) = work(bench.service(), &s);
    press(&mut bench, KeyCode::Char('x'));
    bench.settle();
    let excerpt = bench.render_text(120, 40);
    assert!(excerpt.contains("Excerpt ("), "{excerpt}");
    let (scans_after, _) = work(bench.service(), &s);
    assert_eq!(
        scans_after["archive_scans"].as_u64().unwrap(),
        scans_before["archive_scans"].as_u64().unwrap() + 1,
        "an excerpt is one read of the source"
    );
    press(&mut bench, KeyCode::Esc);

    // Allocate once from D: the ordered IDs of the same allocation as an MCP client
    // (requirement 5.4).
    press(&mut bench, KeyCode::Char('f'));
    for _ in 0..8 {
        press(&mut bench, KeyCode::Backspace);
    }
    type_text(&mut bench, "3 2 2 7");
    press(&mut bench, KeyCode::Enter);
    bench.settle();
    let terminal_final = bench.active_handle().to_string();
    assert!(terminal_final.starts_with("final-"), "{terminal_final}");
    let mcp_final = call(
        bench.service(),
        "triager_compose",
        json!({"v": 1, "mode": "allocate", "snapshot": s, "sets": {"d": d, "c": c},
               "expr": {"intersection": ["d", "c"]}, "budget": {"total": 7,
               "duplicate_rule": "first_pool_wins", "shortfall": "leave_unfilled", "pools": [
               {"name": "general", "limit": 3, "from": {"intersection": ["d", "c"]},
                "order": ["score_desc", "record_id_ascending"]},
               {"name": "unfamiliar", "limit": 2, "from": {"intersection": ["d",
                 {"state": {"set": "c", "is": "not_evaluated"}}]}, "order": ["record_id_ascending"]},
               {"name": "audit", "limit": 2, "from": {"difference": ["d", "c"]},
                "order": ["seeded_hash", "record_id_ascending"], "seed": 7}]}}),
    );
    assert_eq!(mcp_final["set"], terminal_final);
    let ordered = ids(bench.service(), &terminal_final);
    assert_eq!(ordered.len(), 7);
    let final_screen = bench.render_text(120, 32);
    assert!(final_screen.contains("audit #"), "{final_screen}");
    press(&mut bench, KeyCode::Char('f'));
    assert!(
        bench.summary()["notice"]
            .as_str()
            .unwrap()
            .contains("Already allocated")
    );

    // Save, then reopen the receipt in a second server: the same ordered IDs.
    press(&mut bench, KeyCode::Char('s'));
    let saved = bench.summary();
    let notice = saved["notice"].as_str().unwrap();
    let receipt = notice
        .split_whitespace()
        .find(|word| word.starts_with("rcpt-"))
        .unwrap()
        .to_string();
    let mut second_options = options.clone();
    second_options.inline_wait = Some(Duration::from_millis(20));
    let work_dir = tempfile::tempdir().unwrap();
    let mut config = support::config(dir.path(), "project-one", &second_options);
    config.work_root = work_dir.path().join("work");
    let second = Service::start(
        config,
        support::budget(&second_options),
        Box::new(support::TestScorers {
            delay: Duration::ZERO,
        }),
    )
    .unwrap();
    let reopened = call(&second, "triager_open", json!({"v": 1, "receipt": receipt}));
    let mut there = Workbench::new(second, Start::from_reopened(&reopened).unwrap(), None).unwrap();
    let summary = there.summary();
    assert_eq!(summary["view"]["kind"], "final");
    let reopened_ids: Vec<String> = summary["page"]["rows"]
        .as_array()
        .unwrap()
        .iter()
        .map(|row| row["id"].as_str().unwrap().to_string())
        .collect();
    assert_eq!(reopened_ids, ordered);
    let (activity, _) = work(there.service(), reopened["snapshot"].as_str().unwrap());
    assert_eq!(activity["archive_scans"], 0);
    assert_eq!(activity["rows_scored"], 0);
    // The excerpt of a reopened record comes from the registered source.
    press(&mut there, KeyCode::Enter);
    there.settle();
    press(&mut there, KeyCode::Char('x'));
    there.settle();
    assert!(there.render_text(120, 40).contains("Excerpt ("));

    // The trace keeps layout and drawing apart from the calls.
    let trace = std::fs::read_to_string(&trace).unwrap();
    let events: Vec<Value> = trace
        .lines()
        .map(|line| serde_json::from_str(line).unwrap())
        .collect();
    assert!(events.iter().any(|event| event["event"] == "call"));
    assert!(events.iter().any(|event| event["event"] == "key"));
}
