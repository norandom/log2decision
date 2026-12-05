//! Selections: a filter selects what the selection search selects, a threshold selects
//! every score at or above it, and a set made inside another keeps what it did not
//! evaluate unknown.

use super::*;

#[test]
fn a_filter_selects_what_the_existing_selection_search_selects() {
    let entries = auth_entries();
    let host = Host::new(&entries, HostOptions::default());
    let opened = host.open("private");
    let snapshot = opened["snapshot"].as_str().unwrap();
    let zip = ZipInputSettings {
        entries: vec!["*.log".into()],
        ..ZipInputSettings::default()
    };
    for (syntax, query, native) in [
        (
            "literal",
            "login failed",
            SearchQuery::literal("login failed"),
        ),
        ("glob", "*login*", SearchQuery::glob("*login*")),
        (
            "glob",
            "GET /page/1? 200",
            SearchQuery::glob("GET /page/1? 200"),
        ),
        (
            "regex",
            r"user=u0[1-3]\b",
            SearchQuery::regex(r"user=u0[1-3]\b"),
        ),
    ] {
        let mut budget =
            MemoryBudget::observe_with(&MemorySettings::default(), || Ok(8 * GIB)).unwrap();
        let (selection, summary) = SelectionSet::search_archive(
            "native",
            native,
            SearchSettings::default(),
            &host.dir.path().join("private.zip"),
            &zip,
            &mut budget,
        )
        .unwrap();
        let expected: Vec<String> = selection
            .members()
            .iter()
            .map(|member| match member {
                Member::Position(position) => record_id(*position),
                Member::StoreId(id) => panic!("a store member {id}"),
            })
            .collect();
        assert!(!expected.is_empty(), "{syntax} {query}");
        let set = host.select_filter(snapshot, syntax, query);
        let rows = host.all_records(set["set"].as_str().unwrap(), json!({}), 100);
        assert_eq!(row_ids(&rows), expected, "{syntax} {query}");
        // The resource figures of the scan are those of the existing search.
        assert_eq!(set["cost"]["records_scanned"], summary.input.records);
        assert_eq!(
            set["cost"]["distinct_originals"],
            summary.input.distinct_texts
        );
        assert_eq!(
            set["cost"]["records_skipped"],
            summary.input.skipped.len() as u64
        );
        assert_eq!(set["cost"]["entries_read"], summary.read().count() as u64);
        assert_eq!(set["cost"]["archive_scans"], 1);
    }
}

#[test]
fn a_threshold_selects_every_score_at_or_above_it() {
    let entries = auth_entries();
    let universe = oracle(&entries, ".log");
    let host = Host::new(&entries, HostOptions::default());
    let opened = host.open("private");
    let snapshot = opened["snapshot"].as_str().unwrap();
    let set = host.ok(
        "triager_select",
        json!({"v": 1, "scope": snapshot,
               "producer": {"kind": "score", "model": "sum", "threshold": 0.75}}),
    );
    let expected: Vec<Orig> = universe
        .iter()
        .filter(|original| score_of(&original.text) >= 0.75)
        .cloned()
        .collect();
    assert_eq!(set["producer"]["threshold"], 0.75);
    assert_eq!(
        row_ids(&host.all_records(set["set"].as_str().unwrap(), json!({}), 100)),
        ids(&expected)
    );
}

#[test]
fn a_set_made_inside_another_keeps_what_it_did_not_evaluate_unknown() {
    let entries = auth_entries();
    let universe = oracle(&entries, ".log");
    let a = top_k(&universe, 40);
    let host = Host::new(&entries, HostOptions::default());
    let opened = host.open("private");
    let snapshot = opened["snapshot"].as_str().unwrap();
    let set_a = host.select_top(snapshot, 40);
    let handle_a = set_a["set"].as_str().unwrap();

    // B evaluated only inside A: its parent is A, and outside A it is not evaluated.
    let inside = host.select_filter(handle_a, "glob", "*login*");
    let handle_inside = inside["set"].as_str().unwrap();
    let matching: Vec<Orig> = a
        .iter()
        .filter(|original| original.text.contains("login"))
        .cloned()
        .collect();
    assert_eq!(inside["scope"], handle_a);
    assert_eq!(count(&inside, "counts", "parent"), 40);
    assert_eq!(count(&inside, "counts", "in"), matching.len() as u64);
    assert_eq!(
        count(&inside, "counts", "out"),
        (a.len() - matching.len()) as u64
    );
    assert_eq!(
        inside["outside_scope"]["distinct_originals"],
        (universe.len() - 40) as u64
    );
    assert_eq!(inside["outside_scope"]["reason"], "outside_producer_scope");

    // A wider score set minus that B: `in - not_evaluated` stays unknown.
    let wide = top_k(&universe, 90);
    let set_wide = host.select_top(snapshot, 90);
    let handle_wide = set_wide["set"].as_str().unwrap();
    let view = host.ok(
        "triager_compose",
        json!({"v": 1, "mode": "view", "snapshot": snapshot,
               "sets": {"w": handle_wide, "b": handle_inside},
               "expr": {"difference": ["w", "b"]}}),
    );
    let in_a: BTreeSet<u64> = a.iter().map(|original| original.position).collect();
    let known_in: Vec<Orig> = wide
        .iter()
        .filter(|original| in_a.contains(&original.position) && !original.text.contains("login"))
        .cloned()
        .collect();
    let unknown: Vec<Orig> = wide
        .iter()
        .filter(|original| !in_a.contains(&original.position))
        .cloned()
        .collect();
    assert_eq!(unknown.len(), 50);
    assert_eq!(count(&view, "counts", "in"), known_in.len() as u64);
    assert_eq!(count(&view, "counts", "unknown"), 50);
    assert_eq!(
        count(&view, "counts", "out"),
        (universe.len() - known_in.len() - 50) as u64
    );
    assert_eq!(
        count(&view, "occurrence_counts", "unknown"),
        occurrences(&unknown)
    );
    assert_eq!(view["complete"], false);
    assert_eq!(view["coverage"]["not_evaluated"], 50);
    assert_eq!(
        row_ids(&host.all_records(view["view"].as_str().unwrap(), json!({}), 100)),
        ids(&known_in)
    );

    // Union and intersection follow the same three-valued rules.
    let union = host.ok(
        "triager_compose",
        json!({"v": 1, "mode": "view", "snapshot": snapshot,
               "sets": {"w": handle_wide, "b": handle_inside},
               "expr": {"union": ["w", "b"]}}),
    );
    // In W is in; out of W and outside A is unknown, since B was not evaluated there.
    assert_eq!(count(&union, "counts", "in"), 90);
    assert_eq!(
        count(&union, "counts", "unknown"),
        (universe.len() - 90) as u64
    );
    let intersection = host.ok(
        "triager_compose",
        json!({"v": 1, "mode": "view", "snapshot": snapshot,
               "sets": {"w": handle_wide, "b": handle_inside},
               "expr": {"intersection": ["w", "b"]}}),
    );
    assert_eq!(count(&intersection, "counts", "in"), matching.len() as u64);
    assert_eq!(count(&intersection, "counts", "unknown"), 50);

    // Inverting a region within the declared population keeps the unknowns apart:
    // the receipts of the region and of its complement add up to the parent.
    let inverted = host.ok(
        "triager_compose",
        json!({"v": 1, "mode": "view", "snapshot": snapshot,
               "sets": {"w": handle_wide, "b": handle_inside},
               "expr": {"complement": [{"difference": ["w", "b"]}]}}),
    );
    assert_eq!(
        count(&inverted, "counts", "in"),
        (universe.len() - known_in.len() - 50) as u64
    );
    assert_eq!(count(&inverted, "counts", "out"), known_in.len() as u64);
    assert_eq!(count(&inverted, "counts", "unknown"), 50);
    assert_eq!(
        inverted["operation"]["expr"]["complement"][0]["difference"][0],
        handle_wide
    );

    // The regions keep known overlap and unknown coverage apart, and reconcile.
    let regions = host.ok(
        "triager_inspect",
        json!({"v": 1, "handle": snapshot, "view": "regions",
               "sets": {"w": handle_wide, "b": handle_inside}}),
    );
    let known: u64 = regions["regions"]
        .as_array()
        .unwrap()
        .iter()
        .map(|row| row["distinct_originals"].as_u64().unwrap())
        .sum();
    let unknown_rows = regions["unknown_regions"].as_array().unwrap();
    let not_known: u64 = unknown_rows
        .iter()
        .map(|row| row["distinct_originals"].as_u64().unwrap())
        .sum();
    assert_eq!(known + not_known, universe.len() as u64);
    assert_eq!(not_known, (universe.len() - 40) as u64);
    assert!(
        unknown_rows.iter().any(|row| row["membership"]
            == json!({"w": "in", "b": "not_evaluated"})
            && row["distinct_originals"] == 50),
        "{regions}"
    );
    assert_eq!(regions["complete"], false);

    // Three sets: the eight fully known regions, "none" included, and the unknown
    // combinations beside them.
    let three = host.ok(
        "triager_inspect",
        json!({"v": 1, "handle": snapshot, "view": "regions",
               "sets": {"a": handle_a, "w": handle_wide, "b": handle_inside}}),
    );
    let eight = three["regions"].as_array().unwrap();
    assert_eq!(eight.len(), 8);
    assert_eq!(
        eight[0]["membership"],
        json!({"a": "in", "b": "in", "w": "in"})
    );
    assert_eq!(eight[0]["distinct_originals"], matching.len() as u64);
    assert_eq!(
        eight[7]["membership"],
        json!({"a": "out", "b": "out", "w": "out"})
    );
    // Outside A the filter was not evaluated, so no region there is fully known.
    assert_eq!(eight[7]["distinct_originals"], 0);
    let all: u64 = eight
        .iter()
        .chain(three["unknown_regions"].as_array().unwrap())
        .map(|row| row["distinct_originals"].as_u64().unwrap())
        .sum();
    assert_eq!(all, universe.len() as u64);
    assert_eq!(
        three["unknown"]["distinct_originals"],
        (universe.len() - 40) as u64
    );
    let (code, _) = host.err(
        "triager_inspect",
        json!({"v": 1, "handle": snapshot, "view": "regions",
               "sets": {"a": handle_a, "w": handle_wide, "b": handle_inside, "d": handle_a}}),
    );
    assert_eq!(code, "invalid_arguments");

    // A view is a scope: the share of the parent it keeps is measured against it.
    let child = host.ok(
        "triager_compose",
        json!({"v": 1, "mode": "view", "snapshot": snapshot, "scope": handle_a,
               "sets": {"b": handle_inside}, "expr": "b"}),
    );
    assert_eq!(child["parent"], handle_a);
    assert_eq!(count(&child, "counts", "parent"), 40);
    assert_eq!(count(&child, "counts", "in"), matching.len() as u64);
    assert_eq!(child["root"]["distinct_originals"], universe.len() as u64);

    // Evidence of a record the view does not hold is refused, with its state.
    let outside = &unknown[0];
    let (code, message) = host.err(
        "triager_inspect",
        json!({"v": 1, "handle": view["view"], "view": "evidence", "record": outside.id()}),
    );
    assert_eq!(code, "record_not_in_scope");
    assert!(message.contains("not_evaluated"), "{message}");
}
