//! The reduction to A - B matches the oracle at every batch size and spill.

use super::*;

fn both(a: &[Orig], b: &[Orig]) -> Vec<Orig> {
    let b: BTreeSet<u64> = b.iter().map(|original| original.position).collect();
    a.iter()
        .filter(|original| b.contains(&original.position))
        .cloned()
        .collect()
}

/// What one reduction gave, to compare between batch sizes, spill and index placement.
#[derive(Debug, PartialEq)]
struct Reduction {
    /// The revisions of A, of B and of the view: digests of each membership. The
    /// handles and the snapshot's relation also bind the archive's path.
    revisions: [String; 3],
    d_ids: Vec<String>,
    regions: Value,
}

fn reduce(options: HostOptions) -> Reduction {
    let entries = auth_entries();
    let universe = oracle(&entries, ".log");
    let a = top_k(&universe, 40);
    let b: Vec<Orig> = universe
        .iter()
        .filter(|original| original.text.contains("login"))
        .cloned()
        .collect();
    let host = Host::new(&entries, options);

    // Open: both denominators, and what the entry filter left out, with its unit.
    let opened = host.open("private");
    let snapshot = opened["snapshot"].as_str().unwrap().to_string();
    assert_eq!(opened["status"], "ready");
    assert_eq!(
        opened["counts"]["distinct_originals"],
        universe.len() as u64
    );
    assert_eq!(opened["counts"]["occurrences"], occurrences(&universe));
    assert_eq!(opened["completeness"]["complete"], true);
    assert_eq!(opened["completeness"]["entries_read"], 2);
    assert_eq!(opened["completeness"]["entries_excluded"], 1);
    assert_eq!(opened["completeness"]["reasons"][0]["unit"], "entries");
    assert_eq!(opened["source"]["entries"], json!(["*.log"]));

    // A and B with their scorer and filter revisions.
    let set_a = host.select_top(&snapshot, 40);
    assert_eq!(set_a["producer"]["scorer"]["revision"], "rev-1");
    assert_eq!(set_a["producer"]["ties"], "record_id_ascending");
    assert_eq!(count(&set_a, "counts", "parent"), universe.len() as u64);
    assert_eq!(count(&set_a, "counts", "in"), 40);
    assert_eq!(count(&set_a, "counts", "out"), universe.len() as u64 - 40);
    assert_eq!(count(&set_a, "counts", "unknown"), 0);
    assert_eq!(count(&set_a, "occurrence_counts", "in"), occurrences(&a));
    assert_eq!(
        count(&set_a, "occurrence_counts", "parent"),
        occurrences(&universe)
    );
    let set_b = host.select_filter(&snapshot, "glob", "*login*");
    assert_eq!(set_b["producer"]["query"], "*login*");
    assert_eq!(count(&set_b, "counts", "in"), b.len() as u64);
    assert_eq!(count(&set_b, "occurrence_counts", "in"), occurrences(&b));
    let (handle_a, handle_b) = (
        set_a["set"].as_str().unwrap().to_string(),
        set_b["set"].as_str().unwrap().to_string(),
    );
    assert_eq!(
        row_ids(&host.all_records(&handle_a, json!({}), 25)),
        ids(&a)
    );
    assert_eq!(
        row_ids(&host.all_records(&handle_b, json!({}), 100)),
        ids(&b)
    );

    // The overlap: counts first, in both units, reconciling to the parent.
    let regions = host.ok(
        "triager_inspect",
        json!({"v": 1, "handle": snapshot, "view": "regions",
               "sets": {"a": handle_a, "b": handle_b}}),
    );
    let region = |a_state: &str, b_state: &str| -> (u64, u64) {
        let found: Vec<&Value> = regions["regions"]
            .as_array()
            .unwrap()
            .iter()
            .filter(|row| row["membership"]["a"] == a_state && row["membership"]["b"] == b_state)
            .collect();
        assert_eq!(found.len(), 1, "{regions}");
        (
            found[0]["distinct_originals"].as_u64().unwrap(),
            found[0]["occurrences"].as_u64().unwrap(),
        )
    };
    let overlap = both(&a, &b);
    let a_only = minus(&a, &b);
    let b_only = minus(&b, &a);
    assert!(!overlap.is_empty() && !a_only.is_empty() && !b_only.is_empty());
    assert_eq!(
        region("in", "in"),
        (overlap.len() as u64, occurrences(&overlap))
    );
    assert_eq!(
        region("in", "out"),
        (a_only.len() as u64, occurrences(&a_only))
    );
    assert_eq!(
        region("out", "in"),
        (b_only.len() as u64, occurrences(&b_only))
    );
    let none = universe.len() - overlap.len() - a_only.len() - b_only.len();
    assert_eq!(region("out", "out").0, none as u64);
    assert_eq!(regions["regions"].as_array().unwrap().len(), 4);
    assert_eq!(regions["unknown_regions"], json!([]));
    assert_eq!(
        regions["parent"]["distinct_originals"],
        universe.len() as u64
    );
    assert_eq!(regions["snapshot"], snapshot.as_str());

    // A minus B as a view: the reduction receipt in both units.
    let view = host.ok(
        "triager_compose",
        json!({"v": 1, "mode": "view", "snapshot": snapshot,
               "sets": {"a": handle_a, "b": handle_b}, "expr": {"difference": ["a", "b"]}}),
    );
    let handle_d = view["view"].as_str().unwrap().to_string();
    assert_eq!(view["parent"], snapshot.as_str());
    assert_eq!(view["counts"]["unit"], "distinct_originals");
    assert_eq!(count(&view, "counts", "parent"), universe.len() as u64);
    assert_eq!(count(&view, "counts", "in"), a_only.len() as u64);
    assert_eq!(
        count(&view, "counts", "out"),
        (universe.len() - a_only.len()) as u64
    );
    assert_eq!(count(&view, "counts", "unknown"), 0);
    assert_eq!(
        count(&view, "occurrence_counts", "in"),
        occurrences(&a_only)
    );
    assert_eq!(
        count(&view, "occurrence_counts", "parent"),
        occurrences(&universe)
    );
    assert_eq!(view["complete"], true);
    let share = view["counts"]["retained_share"].as_f64().unwrap();
    assert!((share - a_only.len() as f64 / universe.len() as f64).abs() < 1e-9);

    // Its members, paged by an opaque cursor, with their memberships.
    let rows = host.all_records(&handle_d, json!({"a": handle_a, "b": handle_b}), 7);
    assert_eq!(row_ids(&rows), ids(&a_only));
    for (row, original) in rows.iter().zip(&a_only) {
        assert_eq!(row["membership"], json!({"a": "in", "b": "out"}));
        assert_eq!(row["occurrences"], original.occurrences);
        assert_eq!(row["locator"]["entry"], original.entry.as_str());
        assert_eq!(row["locator"]["line"], original.line);
    }

    // One explanatory row: why it is in A, why not in B, and its text.
    let first = &a_only[0];
    let evidence = host.ok(
        "triager_inspect",
        json!({"v": 1, "handle": handle_d, "view": "evidence", "record": first.id(),
               "sets": {"a": handle_a, "b": handle_b},
               "projection": ["id", "locator", "occurrences", "membership", "explanation", "excerpt"]}),
    );
    assert_eq!(evidence["record"]["id"], first.id().as_str());
    assert_eq!(evidence["record"]["occurrences"], first.occurrences);
    assert_eq!(evidence["membership"]["a"]["state"], "in");
    assert_eq!(evidence["membership"]["b"]["state"], "out");
    assert_eq!(evidence["excerpt"]["text"], first.text.as_str());
    assert_eq!(evidence["excerpt"]["clipped"], false);
    let explained = evidence["explanation"].as_array().unwrap();
    let of_a = explained.iter().find(|item| item["set"] == "a").unwrap();
    assert!((of_a["score"].as_f64().unwrap() - f64::from(score_of(&first.text))).abs() < 1e-6);
    let mut ranked: Vec<&Orig> = universe.iter().collect();
    ranked.sort_by(|x, y| {
        score_of(&y.text)
            .total_cmp(&score_of(&x.text))
            .then(x.position.cmp(&y.position))
    });
    let rank = ranked
        .iter()
        .position(|original| original.position == first.position)
        .unwrap()
        + 1;
    assert_eq!(of_a["rank"], rank as u64);
    let of_b = explained.iter().find(|item| item["set"] == "b").unwrap();
    assert_eq!(of_b["matched"], false);
    assert_eq!(of_b["producer"]["query"], "*login*");

    let revision = |value: &Value| value["revision"].as_str().unwrap().to_string();
    Reduction {
        revisions: [revision(&set_a), revision(&set_b), revision(&view)],
        d_ids: row_ids(&rows),
        regions: regions["regions"].clone(),
    }
}

#[test]
fn the_reduction_to_a_minus_b_matches_the_oracle_at_every_batch_size_and_spill() {
    let reference = reduce(HostOptions::default());
    for (batch_rows, dedup_set_texts, index) in [
        (Some(64), None, IndexPlacement::MemoryWhenAdmitted),
        (Some(64), Some(50), IndexPlacement::Disk),
        (None, Some(10), IndexPlacement::MemoryWhenAdmitted),
        (Some(7), Some(100), IndexPlacement::Disk),
    ] {
        let other = reduce(HostOptions {
            batch_rows,
            dedup_set_texts,
            index,
            ..HostOptions::default()
        });
        assert_eq!(
            other, reference,
            "batch {batch_rows:?}, set {dedup_set_texts:?}, {index:?}"
        );
    }
}
