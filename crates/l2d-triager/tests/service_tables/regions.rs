//! A fixture membership gives the eight regions and the unknown combinations of the
//! oracle.

use super::*;

#[test]
fn a_fixture_membership_gives_the_eight_regions_and_the_unknown_combinations() {
    let entries = auth_entries();
    let universe = oracle(&entries, ".log");
    let host = Host::new(&entries, options(&universe));
    let opened = host.open("private");
    let snapshot = opened["snapshot"].as_str().unwrap();
    let a = host.select_top(snapshot, 30);
    let b = host.select_filter(snapshot, "glob", "*login*");
    let c = host.ok(
        "triager_select",
        json!({"v": 1, "scope": snapshot, "producer": {"kind": "membership", "ref": "fixture-c"}}),
    );

    // The oracle: every original with its state in A, B and C.
    let top: Vec<u64> = top_k(&universe, 30).iter().map(|o| o.position).collect();
    let state = |index: usize, original: &Orig| -> [&'static str; 3] {
        [
            if top.contains(&original.position) {
                "in"
            } else {
                "out"
            },
            if original.text.contains("login") {
                "in"
            } else {
                "out"
            },
            match fixture_state(index, original) {
                Some("in") => "in",
                Some("out") => "out",
                _ => "not_evaluated",
            },
        ]
    };
    let mut expected: BTreeMap<String, (u64, u64)> = BTreeMap::new();
    for a in ["in", "out"] {
        for b in ["in", "out"] {
            for c in ["in", "out"] {
                expected.insert(format!("{a}/{b}/{c}"), (0, 0));
            }
        }
    }
    let (mut abstained, mut uncovered) = ((0u64, 0u64), (0u64, 0u64));
    let mut in_c = Vec::new();
    for (index, original) in universe.iter().enumerate() {
        let counts = expected
            .entry(state(index, original).join("/"))
            .or_default();
        counts.0 += 1;
        counts.1 += original.occurrences;
        match fixture_state(index, original) {
            Some("abstain") => {
                abstained.0 += 1;
                abstained.1 += original.occurrences;
            }
            None => {
                uncovered.0 += 1;
                uncovered.1 += original.occurrences;
            }
            Some("in") => in_c.push(original.clone()),
            _ => {}
        }
    }
    assert!(abstained.0 > 0 && uncovered.0 > 0 && !in_c.is_empty());
    // The fixture has every known region and unknown combinations beside them.
    assert_eq!(expected.len(), 12);
    assert!(expected.values().all(|counts| counts.0 > 0), "{expected:?}");

    // C states what it assessed, and why the rest is not evaluated.
    assert_eq!(c["producer"]["kind"], "membership");
    assert_eq!(c["producer"]["ref"], "fixture-c");
    assert_eq!(c["producer"]["content_sha256"].as_str().unwrap().len(), 64);
    assert_eq!(c["counts"]["in"], in_c.len() as u64);
    assert_eq!(c["occurrence_counts"]["in"], occurrences(&in_c));
    assert_eq!(c["counts"]["unknown"], abstained.0 + uncovered.0);
    assert_eq!(c["coverage"]["not_evaluated"], abstained.0 + uncovered.0);
    assert_eq!(
        c["coverage"]["reasons"],
        json!([
            {"reason": "abstained", "distinct_originals": abstained.0, "occurrences": abstained.1},
            {"reason": "outside_producer_coverage", "distinct_originals": uncovered.0,
             "occurrences": uncovered.1},
        ])
    );
    assert_eq!(c["complete"], false);
    assert_eq!(c["cost"]["archive_scans"], 0);
    assert_eq!(c["cost"]["rows_scored"], 0);

    let sets = json!({"a": a["set"], "b": b["set"], "c": c["set"]});
    let regions = host.ok(
        "triager_inspect",
        json!({"v": 1, "handle": snapshot, "view": "regions", "sets": sets}),
    );
    assert_eq!(regions["regions"].as_array().unwrap().len(), 8);
    assert_eq!(regions_of(&regions), expected);
    let unknown: (u64, u64) = expected
        .iter()
        .filter(|(key, _)| key.contains("not_evaluated"))
        .fold((0, 0), |sum, (_, counts)| {
            (sum.0 + counts.0, sum.1 + counts.1)
        });
    assert_eq!(regions["unknown"]["distinct_originals"], unknown.0);
    assert_eq!(regions["unknown"]["occurrences"], unknown.1);
    assert_eq!(regions["complete"], false);

    // "What did C miss": assessed negatives apart from what it never assessed.
    let missed = host.ok(
        "triager_compose",
        json!({"v": 1, "mode": "view", "snapshot": snapshot, "sets": sets,
               "expr": {"difference": [{"union": ["a", "b"]}, "c"]}}),
    );
    let candidates = |c: &str| -> u64 {
        expected
            .iter()
            .filter(|(key, _)| key.ends_with(c) && !key.starts_with("out/out"))
            .map(|(_, counts)| counts.0)
            .sum()
    };
    assert_eq!(missed["counts"]["in"], candidates("/out"));
    assert_eq!(missed["counts"]["unknown"], candidates("not_evaluated"));
    assert_eq!(
        missed["coverage"]["reasons"][0]["reason"],
        "operand_not_evaluated"
    );

    // The evidence of a record names the reason it is not evaluated.
    for (wanted, reason) in [
        (Some("abstain"), "abstained"),
        (None, "outside_producer_coverage"),
    ] {
        let (_, original) = universe
            .iter()
            .enumerate()
            .find(|(index, original)| fixture_state(*index, original) == wanted)
            .unwrap();
        let evidence = host.ok(
            "triager_inspect",
            json!({"v": 1, "handle": snapshot, "view": "evidence", "record": original.id(),
                   "sets": {"c": c["set"]}}),
        );
        assert_eq!(evidence["membership"]["c"]["state"], "not_evaluated");
        assert_eq!(evidence["explanation"][0]["reason"], reason, "{evidence}");
    }

    // Within a population the fixture is evaluated only there.
    let narrowed = host.ok(
        "triager_select",
        json!({"v": 1, "scope": b["set"], "producer": {"kind": "membership", "ref": "fixture-c"}}),
    );
    let within: u64 = expected
        .iter()
        .filter(|(key, _)| key.contains("/in/") && !key.ends_with("not_evaluated"))
        .map(|(_, counts)| counts.0)
        .sum();
    assert_eq!(narrowed["coverage"]["evaluated"], within);
    assert_eq!(narrowed["cost"]["reused"]["set"], c["set"]);
    // The file is read once to bind its content and once more for its lines; a
    // derived selection still reads it once, and says so.
    let bytes = c["producer"]["bytes"].as_u64().unwrap();
    assert_eq!(bytes, fixture(&universe).len() as u64);
    assert_eq!(c["cost"]["membership_bytes_read"], 2 * bytes);
    assert_eq!(narrowed["cost"]["membership_bytes_read"], bytes);

    // What is no membership of this snapshot is refused, and nothing is committed.
    for (reference, code, needle) in [
        ("absent", "unknown_membership", "registered no membership"),
        ("foreign", "refused", "line 2"),
        ("conflict", "refused", "line 3"),
        ("malformed", "refused", "line 1"),
        ("tab-separated", "refused", "JSON lines"),
    ] {
        let (found, message) = host.err(
            "triager_select",
            json!({"v": 1, "scope": snapshot, "producer": {"kind": "membership", "ref": reference}}),
        );
        assert_eq!(found, code, "{reference}: {message}");
        assert!(message.contains(needle), "{reference}: {message}");
    }
}
