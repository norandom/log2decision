//! Triager task 1.3, requirements 1.2, 2.3 and 6.2: membership and scores kept on
//! disk give the reduction they give in memory, across batch sizes, spilled
//! deduplication and a relation on disk; a deterministic fixture membership gives the
//! eight known regions and the unknown combinations of an independent oracle.

#[path = "../support/mod.rs"]
mod support;

use std::collections::BTreeMap;

use l2d_triager::scope::IndexPlacement;
use l2d_triager::service::TablePlacement;
use serde_json::{Value, json};
use support::{Host, HostOptions, Orig, auth_entries, membership_line, occurrences, oracle, top_k};

mod disk;
mod membership;
mod regions;

/// What the fixture producer says of the original at `index` of the universe: it
/// did not assess every third original nor any rejected challenge, abstained on every
/// fifth of the rest and recommends every fifth.
fn fixture_state(index: usize, original: &Orig) -> Option<&'static str> {
    if index % 3 == 2 || original.text.starts_with("challenge") {
        return None;
    }
    Some(match index % 5 {
        0 => "in",
        1 => "abstain",
        _ => "out",
    })
}

fn fixture(universe: &[Orig]) -> String {
    let mut lines = String::new();
    // Not in the order of the record IDs: the file is joined by key.
    for (index, original) in universe.iter().enumerate().rev() {
        if let Some(state) = fixture_state(index, original) {
            lines.push_str(&membership_line(&original.id(), state));
        }
    }
    lines
}

fn options(universe: &[Orig]) -> HostOptions {
    let first = universe[0].id();
    let second = universe[1].id();
    HostOptions {
        memberships: vec![
            ("fixture-c".into(), fixture(universe)),
            (
                "foreign".into(),
                membership_line(&first, "in") + &membership_line("r-00000000deadbeef", "out"),
            ),
            (
                "conflict".into(),
                membership_line(&first, "in")
                    + &membership_line(&second, "out")
                    + &membership_line(&first, "out"),
            ),
            ("malformed".into(), membership_line(&first, "maybe")),
            // The tab-separated form of task 1.3.
            ("tab-separated".into(), format!("{first}\tin\n")),
            (
                "too-long".into(),
                membership_line(&first, "in")
                    + &format!(
                        "{{\"id\": \"{second}\", \"state\": \"in\"{}}}\n",
                        " ".repeat(100)
                    ),
            ),
        ],
        ..HostOptions::default()
    }
}

fn row_ids(rows: &[Value]) -> Vec<String> {
    rows.iter()
        .map(|row| row["id"].as_str().unwrap().to_string())
        .collect()
}

/// The regions of a result as a map from the membership of a region to its counts.
fn regions_of(result: &Value) -> BTreeMap<String, (u64, u64)> {
    let mut regions = BTreeMap::new();
    for list in ["regions", "unknown_regions"] {
        for region in result[list].as_array().unwrap() {
            let key: Vec<String> = ["a", "b", "c"]
                .iter()
                .filter_map(|name| region["membership"][name].as_str())
                .map(str::to_string)
                .collect();
            let counts = (
                region["distinct_originals"].as_u64().unwrap(),
                region["occurrences"].as_u64().unwrap(),
            );
            if list == "regions" || counts.0 > 0 {
                assert!(regions.insert(key.join("/"), counts).is_none());
            }
        }
    }
    regions
}

/// One reduction from the archive to A, B, the fixture C, D = A - B and E = D and C,
/// with everything about it that does not depend on how it was computed.
fn reduce(options: HostOptions, on_disk: bool) -> Value {
    let entries = auth_entries();
    let host = Host::new(&entries, options);
    let opened = host.open("private");
    let snapshot = opened["snapshot"].as_str().unwrap();
    eprintln!(
        "relation ordered on disk: {}, entries read at once: {}, deduplication on disk: {}",
        opened["cost"]["index_ordered_on_disk"],
        opened["cost"]["entries_at_once"],
        opened["cost"]["dedup_on_disk"]
    );
    let a = host.select_top(snapshot, 30);
    let b = host.select_filter(snapshot, "glob", "*login*");
    let c = host.ok(
        "triager_select",
        json!({"v": 1, "scope": snapshot, "producer": {"kind": "membership", "ref": "fixture-c"}}),
    );
    let sets = json!({"a": a["set"], "b": b["set"], "c": c["set"]});
    let d = host.ok(
        "triager_compose",
        json!({"v": 1, "mode": "view", "snapshot": snapshot, "sets": sets,
               "expr": {"difference": ["a", "b"]}}),
    );
    let e = host.ok(
        "triager_compose",
        json!({"v": 1, "mode": "view", "snapshot": snapshot, "scope": d["view"],
               "sets": {"d": d["view"], "c": c["set"]}, "expr": {"intersection": ["d", "c"]}}),
    );
    for made in [&a, &b, &c, &d, &e] {
        assert_eq!(made["cost"]["tables_on_disk"], on_disk, "{made}");
        assert_eq!(
            made["cost"]["disk_bytes"].as_u64().unwrap() > 0,
            on_disk,
            "{made}"
        );
    }
    if on_disk {
        // The tables are files of the work directory while the service lives.
        let files: Vec<String> = std::fs::read_dir(host.work())
            .unwrap()
            .flat_map(|dir| std::fs::read_dir(dir.unwrap().path()).unwrap())
            .map(|file| file.unwrap().file_name().to_string_lossy().into_owned())
            .collect();
        assert_eq!(
            files.iter().filter(|name| *name == "states.bin").count(),
            5,
            "{files:?}"
        );
        assert_eq!(files.iter().filter(|name| *name == "scores.bin").count(), 1);
    }
    let regions = host.ok(
        "triager_inspect",
        json!({"v": 1, "handle": snapshot, "view": "regions", "sets": sets}),
    );
    let within_d = host.ok(
        "triager_inspect",
        json!({"v": 1, "handle": d["view"], "view": "regions", "sets": {"c": c["set"]}}),
    );
    let d_rows = host.all_records(d["view"].as_str().unwrap(), sets.clone(), 4);
    let e_rows = host.all_records(e["view"].as_str().unwrap(), sets.clone(), 100);
    let c_rows = host.all_records(c["set"].as_str().unwrap(), sets.clone(), 9);
    let evidence = host.ok(
        "triager_inspect",
        json!({"v": 1, "handle": d["view"], "view": "evidence", "record": d_rows[0]["id"],
               "sets": sets}),
    );
    let stable = |made: &Value| {
        json!({"handle": made.get("set").or(made.get("view")), "revision": made["revision"],
               "counts": made["counts"], "occurrence_counts": made["occurrence_counts"],
               "coverage": made["coverage"]})
    };
    let mut outcome = json!({
        "counts": opened["counts"],
        "a": stable(&a), "b": stable(&b), "c": stable(&c), "d": stable(&d), "e": stable(&e),
        "regions": {"known": regions["regions"], "unknown": regions["unknown_regions"],
                    "total_unknown": regions["unknown"]},
        "within_d": {"known": within_d["regions"], "unknown": within_d["unknown_regions"]},
        "d_rows": d_rows, "e_rows": e_rows, "c_rows": c_rows,
        "explanation": evidence["explanation"], "membership": evidence["membership"],
    });
    // Every host has a directory of its own, and a handle binds the path of its
    // source: the handles are left out, the revisions of the memberships are not.
    fn scrub(value: &mut Value) {
        match value {
            Value::String(text) => {
                for kind in ["set-", "view-", "snap-"] {
                    if text.starts_with(kind) {
                        *text = kind.to_string();
                    }
                }
            }
            Value::Array(items) => items.iter_mut().for_each(scrub),
            Value::Object(fields) => fields.values_mut().for_each(scrub),
            _ => {}
        }
    }
    scrub(&mut outcome);
    let Host { dir, service } = host;
    drop(service);
    assert!(
        std::fs::read_dir(dir.path().join("work")).map_or(true, |mut left| left.next().is_none()),
        "the work directory is emptied with the service"
    );
    outcome
}

/// Where two results first differ, with the two values there.
fn difference(found: &Value, expected: &Value, at: &str) -> Option<String> {
    match (found, expected) {
        (Value::Object(found), Value::Object(expected)) => {
            found.keys().chain(expected.keys()).find_map(|key| {
                difference(
                    found.get(key).unwrap_or(&Value::Null),
                    expected.get(key).unwrap_or(&Value::Null),
                    &format!("{at}.{key}"),
                )
            })
        }
        (Value::Array(found), Value::Array(expected)) if found.len() == expected.len() => found
            .iter()
            .zip(expected)
            .enumerate()
            .find_map(|(index, (found, expected))| {
                difference(found, expected, &format!("{at}[{index}]"))
            }),
        (Value::Array(found), Value::Array(expected)) => Some(format!(
            "{at}: {} items and {} expected",
            found.len(),
            expected.len()
        )),
        _ if found == expected => None,
        _ => Some(format!("{at}: {found} and {expected} expected")),
    }
}
