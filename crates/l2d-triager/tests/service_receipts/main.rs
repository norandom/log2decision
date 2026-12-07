//! Triager task 2.2, requirements 2.3, 3.1, 3.2, 3.3, 4.1, 4.3, 6.1 and 6.3: one
//! review budget allocated once over named pools against an independent oracle; a
//! candidate view and a final work set saved as receipts and reopened by other
//! servers without their source and without new work, and saved there again; atomic,
//! checked receipts, a damaged one refused and never by a worker that panics, and one
//! made by hand read only where a save writes a set; the recipe of a receipt replayed
//! on the same and on a changed source, also when it was saved from reopened sets; and a
//! late job that completes under the parent it was started in.

#[path = "../support/mod.rs"]
mod support;

use std::time::Duration;

use l2d_triager::service::Service;
use serde_json::{Value, json};
use support::{
    Host, HostOptions, Orig, auth_entries, budget, config, membership_line, oracle, record_id,
    score_of, top_k, write_archive,
};

mod allocation;
mod crafted;
mod damaged;
mod evidence;
mod published;
mod reopen;
mod replay;
mod replayed;
mod resaved;
mod sources;

/// What the stand-in for C says of the original at `index` of the universe.
fn c_state(index: usize) -> Option<&'static str> {
    match index % 4 {
        0 => Some("in"),
        1 => Some("out"),
        2 => Some("abstain"),
        _ => None,
    }
}

fn c_file(universe: &[Orig]) -> String {
    universe
        .iter()
        .enumerate()
        .rev()
        .filter_map(|(index, original)| {
            c_state(index).map(|state| membership_line(&original.id(), state))
        })
        .collect()
}

fn options(universe: &[Orig]) -> HostOptions {
    HostOptions {
        memberships: vec![("c".into(), c_file(universe))],
        ..HostOptions::default()
    }
}

/// Another server of the same project over the same sources and receipts, with a
/// work directory of its own: a second client session.
fn second(first: &Host, options: &HostOptions) -> Host {
    let work = tempfile::tempdir().unwrap();
    let mut config = config(first.dir.path(), "project-one", options);
    config.work_root = work.path().join("work");
    let service = Service::start(
        config,
        budget(options),
        Box::new(support::TestScorers {
            delay: options.delay,
        }),
    )
    .unwrap();
    Host { dir: work, service }
}

/// The handles of the sets of the recipe: A, B, C and D = A − B.
struct Sets {
    snapshot: String,
    a: String,
    b: String,
    c: String,
    d: String,
}

fn reduce(host: &Host) -> Sets {
    let snapshot = host.open("private")["snapshot"]
        .as_str()
        .unwrap()
        .to_string();
    let a = host.select_top(&snapshot, 40)["set"]
        .as_str()
        .unwrap()
        .to_string();
    let b = host.select_filter(&snapshot, "glob", "*login*")["set"]
        .as_str()
        .unwrap()
        .to_string();
    let c = host.ok(
        "triager_select",
        json!({"v": 1, "scope": snapshot, "producer": {"kind": "membership", "ref": "c"}}),
    )["set"]
        .as_str()
        .unwrap()
        .to_string();
    let d = host.ok(
        "triager_compose",
        json!({"v": 1, "mode": "view", "snapshot": snapshot,
               "sets": {"a": a, "b": b}, "expr": {"difference": ["a", "b"]}}),
    )["view"]
        .as_str()
        .unwrap()
        .to_string();
    Sets {
        snapshot,
        a,
        b,
        c,
        d,
    }
}

/// The budget of the worked recipe at fixture scale: recommendations by score, the
/// unfamiliar by record ID, and a seeded audit of assessed passes outside the
/// candidate expression.
fn budget_of_recipe() -> Value {
    json!({"total": 7, "duplicate_rule": "first_pool_wins", "shortfall": "leave_unfilled",
           "pools": [
               {"name": "general", "limit": 3, "from": {"intersection": ["d", "c"]},
                "order": ["score_desc", "record_id_ascending"]},
               {"name": "unfamiliar", "limit": 2,
                "from": {"intersection": ["d", {"state": {"set": "c", "is": "not_evaluated"}}]},
                "order": ["record_id_ascending"]},
               {"name": "audit", "limit": 2, "from": {"difference": ["d", "c"]},
                "order": ["seeded_hash", "record_id_ascending"], "seed": 5}]})
}

fn allocate(host: &Host, snapshot: &str, d: &str, c: &str) -> Value {
    host.ok(
        "triager_compose",
        json!({"v": 1, "mode": "allocate", "snapshot": snapshot, "sets": {"d": d, "c": c},
               "expr": {"intersection": ["d", "c"]}, "budget": budget_of_recipe()}),
    )
}

fn ids(rows: &[Value]) -> Vec<String> {
    rows.iter()
        .map(|row| row["id"].as_str().unwrap().to_string())
        .collect()
}

/// The ordered work set, its pools and its counts: what two servers must agree on.
fn work_set(host: &Host, f: &str) -> Value {
    let rows = host.all_records(f, json!({}), 3);
    let overview = host.ok(
        "triager_inspect",
        json!({"v": 1, "handle": f, "view": "overview"}),
    );
    let allocation = overview["artifact"]["allocation"].clone();
    json!({
        "ids": ids(&rows),
        "allocations": rows.iter().map(|row| row["allocation"].clone()).collect::<Vec<_>>(),
        "allocation": allocation,
    })
}

/// A third session, as [`second`].
fn second_of(first: &Host, options: &HostOptions) -> Host {
    second(first, options)
}
