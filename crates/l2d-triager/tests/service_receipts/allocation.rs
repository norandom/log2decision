//! One budget fills named pools once with reasons and deferrals, and an allocation
//! error does not show the work directory.

use super::*;

#[test]
fn one_budget_fills_named_pools_once_with_reasons_and_deferrals() {
    let entries = auth_entries();
    let universe = oracle(&entries, ".log");
    let host = Host::new(&entries, options(&universe));
    let sets = reduce(&host);

    // The oracle: the populations of the pools, from the fixture alone.
    let a = top_k(&universe, 40);
    let d: Vec<(usize, &Orig)> = universe
        .iter()
        .enumerate()
        .filter(|(_, original)| {
            a.iter().any(|kept| kept.position == original.position)
                && !original.text.contains("login")
        })
        .collect();
    let with = |state: Option<&str>| -> Vec<&Orig> {
        d.iter()
            .filter(|(index, _)| match (c_state(*index), state) {
                (Some("abstain"), None) => true,
                (found, wanted) => found == wanted,
            })
            .map(|(_, original)| *original)
            .collect()
    };
    let mut general = with(Some("in"));
    let unfamiliar = with(None);
    let mut audit = with(Some("out"));
    assert!(
        general.len() > 3,
        "the fixture needs a deferred recommendation"
    );
    assert!(!unfamiliar.is_empty() && audit.len() > 2);
    general.sort_by(|x, y| {
        score_of(&y.text)
            .total_cmp(&score_of(&x.text))
            .then(x.position.cmp(&y.position))
    });
    audit.sort_by_key(|original| {
        (
            l2d_decide::policy::audit_key(&original.id(), 5),
            original.position,
        )
    });
    let mut expected: Vec<(String, &str)> = Vec::new();
    expected.extend(general.iter().take(3).map(|o| (o.id(), "general")));
    expected.extend(unfamiliar.iter().take(2).map(|o| (o.id(), "unfamiliar")));
    expected.extend(audit.iter().take(2).map(|o| (o.id(), "audit")));
    let occurrences =
        |originals: &[&Orig]| -> u64 { originals.iter().map(|o| o.occurrences).sum() };

    let f = allocate(&host, &sets.snapshot, &sets.d, &sets.c);
    assert_eq!(f["kind"], "final");
    assert_eq!(f["capacity"], 7);
    assert_eq!(f["selected"], expected.len() as u64);
    let allocation = &f["allocation"];
    assert_eq!(
        allocation["rule"],
        "named-pools-first-pool-wins-leave-unfilled-fnv1a-audit-v1"
    );
    assert_eq!(allocation["unused"], 7 - expected.len() as u64);
    let pools = allocation["pools"].as_array().unwrap();
    for (pool, (name, population)) in pools.iter().zip([
        ("general", &general),
        ("unfamiliar", &unfamiliar),
        ("audit", &audit),
    ]) {
        assert_eq!(pool["name"], name);
        assert_eq!(
            pool["eligible"],
            json!({"distinct_originals": population.len(), "occurrences": occurrences(population)})
        );
        let taken = population
            .len()
            .min(pool["limit"].as_u64().unwrap() as usize);
        assert_eq!(pool["selected"], taken as u64, "{name}");
        assert_eq!(
            pool["deferred"]["distinct_originals"],
            (population.len() - taken) as u64
        );
        assert_eq!(
            pool["deferred"]["occurrences"],
            occurrences(&population[taken..])
        );
    }
    // The audit and the unfamiliar are drawn outside the candidate expression D ∩ C
    // (C is out for the one, not evaluated for the other), and say so.
    assert_eq!(pools[0]["outside_candidate"], 0);
    assert_eq!(pools[1]["outside_candidate"], pools[1]["selected"]);
    assert_eq!(pools[2]["outside_candidate"], pools[2]["selected"]);
    assert_eq!(
        allocation["outside_candidate"]["distinct_originals"],
        pools[1]["selected"].as_u64().unwrap() + pools[2]["selected"].as_u64().unwrap()
    );
    assert_eq!(
        allocation["candidate"]["distinct_originals"],
        with(Some("in")).len() as u64
    );
    let eligible = general.len() + unfamiliar.len() + audit.len();
    assert_eq!(
        allocation["deferred"]["distinct_originals"],
        (eligible - expected.len()) as u64
    );
    // The final set's reduction within its parent, the snapshot.
    assert_eq!(f["counts"]["in"], expected.len() as u64);
    assert_eq!(f["counts"]["parent"], universe.len() as u64);

    // Its members in the order of the work set, with the pool of every slot.
    let handle = f["set"].as_str().unwrap();
    let rows = host.all_records(handle, json!({"d": sets.d, "c": sets.c}), 2);
    let found: Vec<(String, String)> = rows
        .iter()
        .map(|row| {
            (
                row["id"].as_str().unwrap().to_string(),
                row["allocation"]["pool"].as_str().unwrap().to_string(),
            )
        })
        .collect();
    let wanted: Vec<(String, String)> = expected
        .iter()
        .map(|(id, pool)| (id.clone(), pool.to_string()))
        .collect();
    assert_eq!(found, wanted);
    for (slot, row) in rows.iter().enumerate() {
        assert_eq!(row["allocation"]["slot"], slot as u64 + 1);
        assert_eq!(row["membership"]["d"], "in");
    }
    // By record ID on request, the same members.
    let by_id = host.ok(
        "triager_inspect",
        json!({"v": 1, "handle": handle, "view": "records", "sort": ["record_id_ascending"],
               "limit": 100}),
    );
    let mut sorted: Vec<String> = expected.iter().map(|(id, _)| id.clone()).collect();
    sorted.sort();
    assert_eq!(ids(by_id["rows"].as_array().unwrap()), sorted);

    // Why a slot holds an audited original, and why a recommendation was deferred.
    let audited = &expected[expected.len() - 1].0;
    let evidence = host.ok(
        "triager_inspect",
        json!({"v": 1, "handle": handle, "view": "evidence", "record": audited}),
    );
    let explained = &evidence["explanation"][0]["allocation"];
    assert_eq!(explained["allocation"], "audit");
    assert_eq!(explained["outside_candidate"], true);
    assert!(
        explained["reason"]
            .as_str()
            .unwrap()
            .contains("outside the candidate expression"),
        "{explained}"
    );
    let deferred = general[3].id();
    let evidence = host.ok(
        "triager_inspect",
        json!({"v": 1, "handle": sets.d, "view": "evidence", "record": deferred,
               "sets": {"f": handle}}),
    );
    let explained = &evidence["explanation"][1];
    assert_eq!(explained["state"], "out");
    assert_eq!(explained["allocation"]["deferred"], true);
    assert_eq!(explained["allocation"]["eligible_for"], json!(["general"]));
    // An allocation suggests an order of review: nothing of it is a reviewed mark.
    assert!(
        f["suggestion_only"]
            .as_str()
            .unwrap()
            .contains("no analyst mark")
    );

    // The same request is the same final set; it is allocated once.
    let again = allocate(&host, &sets.snapshot, &sets.d, &sets.c);
    assert_eq!(again["set"], f["set"]);
    assert_eq!(again["cost"], f["cost"]);

    // First pool wins and a short pool leaves its slots unused.
    let overlap = host.ok(
        "triager_compose",
        json!({"v": 1, "mode": "allocate", "snapshot": sets.snapshot,
               "sets": {"d": sets.d, "c": sets.c}, "expr": "d",
               "budget": {"total": 53, "duplicate_rule": "first_pool_wins",
                          "shortfall": "leave_unfilled", "pools": [
                    {"name": "first", "limit": 3, "from": "d",
                     "order": ["score_desc", "record_id_ascending"]},
                    {"name": "second", "limit": 50, "from": {"intersection": ["d", "c"]},
                     "order": ["record_id_ascending"]}]}}),
    );
    let first: Vec<String> = {
        let mut ranked: Vec<&Orig> = d.iter().map(|(_, original)| *original).collect();
        ranked.sort_by(|x, y| {
            score_of(&y.text)
                .total_cmp(&score_of(&x.text))
                .then(x.position.cmp(&y.position))
        });
        ranked.iter().take(3).map(|o| o.id()).collect()
    };
    let taken_twice = general.iter().filter(|o| first.contains(&o.id())).count() as u64;
    let pools = overlap["allocation"]["pools"].as_array().unwrap();
    assert_eq!(pools[1]["taken_by_other_pools"], taken_twice);
    assert_eq!(pools[1]["selected"], general.len() as u64 - taken_twice);
    assert_eq!(
        pools[1]["unused"],
        50 - (general.len() as u64 - taken_twice)
    );
    assert_eq!(overlap["selected"], 3 + general.len() as u64 - taken_twice);
}

/// The error of an allocation is shown without the host's paths: a table of an operand
/// that can no longer be read names the work directory as `<work directory>`.
#[test]
fn an_allocation_error_does_not_show_the_work_directory() {
    let entries = auth_entries();
    let universe = oracle(&entries, ".log");
    let host = Host::new(
        &entries,
        HostOptions {
            tables: l2d_triager::service::TablePlacement::Disk,
            ..options(&universe)
        },
    );
    let sets = reduce(&host);
    // Every table of a set on disk is cut short behind the server's back.
    let mut cut = 0;
    for entry in std::fs::read_dir(host.work()).unwrap() {
        let dir = entry.unwrap().path();
        let states = dir.join("states.bin");
        if states.is_file() {
            std::fs::OpenOptions::new()
                .write(true)
                .open(&states)
                .unwrap()
                .set_len(0)
                .unwrap();
            cut += 1;
        }
    }
    assert!(cut >= 3, "{cut} tables");
    let (code, message) = host.err(
        "triager_compose",
        json!({"v": 1, "mode": "allocate", "snapshot": sets.snapshot,
               "sets": {"d": sets.d, "c": sets.c},
               "expr": {"intersection": ["d", "c"]}, "budget": budget_of_recipe()}),
    );
    assert_eq!(code, "runtime_failure", "{message}");
    assert!(message.contains("<work directory>"), "{message}");
    let root = host.dir.path().to_string_lossy().into_owned();
    assert!(!message.contains(&root), "{message}");
}
