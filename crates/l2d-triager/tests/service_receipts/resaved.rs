//! A final work set or a candidate saved, reopened in another server and saved there
//! again reopens as the same set, generation after generation.

use super::*;

/// Every handle `value` names: a string in the form of a set's or a snapshot's handle.
fn handles_in(value: &Value, found: &mut Vec<String>) {
    match value {
        Value::String(text)
            if ["set-", "view-", "final-", "snap-"]
                .iter()
                .any(|kind| text.starts_with(kind)) =>
        {
            found.push(text.clone());
        }
        Value::Array(items) => items.iter().for_each(|item| handles_in(item, found)),
        Value::Object(fields) => fields.values().for_each(|item| handles_in(item, found)),
        _ => {}
    }
}

/// What a final work set shows of itself in any session: its ordered members with
/// their slots, its allocation, and why every original of `ids` has its slot or none,
/// the handle of the set and its producer left out. The producer is the request the
/// set states, which names the sets of the session.
fn shown(host: &Host, snapshot: &str, f: &str, ids: &[String]) -> Value {
    let overview = host.ok(
        "triager_inspect",
        json!({"v": 1, "handle": f, "view": "overview"}),
    );
    let mut request = overview["artifact"]["operation"].clone();
    request.as_object_mut().unwrap().remove("sets");
    request["kind"] = json!("allocation");
    let explained: Vec<Value> = ids
        .iter()
        .map(|id| {
            let evidence = host.ok(
                "triager_inspect",
                json!({"v": 1, "handle": snapshot, "view": "evidence", "record": id,
                       "sets": {"f": f}}),
            );
            let mut explained = evidence["explanation"][0].clone();
            assert_eq!(explained["handle"], f, "{evidence}");
            assert_eq!(explained["producer"], request, "{evidence}");
            let fields = explained.as_object_mut().unwrap();
            fields.remove("handle");
            fields.remove("producer");
            explained
        })
        .collect();
    json!({"work_set": work_set(host, f), "explained": explained})
}

/// The final work set of the recipe, saved, reopened by another server and saved there
/// again, three times over: each reopen shows the work set the first one shows, which
/// is the one the allocating server shows; the request the reopened allocation states
/// names the sets of the session it is reopened in.
#[test]
fn a_final_work_set_saved_again_after_a_reopen_reopens_as_the_same_work_set() {
    let entries = auth_entries();
    let universe = oracle(&entries, ".log");
    let options = options(&universe);
    let first = Host::new(&entries, options.clone());
    let sets = reduce(&first);
    let made = allocate(&first, &sets.snapshot, &sets.d, &sets.c);
    let f = made["set"].as_str().unwrap().to_string();
    let saved = first.ok("triager_save", json!({"v": 1, "handle": f}));
    let mut receipt = saved["receipt"].as_str().unwrap().to_string();

    let mut ids: Vec<String> = Vec::new();
    let mut generations: Vec<(Value, Value, Value)> = Vec::new();
    for generation in 1..=3 {
        let session = second(&first, &options);
        let opened = session.ok("triager_open", json!({"v": 1, "receipt": receipt}));
        assert_eq!(opened["kind"], "final", "generation {generation}");
        let snapshot = opened["snapshot"].as_str().unwrap();
        let reopened = opened["set"].as_str().unwrap();
        if ids.is_empty() {
            ids = super::ids(&session.all_records(snapshot, json!({}), 100));
        }
        let overview = session.ok(
            "triager_inspect",
            json!({"v": 1, "handle": reopened, "view": "overview"}),
        );
        let shown = shown(&session, snapshot, reopened, &ids);
        let again = session.ok("triager_save", json!({"v": 1, "handle": reopened}));
        assert_eq!(again["kind"], "final", "generation {generation}");
        assert_eq!(
            again["retained"]["distinct_originals"],
            ids.len() as u64,
            "generation {generation}"
        );
        receipt = again["receipt"].as_str().unwrap().to_string();
        generations.push((opened, overview["artifact"].clone(), shown));
    }

    // The first reopen shows what the allocating server shows.
    let (_, _, first_shown) = &generations[0];
    assert!(ids.len() > first_shown["work_set"]["ids"].as_array().unwrap().len());
    assert_eq!(
        first_shown,
        &shown(&first, &sets.snapshot, &f, &ids),
        "the first reopen"
    );
    for (generation, (opened, artifact, shown)) in generations.iter().enumerate() {
        let generation = generation + 1;
        // Every later reopen shows what the first one shows: the members in their order,
        // their slots, pools and reasons, the counts, and why every retained original
        // has its slot or none.
        let (first_opened, first_artifact, _) = &generations[0];
        assert_eq!(shown, first_shown, "generation {generation}");
        for field in ["counts", "occurrence_counts", "capacity", "selected"] {
            assert_eq!(
                artifact[field], first_artifact[field],
                "generation {generation}: {field}"
            );
        }
        for field in ["kind", "counts", "retained", "completeness"] {
            assert_eq!(
                opened[field], first_opened[field],
                "generation {generation}: {field}"
            );
        }
        assert_eq!(
            opened["recipe"]["steps"], first_opened["recipe"]["steps"],
            "generation {generation}"
        );
        // The request names the operands, the score set and the population this session
        // reopened, so that a save writes it with the operands it names.
        let operation = &artifact["operation"];
        let (d, c) = (&operation["sets"]["d"], &operation["sets"]["c"]);
        assert_eq!(
            operation["expr"],
            json!({"intersection": [d, c]}),
            "generation {generation}: {operation}"
        );
        assert_eq!(
            operation["budget"]["pools"][2]["from"],
            json!({"difference": [d, c]}),
            "generation {generation}: {operation}"
        );
        assert_eq!(
            operation["scope"], opened["snapshot"],
            "generation {generation}"
        );
        let session: Vec<&str> = opened["sets"]
            .as_array()
            .unwrap()
            .iter()
            .filter_map(|set| set["handle"].as_str())
            .chain(opened["snapshot"].as_str())
            .collect();
        let mut named = Vec::new();
        handles_in(operation, &mut named);
        assert!(named.len() >= 8, "{operation}");
        for handle in &named {
            assert!(
                session.contains(&handle.as_str()),
                "generation {generation}: {handle} is no set of this session: {operation}"
            );
        }
    }
}

/// A candidate saved beside C, reopened and saved again three times over: every reopen
/// has the members, states and order the saving server has.
#[test]
fn a_candidate_saved_again_after_a_reopen_reopens_with_the_same_members() {
    let entries = auth_entries();
    let universe = oracle(&entries, ".log");
    let options = options(&universe);
    let first = Host::new(&entries, options.clone());
    let sets = reduce(&first);
    let records_here = first.all_records(&sets.d, json!({"c": sets.c}), 7);
    let saved = first.ok(
        "triager_save",
        json!({"v": 1, "handle": sets.d, "sets": {"c": sets.c}}),
    );
    let mut receipt = saved["receipt"].as_str().unwrap().to_string();
    for generation in 1..=3 {
        let session = second(&first, &options);
        let opened = session.ok("triager_open", json!({"v": 1, "receipt": receipt}));
        assert_eq!(opened["kind"], "candidate", "generation {generation}");
        let d = opened["set"].as_str().unwrap();
        let c = opened["sets"]
            .as_array()
            .unwrap()
            .iter()
            .find(|set| set["name"] == "c")
            .unwrap_or_else(|| panic!("C in {opened}"))["handle"]
            .clone();
        assert_eq!(
            session.all_records(d, json!({"c": c}), 7),
            records_here,
            "generation {generation}"
        );
        let again = session.ok(
            "triager_save",
            json!({"v": 1, "handle": d, "sets": {"c": c}}),
        );
        assert_eq!(again["kind"], "candidate");
        receipt = again["receipt"].as_str().unwrap().to_string();
    }
}
