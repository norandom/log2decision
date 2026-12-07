//! A receipt saved from reopened sets replays: the producer of every reopened set names
//! the sets of the session that reopened it, by their place among the sets it was made
//! from, so the recipe a save writes makes the same work set again from the source,
//! generation after generation. A receipt whose descriptions name the sets of an
//! earlier session still reopens, and a save of it says that its recipe cannot be
//! replayed.

use super::damaged::parts_of;
use super::*;

/// Runs the recipe of `receipt` in another session of `host`; returns that session and
/// the result of the recipe's save.
fn replayed(host: &Host, options: &HostOptions, receipt: &str) -> (Host, Value) {
    let session = second(host, options);
    let mut output = Vec::new();
    let ran = l2d_triager::mcp::run_recipe(&session.service, receipt, &mut output);
    let output = String::from_utf8(output).unwrap();
    if let Err(error) = ran {
        panic!("the recipe of {receipt} does not replay: {error}\n{output}");
    }
    let last: Value = serde_json::from_str(output.lines().last().unwrap()).unwrap();
    assert_eq!(last["tool"], "triager_save", "{last}");
    (session, last["result"].clone())
}

/// The header of the receipt `receipt` of `host`.
fn header_of(host: &Host, receipt: &Value) -> Value {
    parts_of(host, receipt).0.header()
}

/// Every string of `value` in the form of a set's or a snapshot's handle.
fn set_handles(value: &Value, found: &mut Vec<String>) {
    match value {
        Value::String(text)
            if ["set-", "view-", "final-", "snap-"]
                .iter()
                .any(|kind| text.starts_with(kind)) =>
        {
            found.push(text.clone());
        }
        Value::Array(items) => items.iter().for_each(|item| set_handles(item, found)),
        Value::Object(fields) => fields.values().for_each(|item| set_handles(item, found)),
        _ => {}
    }
}

/// `value` with every string that `names` maps replaced by what it maps to.
fn translated(value: &Value, names: &[(String, String)]) -> Value {
    match value {
        Value::String(text) => names
            .iter()
            .find(|(from, _)| from == text)
            .map_or_else(|| value.clone(), |(_, to)| json!(to)),
        Value::Array(items) => items.iter().map(|item| translated(item, names)).collect(),
        Value::Object(fields) => Value::Object(
            fields
                .iter()
                .map(|(key, item)| (key.clone(), translated(item, names)))
                .collect(),
        ),
        other => other.clone(),
    }
}

/// The final work set of the recipe, saved, reopened in another server and saved there,
/// twice over: the recipe of every receipt saved after a reopen replays on the source
/// to the work set the allocating server made, with the same members in the same order
/// and the content of the first receipt.
#[test]
fn a_final_work_set_saved_from_reopened_sets_replays_to_the_same_work_set() {
    let entries = auth_entries();
    let universe = oracle(&entries, ".log");
    let options = options(&universe);
    let first = Host::new(&entries, options.clone());
    let sets = reduce(&first);
    let made = allocate(&first, &sets.snapshot, &sets.d, &sets.c);
    let f = made["set"].as_str().unwrap().to_string();
    let here = work_set(&first, &f);
    let saved = first.ok("triager_save", json!({"v": 1, "handle": f}));
    let mut receipt = saved["receipt"].as_str().unwrap().to_string();
    for round in 1..=2 {
        let session = second(&first, &options);
        let opened = session.ok("triager_open", json!({"v": 1, "receipt": receipt}));
        let again = session.ok("triager_save", json!({"v": 1, "handle": opened["set"]}));
        assert_eq!(
            again["recipe"]["replayable"], true,
            "round {round}: {again}"
        );
        receipt = again["receipt"].as_str().unwrap().to_string();
        let (replay, result) = replayed(&first, &options, &receipt);
        assert_eq!(
            result["set"],
            json!(f),
            "round {round}: the handles of the first server"
        );
        assert_eq!(work_set(&replay, &f), here, "round {round}");
        assert_eq!(
            result["content_sha256"], saved["content_sha256"],
            "round {round}: the content of the first receipt"
        );
        assert_eq!(result["lineage"]["parent_receipt"], json!(receipt));
    }
}

/// A final work set saved beside a Venn set, a pattern set, a neighbour set and an
/// issued batch, reopened and saved again twice. Of the producers a reopened set keeps,
/// a view's expression and a final work set's request name sets: each names, in every
/// receipt, only sets the set was made from and the population it was made in, the same
/// sets by their place as the receipt before. Score, filter, membership, Venn, pattern,
/// neighbour and issued-batch producers name no set and stay as they were saved; the
/// refinement and run handles of the last three are kept as the first server named them.
#[test]
fn every_producer_a_reopened_set_keeps_names_the_sets_of_the_session_that_saves_it() {
    let entries = auth_entries();
    let universe = oracle(&entries, ".log");
    let options = HostOptions {
        policies: vec!["v1".into()],
        ..options(&universe)
    };
    let first = Host::new(&entries, options.clone());
    let sets = reduce(&first);
    let opened = first.open("private");
    let decided: Vec<&Orig> = universe
        .iter()
        .filter(|original| original.text.contains("login failed"))
        .step_by(2)
        .collect();
    let path = first.dir.path().join("private.zip");
    let report = super::evidence::policy_report(
        &path.to_string_lossy(),
        &opened["source"]["content_sha256"],
        &decided,
    );
    std::fs::write(first.dir.path().join("policy-v1.json"), report.to_string()).unwrap();
    let select = |producer: Value, scope: &str| {
        first.ok(
            "triager_select",
            json!({"v": 1, "scope": scope, "producer": producer}),
        )
    };
    let venn = select(
        json!({"kind": "recommend", "method": "venn", "policy": "v1",
               "membership": "investigate_or_review"}),
        &sets.snapshot,
    )["set"]
        .clone();
    let members = ids(&first.all_records(&sets.b, json!({}), 100));
    let refinement = first.ok(
        "triager_refine",
        json!({"v": 1, "set": sets.b, "action": {"kind": "patterns"}}),
    );
    let pattern = select(
        json!({"kind": "filter", "syntax": "pattern", "refinement": refinement["refinement"],
               "pattern": refinement["patterns"][0]["pattern"]}),
        &sets.snapshot,
    )["set"]
        .clone();
    let near = first.ok(
        "triager_refine",
        json!({"v": 1, "refinement": refinement["refinement"], "action": {
            "kind": "neighbours", "exemplar": members[2], "method": "character_trigram",
            "top_k": 7, "radius": 0.7}}),
    )["set"]
        .clone();
    let issue = |producer: Value| {
        let mut producer = producer;
        producer["kind"] = json!("recommend");
        producer["method"] = json!("issued_batch");
        select(producer, &sets.b)
    };
    let batch = issue(json!({"action": "issue", "limit": 6}));
    issue(
        json!({"action": "submit", "batch": batch["batch"], "expected_revision": 1,
               "model": "dev/model@1", "prompt_revision": "p1",
               "items": [{"id": batch["records"][0]["id"], "outcome": "recommend",
                          "reason": "repeated failures"}]}),
    );
    let judged = issue(json!({"action": "collect"}))["set"].clone();
    let f = allocate(&first, &sets.snapshot, &sets.d, &sets.c)["set"].clone();
    let beside = json!({"v": venn, "p": pattern, "n": near, "j": judged});
    let saved = first.ok("triager_save", json!({"v": 1, "handle": f, "sets": beside}));
    assert_eq!(saved["recipe"]["replayable"], false, "{saved}");

    // What names a set, in the first receipt: the view's expression and the request.
    let mut header = header_of(&first, &saved["receipt"]);
    for set in header["sets"].as_array().unwrap() {
        let mut named = Vec::new();
        set_handles(&set["producer"], &mut named);
        let origin = set["origin"]["kind"].as_str().unwrap();
        assert_eq!(
            !named.is_empty(),
            ["expression", "allocation"].contains(&origin),
            "{origin}: {named:?}"
        );
        let text = set["producer"].to_string();
        let foreign = ["refn-", "run-"].iter().any(|kind| text.contains(kind));
        assert_eq!(
            foreign,
            ["pattern", "neighbours", "issued_batch"].contains(&origin),
            "{origin}: {text}"
        );
    }
    let mut receipt = saved["receipt"].clone();
    for generation in 2..=3 {
        let session = second(&first, &options);
        let opened = session.ok("triager_open", json!({"v": 1, "receipt": receipt}));
        let reopened = |name: &str| -> Value {
            opened["sets"]
                .as_array()
                .unwrap()
                .iter()
                .find(|set| set["name"] == name)
                .unwrap_or_else(|| panic!("{name} in {opened}"))["handle"]
                .clone()
        };
        let beside = json!({"v": reopened("v"), "p": reopened("p"), "n": reopened("n"),
                            "j": reopened("j")});
        let again = session.ok(
            "triager_save",
            json!({"v": 1, "handle": opened["set"], "sets": beside}),
        );
        assert_eq!(again["recipe"]["replayable"], false, "{again}");
        let next = header_of(&first, &again["receipt"]);
        // This session's handles, mapped to those of the receipt it reopened.
        let at = header["sets"]
            .as_array()
            .unwrap()
            .iter()
            .position(|set| set["kind"] == "final")
            .unwrap();
        let mut names: Vec<(String, String)> = opened["sets"]
            .as_array()
            .unwrap()
            .iter()
            .map(|set| {
                let name = |field: &str| set[field].as_str().unwrap().to_string();
                (name("handle"), name("saved_as"))
            })
            .collect();
        names.push((
            opened["snapshot"].as_str().unwrap().to_string(),
            header["sets"][at]["producer"]["scope"]
                .as_str()
                .unwrap()
                .to_string(),
        ));
        for set in next["sets"].as_array().unwrap() {
            let handle = set["handle"].as_str().unwrap();
            let saved_as = &names.iter().find(|(known, _)| known == handle).unwrap().1;
            let before = header["sets"]
                .as_array()
                .unwrap()
                .iter()
                .find(|known| known["handle"] == json!(saved_as))
                .unwrap();
            assert_eq!(
                translated(&set["producer"], &names),
                before["producer"],
                "generation {generation}: {handle} names the sets it was made from by their \
                 place"
            );
            let mut named = Vec::new();
            set_handles(&set["producer"], &mut named);
            let inputs = set["inputs"].as_array().unwrap();
            for known in &named {
                assert!(
                    inputs.contains(&json!(known)) || *known == opened["snapshot"],
                    "generation {generation}: {handle} names {known}, which is no set it was \
                     made from in this session: {}",
                    set["producer"]
                );
            }
        }
        header = next;
        receipt = again["receipt"].clone();
    }
}

/// A receipt as the service wrote it before descriptions were renamed on reopen: a
/// final work set saved again after a reopen, its descriptions as the first server
/// stated them. It reopens as the same work set; a save of it says that its recipe
/// cannot be replayed and why, and a replay of that receipt is refused before any call.
#[test]
fn a_receipt_whose_descriptions_name_an_earlier_session_reopens_and_does_not_claim_to_replay() {
    let entries = auth_entries();
    let universe = oracle(&entries, ".log");
    let options = options(&universe);
    let first = Host::new(&entries, options.clone());
    let sets = reduce(&first);
    let f = allocate(&first, &sets.snapshot, &sets.d, &sets.c)["set"]
        .as_str()
        .unwrap()
        .to_string();
    let here = work_set(&first, &f);
    let saved = first.ok("triager_save", json!({"v": 1, "handle": f}));
    let session = second(&first, &options);
    let opened = session.ok("triager_open", json!({"v": 1, "receipt": saved["receipt"]}));
    let again = session.ok("triager_save", json!({"v": 1, "handle": opened["set"]}));
    // Every description as the receipt the session reopened states it.
    let stated = header_of(&first, &saved["receipt"]);
    let (mut parts, receipts) = parts_of(&first, &again["receipt"]);
    let mut header = parts.header();
    for (set, before) in header["sets"]
        .as_array_mut()
        .unwrap()
        .iter_mut()
        .zip(stated["sets"].as_array().unwrap())
    {
        set["producer"] = before["producer"].clone();
    }
    parts.set_header(&header);
    let old = parts.write(&receipts);

    let later = second(&first, &options);
    let reopened = later.ok("triager_open", json!({"v": 1, "receipt": old}));
    let f_later = reopened["set"].as_str().unwrap();
    let shown = work_set(&later, f_later);
    assert_eq!(shown["ids"], here["ids"]);
    assert_eq!(shown["allocations"], here["allocations"]);
    let resaved = later.ok("triager_save", json!({"v": 1, "handle": f_later}));
    assert_eq!(resaved["recipe"]["replayable"], false, "{resaved}");
    let reason = resaved["recipe"]["reason"].as_str().unwrap();
    assert!(
        reason.contains("names a set that is not one it was made from"),
        "{reason}"
    );
    let replay = second(&first, &options);
    let mut output = Vec::new();
    let refused = l2d_triager::mcp::run_recipe(
        &replay.service,
        resaved["receipt"].as_str().unwrap(),
        &mut output,
    )
    .expect_err("a recipe that is not replayable is refused");
    assert!(
        refused.to_string().contains("no replayable recipe"),
        "{refused}"
    );
    assert!(output.is_empty(), "no call of the recipe was made");
}
