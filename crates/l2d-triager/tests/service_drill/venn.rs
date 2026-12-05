//! Requirements 2.2, 2.3 and 3.2: C from a saved Venn policy keeps routes, reasons,
//! coverage and the scorer it depends on.

use super::*;

/// A saved policy report over the host's private archive as `l2d triage` writes one
/// whose exploration profile is incompatible: every decision is routed to review as
/// unsupported, and the budget allocates the first three by ID.
fn write_policy(host: &Host, opened: &Value, decided: &[&Orig], scorer_revision: &str) {
    let path = host.dir.path().join("private.zip");
    let path = path.to_string_lossy();
    let mut rows: Vec<(String, &Orig)> = decided
        .iter()
        .map(|original| (l2d_store::log_id(&path, &original.text), *original))
        .collect();
    rows.sort_by(|a, b| a.0.cmp(&b.0));
    let decisions: Vec<Value> = rows
        .iter()
        .enumerate()
        .map(|(index, (id, original))| {
            json!({
                "input": {"id": id, "text": original.text, "group": null},
                "score": {"kind": "mark-set", "revision": scorer_revision,
                          "comparison_class_assumed": true,
                          "diagnostic_ratio": 0.75, "actionable_ratio": null},
                "vector": null, "queue": "Review", "reason": "Unsupported",
                "explanation": "incompatible exploration profile; actionable ratio withheld",
                "allocation": match index { 0 => json!("UnknownConflict"),
                                            1 | 2 => json!("General"), _ => Value::Null },
            })
        })
        .collect();
    let interpretation = serde_json::to_value(l2d_core::marks::InputInterpretation::archive(
        &zip_settings(),
    ))
    .unwrap();
    let report = json!({
        "format": 1,
        "query_source": {
            "path": path,
            "content_sha256": opened["source"]["content_sha256"],
            "archive_entries": ["*.log"],
            "interpretation": interpretation,
        },
        "policy": {
            "version": "test-v1", "selection_provenance": "synthetic test", "low": 0.2, "high": 0.8,
            "corroboration": 1,
            "reach": {"radius": 0.2, "top_k": 2, "minimum_labelled_support": 1,
                      "expected_profile": "expected"},
            "require_calibration": false, "review_budget": 4, "unknown_slots": 1,
            "audit_slots": 1, "audit_seed": 5
        },
        "eligibility": l2d_decide::policy::ELIGIBILITY,
        "allocation_rule": l2d_decide::policy::ALLOCATION,
        "scorer_revision": scorer_revision, "evidence_revision": "history-v1",
        "actual_profile": "incompatible",
        "calibration": "Missing",
        "qualification": "Exploratory; qualification incomplete. Policy mechanics and local support do not establish deployment quality.",
        "decisions": decisions,
        "unknown": {"configured": 1, "selected": 1, "unused": 0},
        "general": {"configured": 2, "selected": 2, "unused": 0},
        "audit": {"configured": 1, "selected": 0, "unused": 1},
        "deferred": decided.len() - 3
    });
    std::fs::write(
        host.dir.path().join("policy-v1.json"),
        serde_json::to_vec(&report).unwrap(),
    )
    .unwrap();
}

/// Requirements 2.2, 2.3 and 3.2: C from the saved Venn policy keeps who recommended,
/// what was assessed, the predicate, the native route, reason and allocation, tells
/// an assessed negative from a record outside the report, and shows its dependence
/// on the scorer of A when both use that scorer.
#[test]
fn c_from_a_saved_venn_policy_keeps_routes_reasons_coverage_and_the_scorer_it_depends_on() {
    let entries = auth_entries();
    let universe = oracle(&entries, ".log");
    let options = HostOptions {
        policies: vec!["v1".into()],
        ..HostOptions::default()
    };
    let host = Host::new(&entries, options);
    let opened = host.open("private");
    let snapshot = opened["snapshot"].as_str().unwrap().to_string();
    let decided: Vec<&Orig> = universe.iter().step_by(7).collect();
    // The policy scored with the revision of the scorer `sum`.
    write_policy(&host, &opened, &decided, "rev-1");
    let a = host.select_top(&snapshot, 40);
    let b = host.select_filter(&snapshot, "glob", "*login*");
    let venn = |scope: &str, membership: &str| {
        host.ok(
            "triager_select",
            json!({"v": 1, "scope": scope, "producer": {
                "kind": "recommend", "method": "venn", "policy": "v1", "membership": membership}}),
        )
    };
    let before = host.activity(&snapshot);
    let c = venn(&snapshot, "investigate_or_review");
    let c_set = c["set"].as_str().unwrap();
    // Nothing of the source is read and nothing is scored or encoded for it.
    assert_eq!(
        host.activity(&snapshot)["archive_scans"],
        before["archive_scans"]
    );
    assert_eq!(
        host.activity(&snapshot)["rows_scored"],
        before["rows_scored"]
    );
    assert_eq!(c["cost"]["archive_scans"], 0);
    let mut decided_ids: Vec<String> = decided.iter().map(|original| original.id()).collect();
    decided_ids.sort();
    assert_eq!(record_ids(&host, c_set), decided_ids);
    assert_eq!(count(&c, "counts", "in"), decided.len() as u64);
    assert_eq!(count(&c, "counts", "out"), 0);
    assert_eq!(
        count(&c, "counts", "unknown"),
        (universe.len() - decided.len()) as u64
    );
    assert_eq!(
        c["coverage"]["reasons"][0]["reason"],
        "outside_producer_coverage"
    );
    assert_eq!(c["producer"]["method"], "venn");
    assert_eq!(c["producer"]["policy"], "v1");
    assert_eq!(c["producer"]["policy_version"], "test-v1");
    assert_eq!(c["producer"]["membership"], "investigate_or_review");
    assert_eq!(c["producer"]["calibration"]["state"], "missing");
    assert_eq!(c["producer"]["depends_on"][0]["revision"], "rev-1");
    assert_eq!(c["producer"]["depends_on"][1]["revision"], "history-v1");
    assert_eq!(c["policy"]["routes"]["review"], decided.len() as u64);
    assert_eq!(c["policy"]["reasons"]["unsupported"], decided.len() as u64);
    assert_eq!(c["policy"]["allocations"]["unknown_conflict"], 1);
    assert_eq!(c["policy"]["allocations"]["general"], 2);
    assert_eq!(
        c["policy"]["allocations"]["deferred"],
        decided.len() as u64 - 3
    );
    // The dependence on the scorer of A is stated where C is made and where A and C
    // are read together.
    let read = host.ok(
        "triager_inspect",
        json!({"v": 1, "handle": c_set, "view": "overview"}),
    );
    assert_eq!(read["dependencies"][0]["set"], a["set"]);
    assert_eq!(read["dependencies"][0]["model"], "sum");
    let regions = host.ok(
        "triager_inspect",
        json!({"v": 1, "handle": snapshot, "view": "regions",
               "sets": {"a": a["set"], "b": b["set"], "c": c_set}}),
    );
    assert_eq!(
        regions["dependencies"].as_array().unwrap().len(),
        1,
        "{regions}"
    );
    assert_eq!(regions["dependencies"][0]["set"], "c");
    assert_eq!(regions["dependencies"][0]["depends_on"], "a");
    assert_eq!(regions["regions"].as_array().unwrap().len(), 8);
    let in_c: u64 = regions["regions"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|region| region["membership"]["c"] == "in")
        .map(|region| region["distinct_originals"].as_u64().unwrap())
        .sum();
    assert_eq!(in_c, decided.len() as u64);
    assert_eq!(
        regions["unknown"]["distinct_originals"],
        (universe.len() - decided.len()) as u64
    );
    let apart = host.ok(
        "triager_inspect",
        json!({"v": 1, "handle": snapshot, "view": "regions", "sets": {"b": b["set"], "c": c_set}}),
    );
    assert_eq!(apart["dependencies"], json!([]));

    // Why a record is in C: the native route, reason and allocation, as a suggestion.
    let path = host.dir.path().join("private.zip");
    let mut by_native: Vec<(String, &Orig)> = decided
        .iter()
        .map(|original| {
            (
                l2d_store::log_id(&path.to_string_lossy(), &original.text),
                *original,
            )
        })
        .collect();
    by_native.sort_by(|a, b| a.0.cmp(&b.0));
    for (index, expected) in [(0, "unknown_conflict"), (1, "general"), (2, "general")] {
        let evidence = host.ok(
            "triager_inspect",
            json!({"v": 1, "handle": snapshot, "view": "evidence",
                   "record": by_native[index].1.id(), "sets": {"a": a["set"], "c": c_set}}),
        );
        let explained = &evidence["explanation"][1];
        assert_eq!(explained["state"], "in");
        assert_eq!(explained["venn"]["route"], "review");
        assert_eq!(explained["venn"]["reason"], "unsupported");
        assert_eq!(explained["venn"]["allocation"], expected);
        assert_eq!(explained["venn"]["actionable_ratio"], "withheld");
        assert_eq!(explained["venn"]["comparison_class"], "assumed");
        assert!(
            explained["venn"]["kind"]
                .as_str()
                .unwrap()
                .contains("not a reviewed outcome"),
            "{explained}"
        );
        assert_eq!(evidence["dependencies"][0]["depends_on"], "a");
        assert_eq!(evidence["record"]["native_id"], by_native[index].0.as_str());
    }
    let deferred = host.ok(
        "triager_inspect",
        json!({"v": 1, "handle": snapshot, "view": "evidence",
               "record": by_native[5].1.id(), "sets": {"c": c_set}}),
    );
    assert_eq!(
        deferred["explanation"][0]["venn"]["allocation"],
        Value::Null
    );
    assert_eq!(
        deferred["explanation"][0]["venn"]["deferred_by_policy"],
        true
    );
    let outside = universe
        .iter()
        .find(|original| !decided.contains(original))
        .unwrap();
    let unassessed = host.ok(
        "triager_inspect",
        json!({"v": 1, "handle": snapshot, "view": "evidence",
               "record": outside.id(), "sets": {"c": c_set}}),
    );
    assert_eq!(unassessed["explanation"][0]["state"], "not_evaluated");
    assert_eq!(
        unassessed["explanation"][0]["reason"],
        "outside_producer_coverage"
    );
    assert!(unassessed["explanation"][0].get("venn").is_none());

    // Another predicate is another set: review is an assessed negative of
    // `investigate`, told apart from a record the policy did not decide.
    let strict = venn(&snapshot, "investigate");
    assert_ne!(strict["set"], c["set"]);
    assert_eq!(count(&strict, "counts", "in"), 0);
    assert_eq!(count(&strict, "counts", "out"), decided.len() as u64);
    assert_eq!(
        count(&strict, "counts", "unknown"),
        (universe.len() - decided.len()) as u64
    );
    // `in - not_evaluated` stays unknown: A minus C keeps what C did not assess apart.
    let view = host.ok(
        "triager_compose",
        json!({"v": 1, "mode": "view", "snapshot": snapshot,
               "sets": {"a": a["set"], "c": strict["set"]}, "expr": {"difference": ["a", "c"]}}),
    );
    let a_ids: BTreeSet<String> = record_ids(&host, a["set"].as_str().unwrap())
        .into_iter()
        .collect();
    let assessed_in_a = decided_ids.iter().filter(|id| a_ids.contains(*id)).count() as u64;
    assert_eq!(count(&view, "counts", "in"), assessed_in_a);
    assert_eq!(count(&view, "counts", "unknown"), 40 - assessed_in_a);
    // Inside B the policy fills coverage only for members of B.
    let within = venn(b["set"].as_str().unwrap(), "investigate_or_review");
    let b_ids: BTreeSet<String> = record_ids(&host, b["set"].as_str().unwrap())
        .into_iter()
        .collect();
    let expected: Vec<String> = decided_ids
        .iter()
        .filter(|id| b_ids.contains(*id))
        .cloned()
        .collect();
    assert_eq!(record_ids(&host, within["set"].as_str().unwrap()), expected);
    assert_eq!(count(&within, "counts", "parent"), b_ids.len() as u64);

    // A report that does not validate, a report of another source and an unknown
    // name are refused; the path of the host's file is never shown.
    let (code, _) = host.err(
        "triager_select",
        json!({"v": 1, "scope": snapshot, "producer": {
            "kind": "recommend", "method": "venn", "policy": "v9",
            "membership": "investigate"}}),
    );
    assert_eq!(code, "unknown_policy");
    let report = host.dir.path().join("policy-v1.json");
    let saved = std::fs::read_to_string(&report).unwrap();
    std::fs::write(&report, saved.replace("\"deferred\":", "\"deferred\":1")).unwrap();
    let (code, message) = host.err(
        "triager_select",
        json!({"v": 1, "scope": snapshot, "producer": {
            "kind": "recommend", "method": "venn", "policy": "v1",
            "membership": "investigate_or_review"}}),
    );
    assert_eq!(code, "refused", "{message}");
    assert!(message.contains("validation"), "{message}");
    assert!(!message.contains("policy-v1.json"), "{message}");
    let other = host.ok(
        "triager_open",
        json!({"v": 1, "source": {"ref": "private"}}),
    );
    std::fs::write(&report, &saved).unwrap();
    let (code, message) = host.err(
        "triager_select",
        json!({"v": 1, "scope": other["snapshot"], "producer": {
            "kind": "recommend", "method": "venn", "policy": "v1",
            "membership": "investigate_or_review"}}),
    );
    assert_eq!(code, "refused", "{message}");
    assert!(message.contains("entry patterns"), "{message}");
    // The committed C still reads as it was made.
    assert_eq!(record_ids(&host, c_set), decided_ids);
}
