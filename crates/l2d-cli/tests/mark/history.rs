//! Check saved archive marks and replay
//! of the analyst workflow.

use super::*;

#[test]
fn saved_archive_marks_feed_redaction_and_fitting() {
    use l2d_baseline::{
        BaselineSettings,
        markscore::{MarkFitSettings, fit_from_marks},
        redact::{RedactionInput, RedactionSettings, propose_redactions},
    };
    let s = Scratch::new("archive-consumers");
    let path = s.0.join("fit.zip");
    let mut zip = zip::ZipWriter::new(fs::File::create(&path).unwrap());
    zip.start_file("host.log", zip::write::SimpleFileOptions::default())
        .unwrap();
    for i in 0..20 {
        writeln!(
            zip,
            "host common {} record {i}",
            if i < 10 { "attack" } else { "normal" }
        )
        .unwrap();
    }
    zip.finish().unwrap();
    s.json(&[
        "mark",
        "--input",
        path.to_str().unwrap(),
        "--phrase",
        "attack",
        "--name",
        "attacks",
    ]);
    let mut budget = MemoryBudget::observe(&MemorySettings::default()).unwrap();
    let set = MarkSet::load(&ProjectPaths::new(s.0.join("project")), "attacks", &budget).unwrap();
    let settings = l2d_core::ZipInputSettings::default();
    let input = || RedactionInput::Archive {
        path: &path,
        settings: &settings,
    };
    let proposals =
        propose_redactions(&set, input(), &RedactionSettings::default(), &mut budget).unwrap();
    assert_eq!(proposals.marked_logs, 10);
    let fit = fit_from_marks(
        &set,
        None,
        input(),
        &MarkFitSettings {
            baseline: BaselineSettings {
                buckets: 1024,
                ..Default::default()
            },
            ..Default::default()
        },
        &mut budget,
    )
    .unwrap();
    assert_eq!(fit.counts.marked, 10);
}

#[test]
fn analyst_workflow_pins_rules_score_history_and_replays_policy() {
    let s = Scratch::new("analyst-policy");
    let input = s.0.join("training.txt");
    let text = (0..12)
        .flat_map(|i| {
            [
                format!("host alarm denied {i}"),
                format!("host request accepted {i}"),
            ]
        })
        .collect::<Vec<_>>()
        .join("\n");
    fs::write(&input, &text).unwrap();
    let input = input.to_str().unwrap();
    for (phrase, label) in [("denied", "bad"), ("accepted", "good")] {
        let v = s.json(&[
            "mark", "--input", input, "--phrase", phrase, "--label", label, "--name", label,
        ]);
        assert_eq!(v["count"], 12);
    }
    let group = s.json(&[
        "group",
        "--mark-set",
        "bad",
        "--method",
        "character-trigram",
        "--radius",
        "1",
        "--deselect-position",
        "1",
    ]);
    assert_eq!(group["selected"], 11);
    assert!(group["groups"][0]["boundary"]["text"].is_string());
    let human = s.run(&[
        "group",
        "--mark-set",
        "bad",
        "--method",
        "character-trigram",
        "--radius",
        "1",
    ]);
    assert!(human.status.success());
    assert!(
        String::from_utf8(human.stdout)
            .unwrap()
            .contains("representative")
    );
    let proposal = s.json(&["redact", "--mark-set", "bad", "--counter-slots", "256"]);
    assert!(
        proposal["proposals"]
            .as_array()
            .unwrap()
            .iter()
            .any(|p| p["fragment"] == "host")
    );
    assert!(proposal["confirmed_rules"].as_array().unwrap().is_empty());
    let rules = s.0.join("rules.json");
    fs::write(
        &rules,
        r#"[{"kind":"literal","fragment":"host","placeholder":""}]"#,
    )
    .unwrap();
    let redacted = s.json(&[
        "redact",
        "--mark-set",
        "bad",
        "--rules",
        rules.to_str().unwrap(),
        "--counter-slots",
        "256",
    ]);
    let bundle = s.0.join("evidence");
    let fit = s.json(&[
        "score",
        "fit",
        "--mark-set",
        "bad",
        "--other-mark-set",
        "good",
        "--name",
        "fixture",
        "--out",
        bundle.to_str().unwrap(),
    ]);
    assert_eq!(redacted["rules_sha256"], fit["rules_sha256"]);
    assert_eq!(fit["counts"]["deselected"], 1);
    assert_eq!(fit["scorer"]["kind"], "mark-set");
    let stored: Value =
        serde_json::from_slice(&fs::read(bundle.join("score-redaction.json")).unwrap()).unwrap();
    assert_eq!(stored["scorer"], fit["scorer"]);
    let queries = s.0.join("queries.txt");
    fs::write(
        &queries,
        "host alarm denied 1\ncompletely novel\nhost request accepted 1\n",
    )
    .unwrap();
    let q = queries.to_str().unwrap();
    let common = [
        "triage",
        "--input",
        q,
        "--baseline",
        "fixture",
        "--mark-set",
        "bad",
        "--method",
        "character-trigram",
    ];
    let close = s.json(
        &[
            &common[..],
            &["--radius", "0", "--top-k", "3", "--min-support", "1"],
        ]
        .concat(),
    );
    assert_eq!(close["decisions"][1]["evidence"]["close_enough"], false);
    assert!(close["decisions"][1]["evidence"]["ratio"].is_null());
    assert!(close["decisions"][0]["evidence"]["ratio"].is_number());
    let policy = s.0.join("policy.json");
    fs::write(&policy,serde_json::to_vec(&serde_json::json!({"version":"test-1","selection_provenance":"synthetic fixture","low":0.45,"high":0.55,
        "corroboration":1,"reach":{"radius":0.0,"top_k":3,"minimum_labelled_support":1,"expected_profile":close["decisions"][0]["evidence"]["profile"]},
        "require_calibration":false,"review_budget":2,"unknown_slots":1,"audit_slots":1,"audit_seed":5})).unwrap()).unwrap();
    let saved = s.0.join("report.json");
    let config = ["--policy", policy.to_str().unwrap()];
    let first = s.json(&[&common[..], &config, &["--out", saved.to_str().unwrap()]].concat());
    let policy = &first["policy_report"];
    assert_eq!(policy["decisions"].as_array().unwrap().len(), 3);
    assert_eq!(policy["unknown"]["configured"], 1);
    assert_eq!(policy["audit"]["configured"], 1);
    let unsupported = policy["decisions"]
        .as_array()
        .unwrap()
        .iter()
        .find(|r| r["input"]["text"] == "completely novel")
        .unwrap();
    assert!(unsupported["score"]["actionable_ratio"].is_null());
    assert_eq!(unsupported["queue"], "Review");
    let open = ["tui", "--report", saved.to_str().unwrap()];
    let imported = s.json(&open);
    assert_eq!(imported["counts"]["originals"], 3);
    assert_eq!(imported["counts"]["occurrences"], Value::Null);
    assert_eq!(imported["regions"]["unknown"]["originals"], 3);
    let digest = l2d_core::input::content_sha256(&fs::read(&saved).unwrap());
    assert_eq!(imported["source_revision"], digest);
    let decisions = policy["decisions"].as_array().unwrap();
    let expected_in = decisions
        .iter()
        .filter(|r| matches!(r["queue"].as_str(), Some("Investigate" | "Review")))
        .count();
    let routed = s.json(&[&open[..], &["--policy-recommendations"]].concat());
    assert_eq!(routed["regions"]["recommended"]["originals"], expected_in);
    assert_eq!(routed["regions"]["pass"]["originals"], 3 - expected_in);
    assert_eq!(routed["regions"]["unknown"]["originals"], 0);
    let projected_ids: std::collections::BTreeSet<_> = routed["preview"]
        .as_array()
        .unwrap()
        .iter()
        .map(|r| r["id"].as_str().unwrap())
        .collect();
    assert_eq!(
        projected_ids,
        decisions
            .iter()
            .map(|r| r["input"]["id"].as_str().unwrap())
            .collect()
    );
    let replay = s.json(&[&common[..], &config, &["--replay", saved.to_str().unwrap()]].concat());
    assert_eq!(replay["replay_verified"], true);
    assert_eq!(policy["query_source"]["path"], q);
    // Task 2.23: a stated unsupported capacity selects the second allocation rule.
    let separate_policy = s.0.join("policy-separate.json");
    fs::write(&separate_policy,serde_json::to_vec(&serde_json::json!({"version":"test-2","selection_provenance":"synthetic fixture","low":0.45,"high":0.55,
        "corroboration":1,"reach":{"radius":0.0,"top_k":3,"minimum_labelled_support":1,"expected_profile":close["decisions"][0]["evidence"]["profile"]},
        "require_calibration":false,"review_budget":3,"unknown_slots":1,"unsupported_slots":1,"audit_slots":1,"audit_seed":5})).unwrap()).unwrap();
    let separate_saved = s.0.join("report-separate.json");
    let separate_config = ["--policy", separate_policy.to_str().unwrap()];
    let separate = s.json(
        &[
            &common[..],
            &separate_config,
            &["--out", separate_saved.to_str().unwrap()],
        ]
        .concat(),
    );
    let separate_report = &separate["policy_report"];
    assert_eq!(
        separate_report["allocation_rule"],
        "reserved-unsupported-and-conflict-no-reassignment-general-priority-fnv1a-audit-v2"
    );
    assert_eq!(separate_report["unsupported"]["configured"], 1);
    assert_eq!(separate_report["unsupported"]["selected"], 1);
    let novel = separate_report["decisions"]
        .as_array()
        .unwrap()
        .iter()
        .find(|r| r["input"]["text"] == "completely novel")
        .unwrap();
    assert_eq!(novel["allocation"], "Unsupported");
    assert!(policy.get("unsupported").is_none());
    let separate_open = ["tui", "--report", separate_saved.to_str().unwrap()];
    assert_eq!(s.json(&separate_open)["counts"]["originals"], 3);
    let separate_replay = s.json(
        &[
            &common[..],
            &separate_config,
            &["--replay", separate_saved.to_str().unwrap()],
        ]
        .concat(),
    );
    assert_eq!(separate_replay["replay_verified"], true);
    // A report allocated under the shared rule does not replay under this policy.
    let other_rule = s.run(
        &[
            &common[..],
            &separate_config,
            &["--replay", saved.to_str().unwrap()],
        ]
        .concat(),
    );
    assert_ne!(other_rule.status.code(), Some(0));
    // Same originals and decisions, different query snapshot.
    let qtext = fs::read_to_string(q).unwrap();
    fs::write(q, format!("{qtext}\n")).unwrap();
    let mismatch = s.run(&[&common[..], &config, &["--replay", saved.to_str().unwrap()]].concat());
    assert_eq!(mismatch.status.code(), Some(4));
    // Opening retained evidence remains possible after the live source changes.
    assert_eq!(s.json(&open)["source_revision"], digest);
    fs::write(q, qtext).unwrap();
    fs::write(input, format!("{text}\nnew source row")).unwrap();
    let stale = s.run(&[&common[..], &config].concat());
    assert_eq!(stale.status.code(), Some(4));
}

#[test]
fn grouped_archive_history_uses_only_marked_entries_and_real_host() {
    let s = Scratch::new("analyst-archive");
    let zip = s.zip();
    let marks = s.json(&[
        "mark", "--input", &zip, "--entry", "a.log", "--phrase", "hit", "--name", "selected",
    ]);
    assert_eq!(marks["count"], 1);
    let groups = s.json(&[
        "group",
        "--mark-set",
        "selected",
        "--method",
        "character-trigram",
        "--radius",
        "1",
    ]);
    assert_eq!(groups["groups"][0]["size"], 1);
    assert_eq!(groups["groups"][0]["occurrences"], 2);
    assert_eq!(groups["source"]["archive_entries"][0], "a.log");
    let remove = [
        "group",
        "--mark-set",
        "selected",
        "--method",
        "character-trigram",
        "--radius",
        "1",
        "--deselect-group",
        "0",
        "--expect-grouping",
    ];
    let bad = s.run(&[&remove[..], &["stale"]].concat());
    assert_eq!(bad.status.code(), Some(4));
    let changed = s.json(
        &[
            &remove[..],
            &[groups["grouping_revision"].as_str().unwrap()],
        ]
        .concat(),
    );
    assert_eq!(changed["selected"], 0);
}
