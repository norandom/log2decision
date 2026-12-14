//! Check review-bound history, archive rechecks
//! and the named mark lifecycle.

use super::*;

#[test]
fn remediation_history_interpretation_is_bound_to_the_review() {
    let s = Scratch::new("interpretation");
    let path = s.0.join("columns.csv");
    fs::write(&path,"text,other,label,endpoint,alias\nhit one,changed one,bad,h1,x1\nhit one,changed two,bad,h1,x2\nsafe,changed three,good,h2,x3\n").unwrap();
    s.json(&[
        "mark",
        "--input",
        path.to_str().unwrap(),
        "--group-column",
        "endpoint",
        "--phrase",
        "hit",
        "--name",
        "review",
    ]);
    let group = [
        "group",
        "--mark-set",
        "review",
        "--method",
        "character-trigram",
        "--radius",
        "1",
    ];
    let valid = s.json(&[&group[..], &["--history-group-column", "endpoint"]].concat());
    assert_eq!(valid["groups"][0]["occurrences"], 2);
    for options in [
        vec![
            "--history-text-column",
            "other",
            "--history-group-column",
            "endpoint",
        ],
        vec!["--history-group-column", "alias"],
    ] {
        assert_eq!(
            s.run(&[&group[..], &options].concat()).status.code(),
            Some(4)
        );
    }
    let redaction = s.run(&[
        "redact",
        "--mark-set",
        "review",
        "--history-text-column",
        "other",
    ]);
    assert_eq!(redaction.status.code(), Some(4));
    let marks = s.0.join("project/marks/review.json");
    let mut legacy: Value = serde_json::from_slice(&fs::read(&marks).unwrap()).unwrap();
    legacy["source"]
        .as_object_mut()
        .unwrap()
        .remove("interpretation");
    fs::write(&marks, serde_json::to_vec(&legacy).unwrap()).unwrap();
    let refused = s.run(&[&group[..], &["--history-group-column", "endpoint"]].concat());
    assert_eq!(refused.status.code(), Some(4));
    assert!(String::from_utf8_lossy(&refused.stderr).contains("mark"));
}

#[test]
fn remediation_archive_rechecks_the_record_length_used_for_review() {
    let s = Scratch::new("archive-interpretation");
    let zip = s.zip();
    s.json(&[
        "mark",
        "--input",
        &zip,
        "--phrase",
        "hit",
        "--name",
        "review",
        "--max-record-bytes",
        "20",
    ]);
    let group = [
        "group",
        "--mark-set",
        "review",
        "--method",
        "character-trigram",
        "--radius",
        "1",
    ];
    let v = s.json(&[&group[..], &["--history-max-record-bytes", "20"]].concat());
    assert_eq!(v["selected"], 3);
    assert_eq!(
        s.run(&[&group[..], &["--history-max-record-bytes", "7"]].concat())
            .status
            .code(),
        Some(4)
    );
}

#[test]
fn remediation_store_group_warning_and_named_mark_lifecycle() {
    use l2d_core::{EncoderIdentity, Label, LogRecord, LogsFrame};
    use l2d_store::{LogFlags, Store, VectorOrigin, rows_frame};
    let s = Scratch::new("stored-group-warning");
    let endpoints: Vec<String> = (0..30)
        .map(|i| {
            use sha2::{Digest, Sha256};
            format!("{:x}", Sha256::digest(format!("endpoint-{i}")))[..10].to_owned()
        })
        .collect();
    let mut records = Vec::new();
    for endpoint in &endpoints {
        for i in 0..18 {
            records.push(LogRecord {
                text: format!("GET /{endpoint}/message?id={i}"),
                group: Some(endpoint.clone()),
                label: Label::Unknown,
                first_position: records.len() as u64 + 1,
                occurrences: 1,
            });
        }
    }
    let mut budget = MemoryBudget::observe(&MemorySettings::default()).unwrap();
    let identity = EncoderIdentity {
        name: "fixture".into(),
        revision: "a".repeat(64),
        dimension: 2,
    };
    let origin = VectorOrigin::without_release(&identity);
    let mut store = Store::create(&ProjectPaths::new(s.0.join("project")), "logs", origin).unwrap();
    let logs = LogsFrame::from_records(&records).unwrap();
    let rows = rows_frame(
        &logs,
        "fixture",
        &vec![1.; records.len() * 2],
        2,
        &vec![LogFlags::default(); records.len()],
    )
    .unwrap();
    store.add_with(&rows, origin, &mut budget).unwrap();
    drop(store);
    let pattern = endpoints[..15].join("|");
    let mark = [
        "mark", "--store", "logs", "--regex", &pattern, "--name", "review",
    ];
    let matches = s.json(&mark);
    let fit = s.json(&[
        "score",
        "fit",
        "--mark-set",
        "review",
        "--name",
        "score",
        "--margin",
        "0",
    ]);
    let report = &fit["held_out_report"];
    assert!(report["difference"].as_f64().unwrap() > 0.);
    assert!(
        report["warning"]
            .as_str()
            .unwrap()
            .contains(report["group_key"].as_str().unwrap()),
        "{report}"
    );
    let id = matches["matches"][0]["id"].as_str().unwrap();
    s.json(&[
        "group",
        "--mark-set",
        "review",
        "--method",
        "character-trigram",
        "--radius",
        "1",
        "--deselect-id",
        id,
    ]);
    let path = s.0.join("project/marks/review.json");
    let saved = fs::read(&path).unwrap();
    let _ = s.run(&mark);
    assert_eq!(saved, fs::read(path).unwrap());
}

#[test]
fn remediation_repeating_input_marks_preserves_confirmed_rules() {
    let s = Scratch::new("repeat-marks");
    let zip = s.zip();
    let file = s.0.join("lines.log");
    fs::write(&file, "hit one\nhit two\n").unwrap();
    for (name, input) in [("file", file.to_str().unwrap()), ("archive", &zip)] {
        let mark = ["mark", "--input", input, "--phrase", "hit", "--name", name];
        s.json(&mark);
        s.json(&mark);
        let rules = s.0.join("rules.json");
        fs::write(
            &rules,
            r#"[{"kind":"literal","fragment":"hit","placeholder":""}]"#,
        )
        .unwrap();
        s.json(&[
            "redact",
            "--mark-set",
            name,
            "--rules",
            rules.to_str().unwrap(),
        ]);
        let p = s.0.join(format!("project/marks/{name}.json"));
        let saved = fs::read(&p).unwrap();
        let _ = s.run(&mark);
        assert_eq!(saved, fs::read(p).unwrap());
    }
}
