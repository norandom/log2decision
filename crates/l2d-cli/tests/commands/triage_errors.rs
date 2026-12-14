//! Check triage option errors and empty inputs from the
//! triage section, whose banner is in triage.rs.

use super::*;

#[test]
fn triage_refusals_and_option_errors() {
    let project = Project::new("triage-failures");
    project.fit();
    project.calibrate();
    let triage = project.arg("triage.csv");
    let with = |more: &[&str]| {
        let mut args = vec!["triage", "--input", &triage, "--baseline", "base"];
        args.extend_from_slice(more);
        args.into_iter().map(str::to_string).collect::<Vec<_>>()
    };
    let fails = |args: Vec<String>, code: i32| {
        let args: Vec<&str> = args.iter().map(String::as_str).collect();
        project.fails(&args, code)
    };

    let line = fails(with(&["--error-rate", "0.1"]), 2);
    assert!(
        line.contains("--error-rate") && line.contains("--calibration"),
        "{line}"
    );
    let line = fails(with(&["--calibration", "cal", "--error-rate", "2"]), 2);
    assert!(line.contains("error rate"), "{line}");
    let line = fails(with(&["--budget", "many"]), 2);
    assert!(line.contains("--budget"), "{line}");
    let line = fails(with(&["--primary", "linear"]), 2);
    assert!(line.contains("--primary"), "{line}");

    // Requirement 11.5: an error rate the calibration logs do not support.
    let line = fails(with(&["--calibration", "cal", "--error-rate", "0.001"]), 4);
    assert!(line.contains("too few"), "{line}");
    assert!(line.contains("support error rates from"), "{line}");

    // Requirement 10.5.
    let line = fails(with(&["--calibration", "absent"]), 3);
    assert!(line.contains("calibration 'absent'"), "{line}");
    assert!(
        line.contains("calibrations") && line.contains("expected at"),
        "{line}"
    );
    let line = project.fails(&["triage", "--input", &triage, "--baseline", "absent"], 3);
    assert!(line.contains("baseline scorer 'absent'"), "{line}");
    let line = project.fails(
        &["triage", "--input", "absent.csv", "--baseline", "base"],
        3,
    );
    assert!(line.contains("absent.csv"), "{line}");

    // What needs an encoder is refused with the reason, not mistaken for a typing error.
    let line = project.fails(&["triage", "--store", "s", "--baseline", "base"], 4);
    assert!(
        line.contains("--store") && line.contains("encoder"),
        "{line}"
    );
    let line = fails(with(&["--primary", "neighbour"]), 4);
    assert!(
        line.contains("neighbour") && line.contains("encoder"),
        "{line}"
    );
    let line = project.fails(&["triage", "--input", &triage], 2);
    assert!(line.contains("--baseline"), "{line}");

    // A calibration made for another scorer is refused (a second fit under another name).
    let calibration = project.arg("calibration.csv");
    project.json(&[
        "baseline",
        "fit",
        "--input",
        &calibration,
        "--group-column",
        "group",
        "--name",
        "other",
        "--buckets",
        "1024",
    ]);
    let line = project.fails(
        &[
            "triage",
            "--input",
            &triage,
            "--baseline",
            "other",
            "--calibration",
            "cal",
        ],
        4,
    );
    assert!(
        line.contains("not for the baseline scorer of revision"),
        "{line}"
    );

    // A memory limit that does not leave what triage holds: refused with the figures.
    // 5,000 logs take more than the 6 MiB that 38 MiB leave beside the tool itself.
    let many: Vec<String> = (0..5_000)
        .map(|index| format!("GET /tienda1/publico/pagina.jsp?id={index:06}"))
        .collect();
    let many = project.write("many.log", &many);
    let many = many.to_string_lossy().into_owned();
    let line = project.fails(
        &[
            "triage",
            "--input",
            &many,
            "--baseline",
            "base",
            "--memory-limit",
            "38MB",
        ],
        4,
    );
    assert!(line.contains("memory limit"), "{line}");
    assert!(line.contains("bytes"), "{line}");
    // With room the same logs are triaged; `--limit` bounds the rows printed.
    let value = project.json(&[
        "triage",
        "--input",
        &many,
        "--baseline",
        "base",
        "--memory-limit",
        "64MB",
        "--limit",
        "2",
    ]);
    assert_eq!(value["counts"]["review"], 5_000);
    assert_eq!(rows(&value, "review").len(), 2);
    assert_eq!(value["rows_omitted"]["review"], 4_998);
}

#[test]
fn triage_of_an_empty_input_has_the_same_shape_and_logs_without_features_are_marked() {
    let project = Project::new("triage-edges");
    let fit = project.arg("fit.csv");
    // Strip mode: a text without payload has no features and gets the constant ratio.
    project.json(&[
        "baseline",
        "fit",
        "--input",
        &fit,
        "--group-column",
        "group",
        "--name",
        "strip",
        "--routing",
        "strip",
        "--buckets",
        "1024",
    ]);

    let empty = project.write("empty.csv", &["text,label,group".to_string()]);
    let empty = empty.to_string_lossy().into_owned();
    let value = project.json(&["triage", "--input", &empty, "--baseline", "strip"]);
    assert_eq!(value["counts"]["logs"], 0);
    for list in ["review", "scored_down", "abstained"] {
        assert!(rows(&value, list).is_empty());
    }
    // The documented shape for no logs: the lists are empty and no evidence column is
    // named, because the scorer was not asked for any.
    assert_eq!(value["evidence_columns"], serde_json::json!([]));
    assert_eq!(value["scorers"][0]["name"], "strip");
    let text = project.text(&["triage", "--input", &empty, "--baseline", "strip"]);
    assert!(text.contains("triage of 0 logs"), "{text}");
    assert!(text.contains("review (0 logs"), "{text}");

    let plain = project.write(
        "plain.log",
        &[
            "GET http://localhost:8080/tienda1/index.jsp".to_string(),
            "GET http://localhost:8080/tienda1/publico/buscar.jsp?q=%27+OR+1%3D1".to_string(),
            "no payload at all".to_string(),
            "esc \u{1b}[31m red".to_string(),
        ],
    );
    let plain = plain.to_string_lossy().into_owned();
    let value = project.json(&["triage", "--input", &plain, "--baseline", "strip"]);
    let review = rows(&value, "review");
    assert_eq!(review.len(), 4);
    let flagged: Vec<&str> = review
        .iter()
        .filter(|row| row["evidence"]["no_features"] == true)
        .map(|row| row["text"].as_str().unwrap())
        .collect();
    assert_eq!(flagged.len(), 3, "{flagged:?}");
    assert_eq!(value["counts"]["no_features"], 3);
    let text = project.text(&["triage", "--input", &plain, "--baseline", "strip"]);
    assert_eq!(
        text.matches("no features").count(),
        3 + 1,
        "three rows and the count:\n{text}"
    );
    // Log text is data: a control character is shown escaped, never sent to the terminal.
    assert!(!text.contains('\u{1b}'), "{text:?}");
    assert!(text.contains("\\u{1b}[31m"), "{text}");
}
