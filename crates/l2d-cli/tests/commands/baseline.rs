//! Check fitting and scoring and the
//! corresponding refusal paths.

use super::*;

// --- l2d baseline fit / score --------------------------------------------------------------

#[test]
fn fitting_then_scoring_displays_ratios() {
    let project = Project::new("baseline");
    let fit = project.arg("fit.csv");
    let text = project.text(&[
        "baseline",
        "fit",
        "--input",
        &fit,
        "--group-column",
        "group",
        "--name",
        "base",
        "--buckets",
        "1024",
    ]);
    for expected in [
        "baseline scorer: base",
        "revision: ",
        "saved to: ",
        "fitted on: ",
        "good, ",
        "text hashes saved: ",
        "settings: 1024 buckets, n-grams up to 3 bytes, routing keep",
        "memory: free memory ",
        "fitting: the whole dataset at once (",
    ] {
        assert!(text.contains(expected), "`{expected}` missing in:\n{text}");
    }

    // The same fit again: the same model in the same place (requirement 2.4).
    let value = project.fit();
    assert_eq!(value["command"], "baseline fit");
    let scorer = &value["scorer"];
    assert_eq!(scorer["kind"], "baseline");
    assert_eq!(scorer["name"], "base");
    let revision = scorer["revision"].as_str().unwrap();
    assert_eq!(revision.len(), 40);
    assert!(text.contains(revision), "{text}");
    let directory = PathBuf::from(scorer["directory"].as_str().unwrap());
    assert_eq!(
        directory.file_name().unwrap().to_string_lossy(),
        format!("base-{}", &revision[..12])
    );
    assert_eq!(scorer["settings"]["buckets"], 1024);
    assert_eq!(scorer["settings"]["routing"], "keep");
    let fitted = &value["fit"];
    let labelled = count(&fitted["good"]) + count(&fitted["bad"]);
    assert_eq!(count(&fitted["rows"]), labelled);
    assert_eq!(scorer["fitted_text_hashes"], labelled);
    assert!(fitted["termination"].is_string());
    assert!(fitted["gradient_converged"].is_boolean());
    assert_eq!(value["input"]["records"], 67);
    let fitting = &value["memory"]["operations"][1];
    assert_eq!(fitting["operation"], "fit");
    assert_eq!(fitting["whole_dataset_bytes"], fitted["estimated_bytes"]);

    // Requirement 10.3: the model is written below the project's model directory only.
    assert_eq!(
        files_below(&project.project()),
        BTreeSet::from(
            ["baseline.json", "fitted-texts.bin", "weights.bin"]
                .map(|file| format!("models/baselines/base-{}/{file}", &revision[..12]))
        )
    );

    // Scoring: a ratio between 0 and 1 for every distinct text, in input order.
    let triage = project.arg("triage.csv");
    let args = [
        "baseline",
        "score",
        "--input",
        &triage,
        "--group-column",
        "group",
        "--baseline",
        "base",
    ];
    let value = project.json(&args);
    assert_eq!(value["command"], "baseline score");
    assert_eq!(value["scorer"]["revision"], revision);
    assert_eq!(value["scorer"]["name"], "base");
    let scores = rows(&value, "scores");
    assert_eq!(
        scores.len() as u64,
        count(&value["input"]["distinct_texts"])
    );
    assert_eq!(value["scored"], scores.len());
    let mut positions = Vec::new();
    for row in scores {
        let ratio = row["ratio"].as_f64().unwrap();
        assert!((0.0..=1.0).contains(&ratio), "{row}");
        assert_eq!(row["scorer"], "baseline");
        assert_eq!(row["abstained"], false);
        assert_eq!(row["no_features"], false);
        assert!(row["text"].is_string() && row["label"].is_string());
        positions.push(count(&row["first_position"]));
    }
    assert!(
        positions.windows(2).all(|pair| pair[0] < pair[1]),
        "input order"
    );
    // The scorer separates the labels it was fitted for: bad logs score higher on average.
    let mean = |label: &str| {
        let ratios: Vec<f64> = scores
            .iter()
            .filter(|row| row["label"] == label)
            .map(|row| row["ratio"].as_f64().unwrap())
            .collect();
        ratios.iter().sum::<f64>() / ratios.len() as f64
    };
    assert!(
        mean("bad") > mean("good") + 0.05,
        "{} {}",
        mean("bad"),
        mean("good")
    );
    let scoring = &value["memory"]["operations"][1];
    assert_eq!(scoring["operation"], "score");
    assert!(count(&scoring["batches"]["max_rows_used"]) >= scores.len() as u64);

    // The same ratios whatever the batch size (12.6), with the batches reported.
    let batched = project.json(&[
        "--batch-rows",
        "7",
        "baseline",
        "score",
        "--input",
        &triage,
        "--group-column",
        "group",
        "--baseline",
        "base",
    ]);
    assert_eq!(batched["scores"], value["scores"]);
    assert_eq!(
        batched["memory"]["operations"][1]["batches"]["max_rows_used"],
        7
    );

    // Text: one line per log with its ratio, at most `--limit` of them.
    let text = project.text(&args);
    assert!(text.contains("scorer: baseline base"), "{text}");
    assert!(text.contains(&revision[..12]), "{text}");
    let shown: Vec<&str> = text
        .lines()
        .filter(|line| line.trim_start().starts_with("0.") || line.trim_start().starts_with("1.0"))
        .collect();
    assert_eq!(shown.len(), 20, "the default limit:\n{text}");
    assert!(
        text.contains(&format!("{} more", scores.len() - 20)),
        "{text}"
    );
    let text = project.text(&[
        "baseline",
        "score",
        "--input",
        &triage,
        "--group-column",
        "group",
        "--baseline",
        "base",
        "--limit",
        "3",
    ]);
    assert!(
        text.contains(&format!("{} more", scores.len() - 3)),
        "{text}"
    );
    let first = format!("{:.4}", scores[0]["ratio"].as_f64().unwrap());
    assert!(text.contains(&first), "{first} missing in:\n{text}");
    let limited = project.json(&[
        "baseline",
        "score",
        "--input",
        &triage,
        "--group-column",
        "group",
        "--baseline",
        "base",
        "--limit",
        "3",
    ]);
    assert_eq!(rows(&limited, "scores").len(), 3);
    assert_eq!(limited["scored"], scores.len());
}

#[test]
fn fit_and_score_failures_state_what_failed() {
    let project = Project::new("baseline-failures");
    let fit = project.arg("fit.csv");
    // Requirement 2.3: too few labelled logs, with the counts found.
    let plain = project.write("plain.log", &["GET /a".to_string(), "GET /b".to_string()]);
    let line = project.fails(
        &[
            "baseline",
            "fit",
            "--input",
            &plain.to_string_lossy(),
            "--name",
            "x",
        ],
        4,
    );
    assert!(line.contains("0 good, 0 bad"), "{line}");
    // A name that could leave the model directory is an analyst error, found before
    // anything is read.
    for name in ["../x", "a/b", ".hidden", ""] {
        let line = project.fails(
            &[
                "baseline",
                "fit",
                "--input",
                "no-such-input.csv",
                "--name",
                name,
            ],
            2,
        );
        assert!(line.contains("name"), "{name}: {line}");
    }
    for (option, value) in [("--routing", "drop"), ("--buckets", "0"), ("--l2", "-1")] {
        let line = project.fails(
            &[
                "baseline", "fit", "--input", &fit, "--name", "x", option, value,
            ],
            2,
        );
        assert!(line.starts_with("error: invalid input: "), "{line}");
    }
    assert!(files_below(&project.project()).is_empty());

    // Requirement 10.5: a baseline that is not there, with its expected location.
    let line = project.fails(
        &["baseline", "score", "--input", &fit, "--baseline", "base"],
        3,
    );
    assert!(line.contains("baseline scorer 'base'"), "{line}");
    assert!(line.contains("baselines"), "{line}");
    assert!(line.contains("expected at"), "{line}");
    let line = project.fails(
        &[
            "baseline",
            "score",
            "--input",
            &fit,
            "--baseline",
            "../base",
        ],
        2,
    );
    assert!(line.contains("--baseline"), "{line}");

    // With `--json` the failure is one document on standard output.
    let output = project.run(&[
        "--json",
        "baseline",
        "score",
        "--input",
        &fit,
        "--baseline",
        "b",
    ]);
    assert_eq!(output.status.code(), Some(3));
    let value: Value = serde_json::from_str(&stdout(&output)).unwrap();
    assert_eq!(value["error"]["kind"], "missing");
    assert_eq!(value["error"]["exit_code"], 3);
    assert_eq!(stderr(&output).lines().count(), 1);

    // Two fits under one name: the name alone no longer says which.
    project.fit();
    let calibration = project.arg("calibration.csv");
    project.json(&[
        "baseline",
        "fit",
        "--input",
        &calibration,
        "--group-column",
        "group",
        "--name",
        "base",
        "--buckets",
        "1024",
    ]);
    let line = project.fails(
        &["baseline", "score", "--input", &fit, "--baseline", "base"],
        2,
    );
    assert!(line.contains("2 baseline scorers"), "{line}");
    assert_eq!(line.matches("base-").count(), 2, "{line}");
}
