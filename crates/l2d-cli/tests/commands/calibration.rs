//! Check calibration with held-out logs and
//! refusal of overlapping inputs.

use super::*;

// --- l2d calibrate -------------------------------------------------------------------------

/// The texts of a part and their labels, as `l2d baseline score` lists them.
fn texts_of(project: &Project, part: &str) -> Vec<(String, String)> {
    let path = project.arg(part);
    let value = project.json(&["baseline", "score", "--input", &path, "--baseline", "base"]);
    rows(&value, "scores")
        .iter()
        .map(|row| {
            (
                row["text"].as_str().unwrap().to_string(),
                row["label"].as_str().unwrap().to_string(),
            )
        })
        .collect()
}

#[test]
fn calibrating_on_a_held_out_part_of_the_fixture_succeeds() {
    let project = Project::new("calibrate");
    let fitted = project.fit();
    let revision = fitted["scorer"]["revision"].as_str().unwrap();

    // What the check per log must find: texts of the calibration part that are also
    // labelled texts of the fit part (the fixture repeats 27 texts).
    let fit_texts: BTreeSet<String> = texts_of(&project, "fit.csv")
        .into_iter()
        .filter(|(_, label)| label != "unknown")
        .map(|(text, _)| text)
        .collect();
    let calibration_texts = texts_of(&project, "calibration.csv");
    let shared = calibration_texts
        .iter()
        .filter(|(text, _)| fit_texts.contains(text))
        .count();
    assert!(shared > 0, "the parts share repeated texts");
    let kept_labelled = calibration_texts
        .iter()
        .filter(|(text, label)| !fit_texts.contains(text) && label != "unknown")
        .count();

    let value = project.calibrate();
    assert_eq!(value["command"], "calibrate");
    let held_out = &value["held_out"];
    assert_eq!(held_out["check"], "per_log");
    assert_eq!(held_out["logs"], calibration_texts.len());
    assert_eq!(held_out["dropped"], shared);
    assert_eq!(held_out["kept"], calibration_texts.len() - shared);
    assert!(held_out["note"].is_null());

    let calibration = &value["calibration"];
    assert_eq!(calibration["name"], "cal");
    let calibration_revision = calibration["revision"].as_str().unwrap();
    assert_eq!(calibration["scorer"]["kind"], "baseline");
    assert_eq!(calibration["scorer"]["revision"], revision);
    assert_eq!(calibration["min_per_group"], 10);
    assert_eq!(
        count(&calibration["good"]) + count(&calibration["bad"]),
        kept_labelled as u64
    );
    let strata = rows(calibration, "strata");
    assert_eq!(strata[0]["stratum"], "pooled");
    assert_eq!(strata[0]["logs"], calibration["good"]);
    assert!(
        strata.iter().any(|stratum| stratum["stratum"] == "group"
            && stratum["group"].is_string()
            && count(&stratum["logs"]) >= 10),
        "{strata:?}"
    );
    assert_eq!(value["error_rate"], 0.1);
    assert!(
        calibration["smallest_supported_error_rate"]
            .as_f64()
            .unwrap()
            <= 0.1
    );
    assert!(value["note"].as_str().unwrap().starts_with(NOTE));

    // Requirement 10.3: written below the model directory, beside the scorer.
    let files = files_below(&project.project());
    for file in ["calibration.json", "scores.bin"] {
        let path = format!(
            "models/calibrations/cal-{}/{file}",
            &calibration_revision[..12]
        );
        assert!(files.contains(&path), "{path} missing in {files:?}");
    }
    assert_eq!(files.len(), 5);

    // The same calibration on repeat (requirement 11.10), and the text form.
    let calibration_path = project.arg("calibration.csv");
    let text = project.text(&[
        "calibrate",
        "--input",
        &calibration_path,
        "--group-column",
        "group",
        "--baseline",
        "base",
        "--name",
        "cal",
        "--min-per-group",
        "10",
        "--error-rate",
        "0.1",
    ]);
    for expected in [
        format!("calibration: cal\n  revision: {calibration_revision}"),
        format!("for the baseline scorer base, revision {revision}"),
        format!(
            "held-out check per log: {shared} of {} calibration logs left out",
            calibration_texts.len()
        ),
        "smallest error rate supported: ".to_string(),
        "error rate 0.1: supported".to_string(),
        "pooled".to_string(),
        NOTE.to_string(),
        "calibrating: the whole dataset at once".to_string(),
    ] {
        assert!(text.contains(&expected), "`{expected}` missing in:\n{text}");
    }
}

#[test]
fn calibration_refuses_logs_the_scorer_was_fitted_on() {
    let project = Project::new("calibrate-refusals");
    project.fit();
    let fit = project.arg("fit.csv");
    let calibrate = |input: &str, more: &[&str]| {
        let mut args = vec![
            "calibrate",
            "--input",
            input,
            "--group-column",
            "group",
            "--baseline",
            "base",
            "--name",
            "cal",
        ];
        args.extend_from_slice(more);
        args.into_iter().map(str::to_string).collect::<Vec<_>>()
    };
    let fails = |args: Vec<String>, code: i32| {
        let args: Vec<&str> = args.iter().map(String::as_str).collect();
        project.fails(&args, code)
    };

    // The fitting file itself: the whole-file check.
    let line = fails(calibrate(&fit, &[]), 4);
    assert!(line.contains("an input the scorer was fitted on"), "{line}");

    // The same logs in another order: other bytes, so only the check per log finds them.
    let text = std::fs::read_to_string(project.input("fit.csv")).unwrap();
    let mut lines: Vec<String> = text.lines().map(str::to_string).collect();
    lines[1..].reverse();
    let reordered = project.write("reordered.csv", &lines);
    let line = fails(calibrate(&reordered.to_string_lossy(), &[]), 4);
    assert!(line.contains("left out"), "{line}");
    assert!(line.contains("the scorer was fitted on"), "{line}");
    assert!(line.contains("too few"), "{line}");

    // Too few left for the error rate: the counts and the smallest supported rate.
    let calibration = project.arg("calibration.csv");
    let line = fails(calibrate(&calibration, &["--error-rate", "0.001"]), 4);
    assert!(line.contains("too few"), "{line}");
    assert!(line.contains("good") && line.contains("bad"), "{line}");
    assert!(line.contains("support error rates from"), "{line}");
    assert!(line.contains("left out"), "{line}");

    // Analyst errors.
    for (more, named) in [
        (&["--error-rate", "0"][..], "error rate"),
        (&["--error-rate", "1.5"][..], "error rate"),
        (&["--min-per-group", "0"][..], "--min-per-group"),
    ] {
        let line = fails(calibrate(&calibration, more), 2);
        assert!(line.contains(named), "{line}");
    }
    let line = project.fails(
        &[
            "calibrate",
            "--input",
            &calibration,
            "--baseline",
            "base",
            "--name",
            "../c",
        ],
        2,
    );
    assert!(line.contains("name"), "{line}");
    // The store has no vectors without an encoder: said plainly, not as a usage error.
    let line = project.fails(&["calibrate", "--store", "s", "--name", "c"], 4);
    assert!(
        line.contains("--store") && line.contains("encoder"),
        "{line}"
    );

    // Nothing but the scorer was written.
    assert_eq!(files_below(&project.project()).len(), 3);
}

#[test]
fn a_scorer_saved_without_text_hashes_falls_back_to_the_whole_file_check() {
    let project = Project::new("earlier-scorer");
    // The scorer saved by the code before task 1.11 (fitted on the whole fixture).
    let saved = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("l2d-baseline")
        .join("tests")
        .join("fixtures")
        .join("scorer-1.7")
        .join("models")
        .join("baselines")
        .join("before-1.11-53c19878ccb7");
    let target = project
        .project()
        .join("models")
        .join("baselines")
        .join("before-1.11-53c19878ccb7");
    std::fs::create_dir_all(&target).unwrap();
    for file in ["baseline.json", "weights.bin"] {
        std::fs::copy(saved.join(file), target.join(file)).unwrap();
    }

    // The fitting file itself is refused.
    let fixture = fixture_path().to_string_lossy().into_owned();
    let args = |input: &str| {
        vec![
            "calibrate".to_string(),
            "--input".into(),
            input.to_string(),
            "--group-column".into(),
            "group".into(),
            "--baseline".into(),
            "before-1.11".into(),
            "--name".into(),
            "cal".into(),
        ]
    };
    let owned = args(&fixture);
    let line = project.fails(&owned.iter().map(String::as_str).collect::<Vec<_>>(), 4);
    assert!(line.contains("an input the scorer was fitted on"), "{line}");

    // A part of it under other bytes is not detected, and the command says so.
    let owned = args(&project.arg("calibration.csv"));
    let borrowed: Vec<&str> = owned.iter().map(String::as_str).collect();
    let value = project.json(&borrowed);
    assert_eq!(value["held_out"]["check"], "whole_file");
    assert_eq!(value["held_out"]["dropped"], 0);
    let note = value["held_out"]["note"].as_str().unwrap();
    assert!(note.contains("identical"), "{note}");
    assert_eq!(value["scorer"]["fitted_text_hashes"], Value::Null);
    let text = project.text(&borrowed);
    assert!(text.contains("held-out check by whole file only"), "{text}");
    assert!(text.contains(note), "{text}");

    // The earlier scorer scores and triages like any other.
    let triage = project.arg("triage.csv");
    let value = project.json(&[
        "triage",
        "--input",
        &triage,
        "--baseline",
        "before-1.11",
        "--calibration",
        "cal",
    ]);
    assert_eq!(
        value["scorers"][0]["revision"],
        "53c19878ccb777b54e64170818dec20fee792a77"
    );
}
