//! End-to-end reports from the mini fixture.
//! These tests check reproducibility and calendar dates.

use super::*;

// ---------------------------------------------------------------------------------------
// The mini fixture, end to end, with the report
// ---------------------------------------------------------------------------------------

fn fixture() -> (LogsFrame, InputSummary) {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("..")
        .join("tests")
        .join("fixtures")
        .join("mini-labelled.csv");
    LabelledAdapter::new(LabelledFormat::Csv)
        .with_group_column("group")
        .read(&path)
        .expect("the fixture is readable")
}

/// A directory of this test under the system's temporary directory, empty.
fn temporary(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("l2d-eval-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

#[test]
fn the_fixture_is_evaluated_end_to_end_and_the_report_repeats_byte_for_byte() {
    let (logs, summary) = fixture();
    let data = EvalLogs::new(&logs);
    // 169 distinct texts, one of them with both labels: left out.
    assert_eq!(data.len(), 168);
    assert_eq!(data.unknown_left_out(), 1);
    assert_eq!(data.mixed_groups().len(), 8);

    let all = units(data.groups(), &[]).unwrap();
    let arrangements = [Arrangement {
        name: "balanced-4".into(),
        rule: "four balanced folds by group key".into(),
        folds: Folds::balanced(&all, 4).unwrap(),
        together: Vec::new(),
    }];
    // The fixture's POST rows put a space before the body, so only keep makes sense.
    let modes = [EvalSettings {
        baseline: BaselineSettings {
            buckets: 4_096,
            routing: RoutingMode::Keep,
            ..BaselineSettings::default()
        },
        penalties: vec![0.1, 1.0, 10.0],
        inner_folds: 3,
        error_rate: 0.2,
        calibration: CalibrationSettings::default(),
        budget_share: 0.25,
        small_endpoint: 5,
    }];
    let run = || evaluate(&data, &arrangements, &modes, 2, &budget()).unwrap();
    let results = run();

    let folds = &results[0].modes[0].folds;
    assert_eq!(folds.len(), 4);
    let mut times = vec![0_u32; data.len()];
    for (index, fold) in folds.iter().enumerate() {
        assert_eq!(fold.held_rows.len(), 42, "two groups of 21 texts");
        for row in &fold.held_rows {
            times[*row as usize] += 1;
            assert!(
                arrangements[0]
                    .folds
                    .held_out(index)
                    .contains(&data.groups()[*row as usize])
            );
        }
        assert_eq!(fold.fitting_logs, 126);
        assert_eq!(fold.calibration[0].refused, None);
    }
    assert!(times.iter().all(|&count| count == 1));
    let summary_default = rule_summary(&data, folds, &modes[0], |fold| fold.default_penalty());
    let auc = summary_default.roc_auc.unwrap();
    assert_eq!(auc.count, 4);
    assert!(
        auc.mean > 0.5,
        "the baseline ranks the fixture's attacks no better than chance: {auc:?}"
    );
    assert_eq!(summary_default.pooled.logs, 168);
    assert_eq!(summary_default.single_label.logs, 0);

    // The report: JSON and a readable summary, the same bytes on a second run.
    let report = |results| Report {
        task: "test".into(),
        date: "2026-11-13".into(),
        dataset: Dataset {
            name: "mini-labelled".into(),
            summary: summary.clone(),
        },
        data: &data,
        arrangements: &arrangements,
        modes: &modes,
        results,
        notes: serde_json::json!({ "note": "fixture" }),
    };
    let dir = temporary("fixture-report");
    let (json_path, text_path) = write_report(&dir, "first", &report(&results)).unwrap();
    let again = run();
    let (json_again, text_again) = write_report(&dir, "second", &report(&again)).unwrap();
    let json = std::fs::read(&json_path).unwrap();
    assert_eq!(json, std::fs::read(&json_again).unwrap());
    assert_eq!(
        std::fs::read(&text_path).unwrap(),
        std::fs::read(&text_again).unwrap()
    );
    assert_eq!(json_path.extension().unwrap(), "json");
    assert_eq!(text_path.extension().unwrap(), "md");

    // Requirement 9.6: the dataset and its hash, the settings, the date; and the fold
    // membership.
    let value: serde_json::Value = serde_json::from_slice(&json).unwrap();
    assert_eq!(
        String::from_utf8(json.clone()).unwrap(),
        serde_json::to_string_pretty(&report_json(&report(&results))).unwrap() + "\n"
    );
    assert_eq!(value["date"], "2026-11-13");
    assert_eq!(value["dataset"]["name"], "mini-labelled");
    assert_eq!(value["dataset"]["sha256"], summary.content_sha256.as_str());
    assert_eq!(value["dataset"]["distinct_texts"], 169);
    assert_eq!(value["dataset"]["evaluated_logs"], 168);
    assert_eq!(value["dataset"]["unlabelled_left_out"], 1);
    let arrangement = &value["arrangements"][0];
    assert_eq!(arrangement["name"], "balanced-4");
    let membership: usize = arrangement["folds"]
        .as_array()
        .unwrap()
        .iter()
        .map(|fold| fold["held_out_groups"].as_array().unwrap().len())
        .sum();
    assert_eq!(membership, 8);
    assert_eq!(
        arrangement["folds"][0]["held_out_sha256"],
        arrangements[0].folds.membership_sha256(0).as_str()
    );
    let mode = &arrangement["modes"][0];
    assert_eq!(mode["settings"]["routing"], "keep");
    assert_eq!(
        mode["settings"]["penalties"],
        serde_json::json!([0.1, 1.0, 10.0])
    );
    assert_eq!(mode["settings"]["error_rate"].as_f64().unwrap() as f32, 0.2);
    for rule in ["default", "chosen_inside_fold"] {
        let summary = &mode["summary"][rule];
        assert_eq!(
            summary["cross_endpoint"]["per_fold_roc_auc"]
                .as_array()
                .unwrap()
                .len(),
            4
        );
        assert!(summary["cross_endpoint"]["roc_auc"]["mean"].is_number());
        assert!(summary["calibration"]["good"]["achieved_error_rate"].is_number());
    }
    let second = &mode["summary"]["chosen_by_inner_roc_auc"];
    assert_eq!(
        second["cross_endpoint"]["per_fold_roc_auc"]
            .as_array()
            .unwrap()
            .len(),
        4
    );
    assert!(second["calibration"].is_null());
    assert_eq!(
        mode["summary"]["sensitivity"].as_array().unwrap().len(),
        3,
        "one entry per penalty of the grid"
    );
    // No timing in the report: it would not repeat.
    let text = String::from_utf8(json).unwrap();
    assert!(!text.contains("seconds"));
    let markdown = report_markdown(&report(&results));
    assert!(markdown.contains(&summary.content_sha256));
    assert!(markdown.contains("balanced-4"));
    assert!(markdown.contains("2026-11-13"));

    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn the_date_of_a_moment_is_its_calendar_day() {
    use std::time::{Duration, UNIX_EPOCH};
    assert_eq!(date_of(UNIX_EPOCH), "1970-01-01");
    // 2026-11-13 00:00:00 UTC is 20,770 days after the epoch.
    let day = Duration::from_secs(20_770 * 86_400);
    assert_eq!(date_of(UNIX_EPOCH + day), "2026-11-13");
    assert_eq!(
        date_of(UNIX_EPOCH + day + Duration::from_secs(86_399)),
        "2026-11-13"
    );
    assert_eq!(
        date_of(UNIX_EPOCH + day + Duration::from_secs(86_400)),
        "2026-11-14"
    );
    // A leap day: 2024-02-29 is day 19,782.
    assert_eq!(
        date_of(UNIX_EPOCH + Duration::from_secs(19_782 * 86_400)),
        "2024-02-29"
    );
}
