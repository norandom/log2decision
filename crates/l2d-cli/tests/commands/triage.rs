//! Check ranked and calibrated triage
//! rows and their output shape.

use super::*;

// --- l2d triage ----------------------------------------------------------------------------

const ROW_KEYS: [&str; 18] = [
    "row",
    "text",
    "label",
    "group",
    "first_position",
    "occurrences",
    "scorer",
    "ratio",
    "abstained",
    "list",
    "rank",
    "scored_down_by",
    "abstain_reason",
    "label_set",
    "p_good",
    "p_bad",
    "good_stratum",
    "bad_stratum",
];

fn assert_row_shape(row: &Value) {
    let object = row.as_object().unwrap();
    for key in ROW_KEYS {
        assert!(object.contains_key(key), "`{key}` missing in {row}");
    }
    assert!(object["ratios"].is_object(), "{row}");
    assert!(object["evidence"].is_object(), "{row}");
    assert_eq!(object.len(), ROW_KEYS.len() + 2, "{row}");
}

#[test]
fn triage_without_a_calibration_ranks_and_cuts_at_the_budget() {
    let project = Project::new("triage-plain");
    let fitted = project.fit();
    let triage = project.arg("triage.csv");
    let base = [
        "triage",
        "--input",
        &triage,
        "--group-column",
        "group",
        "--baseline",
        "base",
    ];

    let value = project.json(&base);
    assert_eq!(value["command"], "triage");
    assert_eq!(value["primary"], "baseline");
    assert_eq!(value["scorers"][0]["kind"], "baseline");
    assert_eq!(value["scorers"][0]["name"], "base");
    assert_eq!(
        value["scorers"][0]["revision"],
        fitted["scorer"]["revision"]
    );
    assert!(value["calibration"].is_null());
    assert!(value["review_budget"].is_null());
    assert_eq!(
        value["evidence_columns"],
        serde_json::json!(["no_features"])
    );
    let logs = count(&value["counts"]["logs"]);
    assert_eq!(logs, count(&value["input"]["distinct_texts"]));
    let review = rows(&value, "review");
    assert_eq!(review.len() as u64, logs);
    assert!(rows(&value, "scored_down").is_empty());
    assert!(rows(&value, "abstained").is_empty());
    let mut last = f64::INFINITY;
    for (index, row) in review.iter().enumerate() {
        assert_row_shape(row);
        assert_eq!(row["rank"], index + 1);
        assert_eq!(row["list"], "review");
        assert_eq!(row["scorer"], "baseline");
        assert!(row["label_set"].is_null() && row["p_good"].is_null());
        assert_eq!(row["evidence"]["no_features"], false);
        let ratio = row["ratio"].as_f64().unwrap();
        assert!(ratio <= last, "highest ratio first");
        last = ratio;
    }
    let triaging = &value["memory"]["operations"][1];
    assert_eq!(triaging["operation"], "triage");
    assert!(count(&triaging["batches"]["max_rows_used"]) >= logs);

    // Requirement 6.5: the budget keeps that many and marks the rest as scored down.
    let mut args = base.to_vec();
    args.extend_from_slice(&["--budget", "10"]);
    let budgeted = project.json(&args);
    assert_eq!(budgeted["review_budget"], 10);
    assert_eq!(rows(&budgeted, "review")[..], review[..10]);
    let scored_down = rows(&budgeted, "scored_down");
    assert_eq!(scored_down.len() as u64, logs - 10);
    for (row, ranked) in scored_down.iter().zip(&review[10..]) {
        assert_eq!(row["scored_down_by"], "budget_only");
        assert_eq!(row["text"], ranked["text"]);
        assert_eq!(row["rank"], ranked["rank"]);
    }
    assert_eq!(budgeted["counts"]["review"], 10);
    assert_eq!(budgeted["counts"]["scored_down"], logs - 10);
    assert_eq!(budgeted["counts"]["scored_down_by_budget"], logs - 10);
    assert_eq!(budgeted["counts"]["scored_down_by_calibration"], 0);

    // The text form: the three lists, the scorer, the counts; `--limit` rows per list.
    args.extend_from_slice(&["--limit", "4"]);
    let text = project.text(&args);
    for expected in [
        format!("triage of {logs} logs by the baseline scorer base"),
        "review budget: 10 logs".to_string(),
        format!("counts: 10 for review, {} scored down", logs - 10),
        "review (10 logs, highest ratio first; the first 4 shown)".to_string(),
        format!("scored down ({} logs", logs - 10),
        "abstained (0 logs".to_string(),
        "6 more".to_string(),
        "budget only".to_string(),
        format!("triage: {logs} logs in batches of at most "),
    ] {
        assert!(text.contains(&expected), "`{expected}` missing in:\n{text}");
    }
    assert!(
        !text.contains("error rate"),
        "no calibration, no error rate:\n{text}"
    );

    // Requirement 6.9: triage writes nothing.
    assert_eq!(files_below(&project.project()).len(), 3);
}

#[test]
fn triage_with_a_calibration_displays_the_three_lists_with_label_sets() {
    let project = Project::new("triage-calibrated");
    project.fit();
    let calibrated = project.calibrate();
    let triage = project.arg("triage.csv");
    let base = [
        "triage",
        "--input",
        &triage,
        "--group-column",
        "group",
        "--baseline",
        "base",
        "--calibration",
        "cal",
        "--error-rate",
        "0.1",
    ];
    let value = project.json(&base);

    let calibration = &value["calibration"];
    assert_eq!(calibration["name"], "cal");
    assert_eq!(
        calibration["revision"],
        calibrated["calibration"]["revision"]
    );
    assert_eq!(calibration["error_rate"], 0.1);
    assert!(calibration["note"].as_str().unwrap().starts_with(NOTE));

    // Every log is in exactly one list, and the lists are what the label sets say
    // (requirements 11.6, 11.7).
    let counts = &value["counts"];
    let logs = count(&counts["logs"]);
    let review = rows(&value, "review");
    let scored_down = rows(&value, "scored_down");
    let abstained = rows(&value, "abstained");
    assert_eq!(
        (review.len() + scored_down.len() + abstained.len()) as u64,
        logs
    );
    assert_eq!(counts["review"], review.len());
    assert_eq!(counts["scored_down"], scored_down.len());
    assert_eq!(counts["abstained"], abstained.len());
    let mut seen = BTreeSet::new();
    for row in review.iter().chain(scored_down).chain(abstained) {
        assert_row_shape(row);
        assert!(seen.insert(count(&row["row"])), "row twice: {row}");
        assert!(
            row["p_good"].is_number() && row["p_bad"].is_number(),
            "{row}"
        );
        for stratum in ["good_stratum", "bad_stratum"] {
            assert!(row[stratum] == "group" || row[stratum] == "pooled", "{row}");
        }
    }
    assert!(!review.is_empty() && !scored_down.is_empty(), "{counts}");
    for row in review {
        assert_eq!(row["label_set"], "bad");
        assert!(row["rank"].is_number());
    }
    for row in scored_down {
        assert_eq!(row["label_set"], "good");
        assert_eq!(row["scored_down_by"], "calibration");
    }
    for row in abstained {
        let reason = row["abstain_reason"].as_str().unwrap();
        match row["label_set"].as_str().unwrap() {
            "both" => assert_eq!(reason, "uncertain"),
            "neither" => assert_eq!(reason, "unlike_calibration"),
            other => panic!("{other}: {row}"),
        }
    }
    let sets = &calibration["sets"];
    assert_eq!(sets["bad"], review.len());
    assert_eq!(sets["good"], scored_down.len());
    assert_eq!(
        count(&sets["both"]) + count(&sets["neither"]),
        abstained.len() as u64
    );
    assert_eq!(counts["uncertain"], sets["both"]);
    assert_eq!(counts["unlike_calibration"], sets["neither"]);
    // Logs judged on a group's own list against the pooled list, per label.
    for label in ["good", "bad"] {
        let lists = &calibration["lists"][label];
        assert_eq!(
            count(&lists["group"]) + count(&lists["pooled"]),
            logs,
            "{lists}"
        );
        let own = review
            .iter()
            .chain(scored_down)
            .chain(abstained)
            .filter(|row| row[format!("{label}_stratum")] == "group")
            .count();
        assert_eq!(lists["group"], own);
    }
    assert!(
        count(&calibration["lists"]["good"]["group"]) > 0,
        "{calibration}"
    );

    // With a budget, calibration and budget are told apart on every scored-down log.
    let mut args = base.to_vec();
    args.extend_from_slice(&["--budget", "5"]);
    let budgeted = project.json(&args);
    assert_eq!(rows(&budgeted, "review").len(), 5);
    let by_budget = rows(&budgeted, "scored_down")
        .iter()
        .filter(|row| row["scored_down_by"] == "budget_only")
        .count();
    assert_eq!(by_budget, review.len() - 5);
    assert_eq!(budgeted["counts"]["scored_down_by_budget"], by_budget);
    assert_eq!(
        budgeted["counts"]["scored_down_by_calibration"],
        scored_down.len()
    );

    // The same lists on repeat and at another batch size (11.10, 12.6).
    let again = project.json(&base);
    for part in [
        "review",
        "scored_down",
        "abstained",
        "counts",
        "calibration",
        "input",
    ] {
        assert_eq!(again[part], value[part], "{part}");
    }
    let mut batched = vec!["--batch-rows", "7"];
    batched.extend_from_slice(&base);
    let batched = project.json(&batched);
    for list in [
        "review",
        "scored_down",
        "abstained",
        "counts",
        "calibration",
    ] {
        assert_eq!(batched[list], value[list], "{list}");
    }
    assert_eq!(
        batched["memory"]["operations"][1]["batches"]["max_rows_used"],
        7
    );

    // The text form (the done-criterion): the three lists with label sets and reasons,
    // the scorer, the statement of requirement 11.9, the counts.
    let text = project.text(&base);
    for expected in [
        format!("triage of {logs} logs by the baseline scorer base"),
        "calibration: cal".to_string(),
        "error rate 0.1".to_string(),
        NOTE.to_string(),
        format!(
            "label sets: {} good, {} bad, {} both, {} neither",
            sets["good"], sets["bad"], sets["both"], sets["neither"]
        ),
        format!(
            "judged on a group's own list / on the pooled list: good {} / {}, bad {} / {}",
            calibration["lists"]["good"]["group"],
            calibration["lists"]["good"]["pooled"],
            calibration["lists"]["bad"]["group"],
            calibration["lists"]["bad"]["pooled"]
        ),
        format!("review ({} logs", review.len()),
        format!("scored down ({} logs", scored_down.len()),
        format!("abstained ({} logs", abstained.len()),
        "by calibration".to_string(),
        " bad ".to_string(),
        " good ".to_string(),
    ] {
        assert!(text.contains(&expected), "`{expected}` missing in:\n{text}");
    }
    if !abstained.is_empty() {
        assert!(
            text.contains("uncertain") || text.contains("unlike the calibration logs"),
            "{text}"
        );
    }
}
