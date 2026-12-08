//! Section Refusals: error rates the counts do or do not support, no logs of a label,
//! invalid error rates, ratios, frames and minimums, the memory limit, and a
//! calibration tied to its scorer; with `evenly`, which only these use.

use super::*;

// ---------------------------------------------------------------------------------------
// Refusals
// ---------------------------------------------------------------------------------------

fn evenly(count: usize, from: f32, to: f32) -> Vec<f32> {
    (0..count)
        .map(|step| from + (to - from) * step as f32 / count as f32)
        .collect()
}

#[test]
fn an_error_rate_the_counts_do_not_support_is_refused_with_counts_and_smallest_rate() {
    // 19 logs support 1/20 = 0.05; 18 logs support 1/19 only.
    let enough = fitted(
        &ungrouped(&evenly(19, 0.0, 0.4), &evenly(40, 0.6, 1.0)),
        100,
    );
    assert_eq!(enough.smallest_supported(), 0.05);
    assert!(enough.predict(0.5, None, 0.05).is_ok());
    assert!(enough.require_error_rate(0.05).is_ok());

    let short = fitted(
        &ungrouped(&evenly(40, 0.0, 0.4), &evenly(18, 0.6, 1.0)),
        100,
    );
    let smallest = (1.0_f64 / 19.0) as f32;
    assert_eq!(short.smallest_supported(), smallest);
    let refused = short.predict(0.5, None, 0.05).unwrap_err();
    assert_eq!(
        refused,
        CalibrationError::TooFewLogs {
            good: 40,
            bad: 18,
            smallest_supported: smallest
        }
    );
    assert_eq!(short.require_error_rate(0.05).unwrap_err(), refused);
    let message = refused.to_string();
    assert!(
        message.contains("40 good") && message.contains("18 bad"),
        "{message}"
    );
    assert!(message.contains("0.0526"), "{message}");
    let as_tool_error = L2dError::from(refused);
    assert_eq!(as_tool_error.exit_code(), 4);

    // The smallest supported rate itself, and anything above it, is accepted.
    assert!(short.predict(0.5, None, smallest).is_ok());
    assert!(short.predict(0.5, None, 0.06).is_ok());
}

#[test]
fn a_decimal_error_rate_exactly_at_the_limit_is_accepted() {
    // 1/100 is supported by 99 logs. 0.01 as a 32-bit float lies just below 1/100; the
    // comparison is made on the 32-bit values, so the rate the analyst typed counts.
    let exact = fitted(
        &ungrouped(&evenly(99, 0.0, 0.4), &evenly(99, 0.6, 1.0)),
        100,
    );
    assert!(exact.predict(0.5, None, 0.01).is_ok());
    let short = fitted(
        &ungrouped(&evenly(98, 0.0, 0.4), &evenly(99, 0.6, 1.0)),
        100,
    );
    assert!(matches!(
        short.predict(0.5, None, 0.01),
        Err(CalibrationError::TooFewLogs {
            good: 98,
            bad: 99,
            ..
        })
    ));
}

#[test]
fn the_smallest_list_in_use_decides_which_error_rates_are_supported() {
    // With ten logs per group as the minimum, the group lists of ten logs support 1/11.
    let mut rows = ungrouped(&evenly(200, 0.0, 0.4), &evenly(200, 0.6, 1.0));
    for ratio in evenly(10, 0.0, 0.4) {
        rows.push((ratio, Label::Good, Some("/ten")));
    }
    let calibrator = fitted(&rows, 10);
    let smallest = (1.0_f64 / 11.0) as f32;
    assert_eq!(calibrator.smallest_supported(), smallest);
    // The refusal is the same for every log, whichever list the log would use.
    for group in [Some("/ten"), None] {
        assert_eq!(
            calibrator.predict(0.5, group, 0.05).unwrap_err(),
            CalibrationError::TooFewLogs {
                good: 10,
                bad: 200,
                smallest_supported: smallest
            }
        );
        assert!(calibrator.predict(0.5, group, 0.1).is_ok());
    }
    // With the default minimum the group is pooled and 0.05 is supported.
    assert!(fitted(&rows, 100).predict(0.5, Some("/ten"), 0.05).is_ok());
}

#[test]
fn calibration_without_logs_of_a_label_is_refused() {
    for (good, bad) in [(0, 50), (50, 0), (0, 0)] {
        let rows = ungrouped(&evenly(good, 0.0, 0.4), &evenly(bad, 0.6, 1.0));
        assert_eq!(
            fit_rows(&rows, 100).unwrap_err(),
            CalibrationError::TooFewLogs {
                good: good as u64,
                bad: bad as u64,
                smallest_supported: 1.0
            }
        );
    }
}

#[test]
fn error_rates_outside_zero_to_one_are_invalid() {
    let (good, bad) = overlapping();
    let calibrator = fitted(&ungrouped(&good, &bad), 100);
    for error_rate in [0.0, 1.0, -0.05, 1.5, f32::NAN, f32::INFINITY] {
        match calibrator.predict(0.5, None, error_rate) {
            Err(error @ CalibrationError::InvalidErrorRate { .. }) => {
                assert_eq!(L2dError::from(error).exit_code(), 2);
            }
            other => panic!("error rate {error_rate}: {other:?}"),
        }
    }
}

#[test]
fn ratios_outside_zero_to_one_are_invalid() {
    let (good, bad) = overlapping();
    let calibrator = fitted(&ungrouped(&good, &bad), 100);
    for ratio in [-0.01, 1.01, f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        assert!(
            matches!(
                calibrator.predict(ratio, None, 0.05),
                Err(CalibrationError::InvalidRatio { .. })
            ),
            "ratio {ratio}"
        );
        let mut rows = ungrouped(&good, &bad);
        rows.push((ratio, Label::Good, None));
        match fit_rows(&rows, 100) {
            Err(CalibrationError::InvalidPoints { detail }) => {
                assert!(detail.contains("row 600"), "{detail}");
            }
            other => panic!("ratio {ratio}: {other:?}"),
        }
    }
}

#[test]
fn a_frame_that_is_not_a_calibration_points_frame_is_invalid() {
    let good = frame(&ungrouped(&[0.1; 30], &[0.9; 30]));
    assert_eq!(
        good.get_column_names_str(),
        ["ratio", "label", "group"],
        "the documented columns"
    );
    assert_eq!(
        good.dtypes(),
        [DataType::Float32, DataType::String, DataType::String]
    );
    let fit = |frame: &DataFrame| {
        ConformalCalibrator::fit_with(
            frame,
            ScorerKind::Baseline,
            REVISION,
            &settings(100),
            &budget(),
        )
    };
    assert!(fit(&good).is_ok());

    let invalid = |frame: DataFrame, what: &str| match fit(&frame) {
        Err(CalibrationError::InvalidPoints { .. }) => {}
        other => panic!("{what}: {other:?}"),
    };
    // A column missing, one too many, another order, another type.
    invalid(good.drop("group").unwrap(), "no group column");
    let mut extra = good.clone();
    extra
        .with_column(Column::new("text".into(), vec!["t"; 60]))
        .unwrap();
    invalid(extra, "an extra column");
    invalid(
        good.select(["label", "ratio", "group"]).unwrap(),
        "another order",
    );
    let mut wide = good.clone();
    wide.with_column(Column::new("ratio".into(), vec![0.5_f64; 60]))
        .unwrap();
    invalid(wide, "ratio as Float64");
    // A null ratio, a null label, a label that is not a label.
    let nullable = |ratio: Option<f32>, label: Option<&str>| {
        let mut ratios: Vec<Option<f32>> = vec![Some(0.1); 59];
        ratios.push(ratio);
        let mut labels: Vec<Option<&str>> = vec![Some("good"); 30];
        labels.extend(vec![Some("bad"); 29]);
        labels.push(label);
        DataFrame::new(vec![
            Column::new("ratio".into(), ratios),
            Column::new("label".into(), labels),
            Column::new("group".into(), vec![None::<&str>; 60]),
        ])
        .unwrap()
    };
    assert!(fit(&nullable(Some(0.5), Some("bad"))).is_ok());
    invalid(nullable(None, Some("bad")), "a null ratio");
    invalid(nullable(Some(0.5), None), "a null label");
    invalid(
        nullable(Some(0.5), Some("Bad")),
        "a label that is not a label",
    );
}

#[test]
fn a_minimum_of_zero_logs_per_group_is_invalid() {
    let (good, bad) = overlapping();
    let error = fit_rows(&ungrouped(&good, &bad), 0).unwrap_err();
    assert!(
        matches!(error, CalibrationError::InvalidSettings { .. }),
        "{error:?}"
    );
    assert_eq!(L2dError::from(error).exit_code(), 2);
}

#[test]
fn a_calibration_above_the_memory_limit_is_refused_with_estimate_and_limit() {
    let mut draws = Draws(3);
    let rows = ungrouped(
        &draws.ratios(60_000, 0.3, 0.1),
        &draws.ratios(60_000, 0.7, 0.1),
    );
    let points = frame(&rows);
    let estimate = estimated_bytes(points.height() as u64, 0);
    assert!(
        estimate > MIB,
        "the estimate of 120,000 points is {estimate} bytes"
    );

    // 33 MiB as the limit leaves 1 MiB after what the tool keeps for itself.
    let tight = budget_with_limit(Some(33 * MIB));
    let fit = |budget: &MemoryBudget| {
        ConformalCalibrator::fit_with(
            &points,
            ScorerKind::Baseline,
            REVISION,
            &settings(100),
            budget,
        )
    };
    assert_eq!(estimate, MIB + 200 * 120_000);
    assert_eq!(tight.left_bytes(), MIB);
    match fit(&tight) {
        Err(CalibrationError::Memory(error @ L2dError::Refused { .. })) => {
            let message = error.to_string();
            assert!(message.contains("calibrating"), "{message}");
            assert!(
                message.contains("needs the whole dataset in memory"),
                "{message}"
            );
            // Requirement 12.5: the refusal states the estimate and the limit, and what
            // the limit leaves, in bytes.
            assert!(
                message.contains(&format!("estimated 23.9 MiB ({estimate} bytes)")),
                "the estimate is not named: {message}"
            );
            assert!(
                message.contains(&format!(
                    "the memory limit of 33.0 MiB ({} bytes)",
                    33 * MIB
                )),
                "the limit is not named: {message}"
            );
            assert!(
                message.contains(&format!("but 1.0 MiB ({MIB} bytes) is left")),
                "what is left is not named: {message}"
            );
            assert_eq!(
                L2dError::from(CalibrationError::Memory(error)).exit_code(),
                4
            );
        }
        other => panic!("expected a memory refusal, got {other:?}"),
    }
    assert!(fit(&budget()).is_ok());
    // The estimate is the figure that is held against the limit: a limit that leaves
    // exactly the estimate is enough, one byte less is refused naming both.
    let enough = 32 * MIB + estimate;
    assert!(fit(&budget_with_limit(Some(enough))).is_ok());
    match fit(&budget_with_limit(Some(enough - 1))) {
        Err(CalibrationError::Memory(L2dError::Refused { reason })) => {
            assert!(reason.contains(&format!("({estimate} bytes)")), "{reason}");
            assert!(
                reason.contains(&format!("({} bytes) is left", estimate - 1)),
                "{reason}"
            );
            assert!(
                reason.contains(&format!("({} bytes)", enough - 1)),
                "{reason}"
            );
        }
        other => panic!("expected a memory refusal, got {other:?}"),
    }
    // The estimate grows with the number of points.
    assert!(estimated_bytes(0, 0) < estimated_bytes(1_000, 0));
    assert!(estimated_bytes(1_000, 0) < estimated_bytes(1_000_000, 0));
}

#[test]
fn a_calibration_is_tied_to_the_scorer_it_was_made_for() {
    let (good, bad) = overlapping();
    let calibrator = fitted(&ungrouped(&good, &bad), 100);
    assert_eq!(calibrator.scorer_kind(), ScorerKind::Baseline);
    assert_eq!(calibrator.scorer_revision(), REVISION);
    assert!(
        calibrator
            .require_scorer(ScorerKind::Baseline, REVISION)
            .is_ok()
    );
    let other = REVISION.replace('0', "f");
    for (kind, revision) in [
        (ScorerKind::Neighbour, REVISION),
        (ScorerKind::Baseline, &other),
    ] {
        let error = calibrator.require_scorer(kind, revision).unwrap_err();
        assert!(
            matches!(error, CalibrationError::OtherScorer { .. }),
            "{error:?}"
        );
        let message = error.to_string();
        assert!(
            message.contains(REVISION) && message.contains(revision),
            "{message}"
        );
        assert_eq!(L2dError::from(error).exit_code(), 4);
    }
}
