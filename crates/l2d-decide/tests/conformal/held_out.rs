//! Section The fixture: provenance, saving and loading, with its banner, first part:
//! the held-out part of the fixture calibrates the scorer, logs it was fitted on are
//! refused, and a calibration fitted on it loads back identically. The section's
//! helpers are in `main.rs`.

use super::*;

// ---------------------------------------------------------------------------------------
// The fixture: provenance, saving and loading
// ---------------------------------------------------------------------------------------

#[test]
fn the_held_out_part_of_the_fixture_calibrates_the_scorer() {
    let fixture = fixture("calibrates");
    let calibrator = fixture.calibrate();
    assert_eq!(calibrator.scorer_kind(), ScorerKind::Baseline);
    assert_eq!(calibrator.scorer_revision(), fixture.scorer.revision());
    assert_eq!(calibrator.settings(), &settings(10));

    // One calibration log per labelled distinct text of the held-out part.
    let held = fixture.held_out.0.to_records();
    let count = |label: Label| held.iter().filter(|record| record.label == label).count() as u64;
    assert_eq!(
        (calibrator.good(), calibrator.bad()),
        (count(Label::Good), count(Label::Bad))
    );
    assert!(calibrator.good() >= 40 && calibrator.bad() >= 30);

    // The ratios are the scorer's: the pooled p-values equal the direct computation.
    let ratios = |label: Label| -> Vec<f32> {
        held.iter()
            .filter(|record| record.label == label)
            .map(|record| fixture.scorer.ratio(&record.text))
            .collect()
    };
    let (good, bad) = (ratios(Label::Good), ratios(Label::Bad));
    for ratio in grid() {
        let found = calibrator.predict(ratio, None, 0.1).unwrap();
        assert_eq!(found.p_good, direct_p(&good, Label::Good, ratio));
        assert_eq!(found.p_bad, direct_p(&bad, Label::Bad, ratio));
    }

    // Each held-out group has 12 good and 9 bad texts: with ten as the minimum the good
    // logs are calibrated per group and the bad logs on the pooled list.
    let strata = calibrator.strata();
    assert_eq!(strata.len(), 6, "{strata:?}");
    for group in HELD_OUT {
        let decision = calibrator.predict(0.5, Some(group), 0.1).unwrap();
        assert_eq!(decision.good_stratum, Stratum::Group(group.into()));
        assert_eq!(decision.bad_stratum, Stratum::Pooled);
    }
    // Lists of 12 logs support 1/13, so the default rate is refused with that figure.
    assert_eq!(
        calibrator
            .predict(0.5, None, DEFAULT_ERROR_RATE)
            .unwrap_err(),
        CalibrationError::TooFewLogs {
            good: 12,
            bad: calibrator.bad(),
            smallest_supported: (1.0_f64 / 13.0) as f32
        }
    );
}

#[test]
fn logs_the_scorer_was_fitted_on_are_refused_for_calibration() {
    let fixture = fixture("provenance");
    let calibrate = |scorer: &BaselineScorer, logs: &LogsFrame, inputs: &[InputSummary]| {
        ConformalCalibrator::fit_baseline(scorer, logs, inputs, &settings(10), &budget())
    };
    let (fit_logs, fit_summary) = &fixture.fitting;
    let (held_logs, held_summary) = &fixture.held_out;

    // The fitting input itself.
    let error =
        calibrate(&fixture.scorer, fit_logs, std::slice::from_ref(fit_summary)).unwrap_err();
    assert_eq!(
        error,
        CalibrationError::SameInputAsFitting {
            content_sha256: fit_summary.content_sha256.clone()
        }
    );
    assert!(error.to_string().contains(&fit_summary.content_sha256));
    assert_eq!(L2dError::from(error).exit_code(), 4);

    // The fitting input among several, and its hash written in upper case.
    let mut shouted = fit_summary.clone();
    shouted.content_sha256 = shouted.content_sha256.to_uppercase();
    let both = [held_summary.clone(), shouted];
    assert!(matches!(
        calibrate(&fixture.scorer, held_logs, &both),
        Err(CalibrationError::SameInputAsFitting { .. })
    ));

    // A scorer that does not say what it was fitted on.
    let unknown = BaselineScorer::fit_with(
        fit_logs,
        &[],
        &BaselineSettings {
            buckets: 4_096,
            ..BaselineSettings::default()
        },
        &budget(),
    )
    .unwrap();
    let error = calibrate(&unknown, held_logs, std::slice::from_ref(held_summary)).unwrap_err();
    assert_eq!(error, CalibrationError::UnknownFittingInputs);
    assert_eq!(L2dError::from(error).exit_code(), 4);

    // Calibration logs that do not say where they come from.
    let error = calibrate(&fixture.scorer, held_logs, &[]).unwrap_err();
    assert_eq!(error, CalibrationError::UnknownCalibrationInputs);
    assert_eq!(L2dError::from(error).exit_code(), 4);

    // The held-out input is accepted.
    assert!(
        calibrate(
            &fixture.scorer,
            held_logs,
            std::slice::from_ref(held_summary)
        )
        .is_ok()
    );
}

#[test]
fn a_calibration_fitted_on_the_held_out_part_loads_back_identically() {
    let fixture = fixture("round-trip");
    let paths = fixture.scratch.paths();
    let calibrator = fixture.calibrate();

    let dir = calibrator.save(&paths, "mini").unwrap();
    assert_eq!(
        dir,
        paths
            .calibrations_dir()
            .join(format!("mini-{}", &calibrator.revision()[..12]))
    );
    assert_eq!(dir, paths.calibration_dir("mini", calibrator.revision()));
    assert!(
        dir.starts_with(std::env::temp_dir()),
        "{} is a scratch place",
        dir.display()
    );

    for loaded in [
        ConformalCalibrator::load(&dir).unwrap(),
        ConformalCalibrator::load_under(&paths, &dir).unwrap(),
    ] {
        assert_eq!(loaded, calibrator);
        assert_eq!(loaded.revision(), calibrator.revision());
        assert_eq!(loaded.scorer_kind(), ScorerKind::Baseline);
        assert_eq!(loaded.scorer_revision(), fixture.scorer.revision());
        assert_eq!(loaded.settings(), calibrator.settings());
        assert_eq!(loaded.strata(), calibrator.strata());
        assert_eq!(loaded.smallest_supported(), calibrator.smallest_supported());
        for group in [
            None,
            Some(HELD_OUT[0]),
            Some(HELD_OUT[3]),
            Some("/elsewhere"),
        ] {
            for error_rate in [0.1, 0.25, 0.5] {
                assert_eq!(
                    decisions(&loaded, group, error_rate),
                    decisions(&calibrator, group, error_rate)
                );
            }
        }
        // The held-out logs themselves get the same sets from both.
        for record in fixture.held_out.0.records() {
            let ratio = fixture.scorer.ratio(&record.text);
            let group = record.group.as_deref();
            assert_eq!(
                loaded.predict(ratio, group, 0.1).unwrap(),
                calibrator.predict(ratio, group, 0.1).unwrap()
            );
        }
    }
}
