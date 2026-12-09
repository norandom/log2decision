//! Section Refusals (2.3), with its banner: nine labelled logs, or ten with four of one
//! label, are refused with the counts, the smallest accepted set fits, rows labelled
//! unknown are ignored, and unusable settings are invalid input.

use super::*;

// ---------------------------------------------------------------------------------------
// Refusals (2.3)
// ---------------------------------------------------------------------------------------

#[test]
fn nine_labelled_logs_are_refused_with_the_counts() {
    // 5 good and 4 bad: nine labelled, and unknown rows do not count.
    let logs = synthetic(5, 4, 30);
    let error = BaselineScorer::fit_with(&logs, &[], &small(), &budget()).unwrap_err();
    assert_eq!(error, FitError::TooFewLabels { good: 5, bad: 4 });
    let reason = refusal(error);
    assert!(
        reason.contains("found 9 labelled (5 good, 4 bad)"),
        "{reason}"
    );
    assert!(reason.contains("at least 10 labelled logs"), "{reason}");

    let error =
        BaselineScorer::fit_with(&synthetic(9, 0, 0), &[], &small(), &budget()).unwrap_err();
    assert_eq!(error, FitError::TooFewLabels { good: 9, bad: 0 });
}

#[test]
fn ten_labelled_logs_with_four_of_one_label_are_refused_with_the_counts() {
    let error =
        BaselineScorer::fit_with(&synthetic(6, 4, 0), &[], &small(), &budget()).unwrap_err();
    assert_eq!(error, FitError::TooFewLabels { good: 6, bad: 4 });
    let reason = refusal(error);
    assert!(
        reason.contains("found 10 labelled (6 good, 4 bad)"),
        "{reason}"
    );
    assert!(reason.contains("at least 5 of each label"), "{reason}");

    let error =
        BaselineScorer::fit_with(&synthetic(4, 40, 0), &[], &small(), &budget()).unwrap_err();
    assert_eq!(error, FitError::TooFewLabels { good: 4, bad: 40 });
    assert_eq!(L2dError::from(error).exit_code(), 4);

    let error =
        BaselineScorer::fit_with(&LogsFrame::empty(), &[], &small(), &budget()).unwrap_err();
    assert_eq!(error, FitError::TooFewLabels { good: 0, bad: 0 });
}

#[test]
fn the_smallest_accepted_set_fits() {
    let scorer = fit(&synthetic(5, 5, 0), &small());
    let report = scorer.fit_report();
    assert_eq!((report.rows, report.good, report.bad), (10, 5, 5));
}

#[test]
fn rows_labelled_unknown_are_ignored() {
    let with_unknown = synthetic(12, 9, 25);
    let labelled: Vec<LogRecord> = with_unknown
        .records()
        .filter(|record| record.label != Label::Unknown)
        .collect();
    assert_eq!(labelled.len(), 21);
    let without_unknown = LogsFrame::from_records(&labelled).unwrap();

    let a = fit(&with_unknown, &small());
    let b = fit(&without_unknown, &small());
    assert_eq!(weight_bits(&a), weight_bits(&b));
    assert_eq!(a.revision(), b.revision());
    assert_eq!(a.fit_report().unknown_ignored, 25);
    assert_eq!(b.fit_report().unknown_ignored, 0);
    assert_eq!(a.fit_report().rows, 21);
}

#[test]
fn unusable_settings_are_invalid_input() {
    let logs = synthetic(6, 6, 0);
    let cases = [
        BaselineSettings {
            buckets: 0,
            ..small()
        },
        BaselineSettings {
            ngram_max: 0,
            ..small()
        },
        BaselineSettings {
            l2: -1.0,
            ..small()
        },
        BaselineSettings {
            l2: f64::NAN,
            ..small()
        },
        BaselineSettings {
            tolerance: f64::INFINITY,
            ..small()
        },
        BaselineSettings {
            max_iter: 0,
            ..small()
        },
    ];
    for settings in cases {
        let error = BaselineScorer::fit_with(&logs, &[], &settings, &budget()).unwrap_err();
        assert!(
            matches!(error, FitError::InvalidSettings { .. }),
            "{settings:?}: {error:?}"
        );
        assert_eq!(L2dError::from(error).exit_code(), 2);
    }
}
