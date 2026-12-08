//! Section Repeatability: repeated calibration and any order of the calibration logs
//! give the same label sets and revision, and the revision names the scorer, the
//! settings and the calibration logs.

use super::*;

// ---------------------------------------------------------------------------------------
// Repeatability
// ---------------------------------------------------------------------------------------

#[test]
fn repeated_calibration_gives_identical_label_sets_and_the_same_revision() {
    let (good, bad) = overlapping();
    let rows = ungrouped(&good, &bad);
    let first = fitted(&rows, 100);
    let second = fitted(&rows, 100);
    assert_eq!(first.revision(), second.revision());
    assert_eq!(first, second);
    for error_rate in [0.05, 0.1, 0.3] {
        assert_eq!(
            decisions(&first, None, error_rate),
            decisions(&second, None, error_rate)
        );
        // Asking the same calibrator again changes nothing either.
        assert_eq!(
            decisions(&first, None, error_rate),
            decisions(&first, None, error_rate)
        );
    }
}

#[test]
fn the_order_of_the_calibration_logs_does_not_matter() {
    let (good, bad) = overlapping();
    let rows = ungrouped(&good, &bad);
    let mut reversed = rows.clone();
    reversed.reverse();
    let (forward, backward) = (fitted(&rows, 100), fitted(&reversed, 100));
    assert_eq!(forward.revision(), backward.revision());
    assert_eq!(
        decisions(&forward, None, 0.05),
        decisions(&backward, None, 0.05)
    );
}

#[test]
fn the_revision_names_the_scorer_the_settings_and_the_calibration_logs() {
    let (good, bad) = overlapping();
    let rows = ungrouped(&good, &bad);
    let fit = |rows: &[Row<'_>], kind, revision: &str, min| {
        ConformalCalibrator::fit_with(&frame(rows), kind, revision, &settings(min), &budget())
            .unwrap()
            .revision()
            .to_owned()
    };
    let base = fit(&rows, ScorerKind::Baseline, REVISION, 100);
    assert_eq!(base.len(), 40);
    assert!(
        base.bytes()
            .all(|byte| byte.is_ascii_hexdigit() && !byte.is_ascii_uppercase())
    );

    let mut changed = rows.clone();
    changed[0].0 += 0.001;
    let others = [
        fit(&rows, ScorerKind::Neighbour, REVISION, 100),
        fit(
            &rows,
            ScorerKind::Baseline,
            &REVISION.replace('0', "1"),
            100,
        ),
        fit(&rows, ScorerKind::Baseline, REVISION, 99),
        fit(&changed, ScorerKind::Baseline, REVISION, 100),
        fit(&rows[1..], ScorerKind::Baseline, REVISION, 100),
    ];
    for (index, other) in others.iter().enumerate() {
        assert_ne!(&base, other, "change {index} left the revision as it was");
    }
}
