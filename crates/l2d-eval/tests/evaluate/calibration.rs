//! Fits and calibration for a held-out fold.
//! These tests check calibration membership and unsupported error rates.

use super::*;

// ---------------------------------------------------------------------------------------
// One fold
// ---------------------------------------------------------------------------------------

#[test]
fn a_fold_fits_on_one_side_and_scores_the_other() {
    let data = synthetic();
    let folds = mixed_first(&data, 3);
    let settings = settings();
    let held_out = folds.mask(0, data.groups());
    let result = evaluate_fold(&data, &held_out, &[], &settings, &mut budget()).unwrap();

    let held: Vec<u32> = (0..data.len() as u32)
        .filter(|&row| held_out[row as usize])
        .collect();
    assert_eq!(result.held_rows, held);
    assert_eq!(result.fitting_logs as usize, data.len() - held.len());

    // Every penalty of the grid was fitted on the whole fitting side and scored the
    // held-out side.
    let penalties: Vec<f64> = result.by_penalty.iter().map(|p| p.penalty).collect();
    assert_eq!(penalties, settings.penalties);
    for scored in &result.by_penalty {
        assert_eq!(scored.fit.rows, result.fitting_logs);
        assert_eq!(scored.ratios.len(), held.len());
        assert_eq!(scored.metrics.overall.logs as usize, held.len());
        assert!(scored.ratios.iter().all(|r| (0.0..=1.0).contains(r)));
    }

    // The choice: inner folds of the fitting side only, the smallest inner log loss.
    let inner = result.inner.as_ref().expect("a penalty was chosen");
    assert_eq!(inner.folds.len(), 2);
    let fitting_groups: BTreeSet<&String> = data
        .groups()
        .iter()
        .zip(&held_out)
        .filter(|(_, held)| !**held)
        .map(|(group, _)| group)
        .collect();
    let inner_groups: BTreeSet<&String> = inner.folds.iter().flatten().collect();
    assert_eq!(inner_groups, fitting_groups);
    for group in folds.held_out(0) {
        assert!(!inner_groups.contains(group), "{group} is held out");
    }
    assert_eq!(inner.scores.len(), 3);
    let best = inner
        .scores
        .iter()
        .min_by(|a, b| a.log_loss.partial_cmp(&b.log_loss).unwrap())
        .unwrap();
    assert_eq!(inner.chosen, best.penalty);
    assert!(result.chosen().is_some());
    assert_eq!(result.chosen().unwrap().penalty, inner.chosen);
    assert_eq!(result.default_penalty().unwrap().penalty, 1.0);
    // The second rule: the highest inner ROC AUC, the smaller penalty on a tie.
    let highest = inner
        .scores
        .iter()
        .map(|score| score.roc_auc.unwrap())
        .fold(0.0, f64::max);
    let by_area = inner
        .scores
        .iter()
        .find(|score| score.roc_auc.unwrap() == highest)
        .unwrap();
    assert_eq!(inner.chosen_by_roc_auc, Some(by_area.penalty));
    assert_eq!(result.chosen_by_roc_auc().unwrap().penalty, by_area.penalty);
    // An inner fit sees the fitting side less one inner fold.
    for score in &inner.scores {
        assert_eq!(score.fits.len(), 2);
        for fit in &score.fits {
            assert!(fit.rows < result.fitting_logs);
            assert_eq!(fit.penalty, score.penalty);
        }
        assert_eq!(
            score.fits.iter().map(|fit| fit.rows).sum::<u64>(),
            result.fitting_logs,
            "two inner folds: each log is fitted on once"
        );
    }
}

#[test]
fn the_calibration_logs_are_a_part_of_the_fitting_side_the_scorer_did_not_see() {
    let data = synthetic();
    let folds = mixed_first(&data, 3);
    let settings = settings();
    let held_out = folds.mask(1, data.groups());
    let result = evaluate_fold(&data, &held_out, &[], &settings, &mut budget()).unwrap();
    let inner = result.inner.as_ref().unwrap();

    // One calibration for the default penalty and one for the chosen one, unless they
    // are the same.
    let penalties: Vec<f64> = result.calibration.iter().map(|c| c.penalty).collect();
    if inner.chosen == 1.0 {
        assert_eq!(penalties, vec![1.0]);
    } else {
        assert_eq!(penalties, vec![1.0, inner.chosen]);
    }
    for calibration in &result.calibration {
        // The calibration logs are the first inner fold: groups of the fitting side.
        assert_eq!(calibration.calibration_groups, inner.folds[0]);
        for group in &calibration.calibration_groups {
            assert!(!folds.held_out(1).contains(group));
        }
        let calibration_logs = data
            .groups()
            .iter()
            .filter(|group| calibration.calibration_groups.contains(*group))
            .count() as u64;
        assert_eq!(
            calibration.calibration_logs[0] + calibration.calibration_logs[1],
            calibration_logs
        );
        // Its scorer was fitted on the fitting side less those logs.
        assert_eq!(calibration.fit.rows, result.fitting_logs - calibration_logs);
        assert_eq!(calibration.refused, None);

        // Coverage on the held-out side: every log is judged once.
        let held = result.held_rows.len() as u64;
        assert_eq!(calibration.label_sets.len() as u64, held);
        let overall = &calibration.overall;
        assert_eq!(overall.logs[0] + overall.logs[1], held);
        assert_eq!(overall.sets.iter().sum::<u64>(), held);
        assert!(overall.missed[0] <= overall.logs[0] && overall.missed[1] <= overall.logs[1]);
        let parts = [&calibration.cross_endpoint, &calibration.single_label];
        for label in 0..2 {
            assert_eq!(
                parts.iter().map(|part| part.logs[label]).sum::<u64>(),
                overall.logs[label]
            );
            assert_eq!(
                parts.iter().map(|part| part.missed[label]).sum::<u64>(),
                overall.missed[label]
            );
            assert_eq!(
                calibration
                    .per_group
                    .values()
                    .map(|part| part.logs[label])
                    .sum::<u64>(),
                calibration.cross_endpoint.logs[label]
            );
        }
        // The count of missed logs is the count of sets without the true label.
        let missed = result
            .held_rows
            .iter()
            .zip(&calibration.label_sets)
            .filter(|(row, set)| {
                let label = if data.bad()[**row as usize] {
                    Label::Bad
                } else {
                    Label::Good
                };
                !set.contains(label)
            })
            .count() as u64;
        assert_eq!(overall.missed[0] + overall.missed[1], missed);
    }
}

#[test]
fn an_error_rate_the_calibration_logs_cannot_support_is_reported_not_guessed() {
    let data = synthetic();
    let folds = mixed_first(&data, 3);
    let settings = EvalSettings {
        error_rate: 0.001,
        ..settings()
    };
    let held_out = folds.mask(0, data.groups());
    let result = evaluate_fold(&data, &held_out, &[], &settings, &mut budget()).unwrap();
    for calibration in &result.calibration {
        let refusal = calibration
            .refused
            .as_ref()
            .expect("0.001 is not supported");
        assert!(
            refusal.contains("0.001") || refusal.contains("error rate"),
            "{refusal}"
        );
        assert!(calibration.label_sets.is_empty());
        assert_eq!(calibration.overall.logs, [0, 0]);
    }
}
