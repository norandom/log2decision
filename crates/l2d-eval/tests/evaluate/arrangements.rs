//! Evaluating an arrangement across folds.
//! These tests cover workers, pooled summaries and the predictions frame.

use super::*;

// ---------------------------------------------------------------------------------------
// All folds of an arrangement
// ---------------------------------------------------------------------------------------

fn arrangement(data: &EvalLogs) -> Arrangement {
    Arrangement {
        name: "mixed-first".into(),
        rule: "test".into(),
        folds: mixed_first(data, 3),
        together: Vec::new(),
    }
}

#[test]
fn every_log_is_held_out_in_exactly_one_fold_and_workers_change_nothing() {
    let data = synthetic();
    let arrangements = [arrangement(&data)];
    let modes = [
        settings(),
        EvalSettings {
            baseline: BaselineSettings {
                buckets: 1_024,
                routing: RoutingMode::Keep,
                ..BaselineSettings::default()
            },
            ..settings()
        },
    ];
    let one = evaluate(&data, &arrangements, &modes, 1, &budget()).unwrap();
    let three = evaluate(&data, &arrangements, &modes, 3, &budget()).unwrap();
    assert_eq!(one.len(), 1);
    assert_eq!(one[0].modes.len(), 2);
    for (a, b) in one[0].modes.iter().zip(&three[0].modes) {
        assert_eq!(a.folds.len(), 3);
        for (x, y) in a.folds.iter().zip(&b.folds) {
            assert!(same(x, y), "the number of workers changed a result");
        }
        let mut times = vec![0_u32; data.len()];
        for fold in &a.folds {
            for row in &fold.held_rows {
                times[*row as usize] += 1;
            }
        }
        assert!(times.iter().all(|&count| count == 1));
    }
    // The two routing modes are different scorers.
    assert_ne!(
        one[0].modes[0].folds[0].by_penalty[0].ratios,
        one[0].modes[1].folds[0].by_penalty[0].ratios
    );
    assert!(matches!(
        evaluate(&data, &arrangements, &modes, 0, &budget()),
        Err(L2dError::InvalidInput { .. })
    ));
}

#[test]
fn the_summary_over_folds_states_each_way_of_pooling() {
    let data = synthetic();
    let arrangements = [arrangement(&data)];
    let modes = [settings()];
    let results = evaluate(&data, &arrangements, &modes, 2, &budget()).unwrap();
    let folds = &results[0].modes[0].folds;
    let summary = rule_summary(&data, folds, &modes[0], |fold| fold.default_penalty());

    // Per fold: the fold's own cross-endpoint figure.
    let per_fold: Vec<f64> = folds
        .iter()
        .map(|fold| {
            fold.default_penalty()
                .unwrap()
                .metrics
                .cross_endpoint
                .roc_auc
                .unwrap()
        })
        .collect();
    assert_eq!(
        summary.fold_roc_auc,
        per_fold.iter().map(|v| Some(*v)).collect::<Vec<_>>()
    );
    let spread = summary.roc_auc.unwrap();
    assert_eq!(spread.count, 3);
    close(spread.mean, per_fold.iter().sum::<f64>() / 3.0);
    close(spread.min, per_fold.iter().copied().fold(1.0, f64::min));
    assert_eq!(summary.penalties, vec![Some(1.0); 3]);

    // Pooled over all folds: the held-out logs of the six mixed endpoints, once each.
    assert_eq!(
        (summary.pooled.logs, summary.pooled.good, summary.pooled.bad),
        (300, 180, 120)
    );
    assert_eq!(summary.pooled_overall.logs as usize, data.len());
    // Per endpoint: each of the six, from the fold that held it out.
    assert_eq!(summary.per_endpoint.len(), 6);
    let endpoint_mean = summary
        .per_endpoint
        .values()
        .map(|block| block.roc_auc.unwrap())
        .sum::<f64>()
        / 6.0;
    close(summary.endpoint_roc_auc.unwrap().mean, endpoint_mean);
    assert_eq!(summary.endpoint_roc_auc.unwrap().count, 6);
    // Single-label groups: 10 bad-only with 2 logs each, 2 good-only with 1.
    assert_eq!(
        (
            summary.single_label.groups,
            summary.single_label.logs,
            summary.single_label.good,
            summary.single_label.bad
        ),
        (12, 22, 2, 20)
    );

    // The calibrated decisions of all folds: every held-out log is counted once, and the
    // parts add up to the whole.
    for chosen in [false, true] {
        let calibration = calibration_summary(folds, chosen);
        assert_eq!(calibration.folds, 3);
        assert!(calibration.refused.is_empty());
        let overall = &calibration.overall;
        assert_eq!(overall.logs, [180 + 2, 120 + 20], "good and bad logs");
        assert_eq!(overall.sets.iter().sum::<u64>(), data.len() as u64);
        assert_eq!(calibration.cross_endpoint.logs, [180, 120]);
        assert_eq!(calibration.single_label.logs, [2, 20]);
        assert_eq!(calibration.per_group.len(), 6);
        let per_fold: u64 = calibration
            .fold_overall
            .iter()
            .flatten()
            .map(|coverage| coverage.missed[0] + coverage.missed[1])
            .sum();
        assert_eq!(per_fold, overall.missed[0] + overall.missed[1]);
        let rate = overall.error_rate(0).unwrap();
        close(rate, overall.missed[0] as f64 / 182.0);
    }

    // The chosen penalty has a summary of its own.
    let chosen = rule_summary(&data, folds, &modes[0], |fold| fold.chosen());
    assert_eq!(chosen.fold_roc_auc.len(), 3);
    for (fold, penalty) in folds.iter().zip(&chosen.penalties) {
        assert_eq!(*penalty, Some(fold.inner.as_ref().unwrap().chosen));
    }
}

#[test]
fn the_predictions_frame_has_the_columns_of_the_design() {
    let data = synthetic();
    let arrangements = [arrangement(&data)];
    let modes = [settings()];
    let results = evaluate(&data, &arrangements, &modes, 2, &budget()).unwrap();
    let folds = &results[0].modes[0].folds;
    let frame = predictions_frame(&data, folds, |fold| fold.default_penalty()).unwrap();
    assert_eq!(frame.height(), data.len());
    let names: Vec<String> = frame
        .get_column_names()
        .iter()
        .map(|name| name.to_string())
        .collect();
    assert_eq!(
        names,
        [
            "text",
            "label",
            "group",
            "fold",
            "scorer",
            "ratio",
            "label_set"
        ]
    );
    let fold_column = frame.column("fold").unwrap().u32().unwrap();
    let per_fold: BTreeMap<u32, usize> =
        fold_column
            .into_no_null_iter()
            .fold(BTreeMap::new(), |mut counts, fold| {
                *counts.entry(fold).or_default() += 1;
                counts
            });
    assert_eq!(
        per_fold.values().copied().collect::<Vec<_>>(),
        folds
            .iter()
            .map(|fold| fold.held_rows.len())
            .collect::<Vec<_>>()
    );
    assert_eq!(frame.column("ratio").unwrap().null_count(), 0);
    assert_eq!(frame.column("label_set").unwrap().null_count(), 0);
}
