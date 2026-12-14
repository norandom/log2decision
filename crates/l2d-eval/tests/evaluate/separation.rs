//! Separation of fitting and held-out data.
//! These tests also cover repeatability and refusal of invalid settings or budgets.

use super::*;

/// `records` with the label of every log of `groups` flipped.
fn with_flipped_labels(records: &[LogRecord], groups: &BTreeSet<String>) -> Vec<LogRecord> {
    records
        .iter()
        .map(|record| {
            let mut record = record.clone();
            if groups.contains(record.group.as_ref().unwrap()) {
                record.label = match record.label {
                    Label::Good => Label::Bad,
                    Label::Bad => Label::Good,
                    Label::Unknown => Label::Unknown,
                };
            }
            record
        })
        .collect()
}

#[test]
fn the_labels_of_the_held_out_side_reach_nothing_but_the_metrics() {
    let records = synthetic_records();
    let data = EvalLogs::new(&LogsFrame::from_records(&records).unwrap());
    let folds = mixed_first(&data, 3);
    let settings = settings();
    let held_out = folds.mask(2, data.groups());
    let result = evaluate_fold(&data, &held_out, &[], &settings, &mut budget()).unwrap();

    let flipped = with_flipped_labels(&records, folds.held_out(2));
    let flipped = EvalLogs::new(&LogsFrame::from_records(&flipped).unwrap());
    assert_eq!(flipped.groups(), data.groups());
    let other = evaluate_fold(&flipped, &held_out, &[], &settings, &mut budget()).unwrap();

    // The choice of the penalty, every fit, every ratio and every label set are the
    // same, bit for bit.
    assert_eq!(result.inner, other.inner);
    assert_eq!(result.by_penalty.len(), other.by_penalty.len());
    for (a, b) in result.by_penalty.iter().zip(&other.by_penalty) {
        assert_eq!(a.fit, b.fit);
        assert_eq!(
            a.ratios.iter().map(|r| r.to_bits()).collect::<Vec<_>>(),
            b.ratios.iter().map(|r| r.to_bits()).collect::<Vec<_>>()
        );
        // Only the metrics read the labels: with every label flipped the ROC AUC is
        // mirrored.
        close(
            a.metrics.overall.roc_auc.unwrap() + b.metrics.overall.roc_auc.unwrap(),
            1.0,
        );
        assert_ne!(a.metrics, b.metrics);
    }
    for (a, b) in result.calibration.iter().zip(&other.calibration) {
        assert_eq!(a.fit, b.fit);
        assert_eq!(a.label_sets, b.label_sets);
        assert_eq!(a.calibration_logs, b.calibration_logs);
        assert_eq!(a.overall.sets, b.overall.sets);
    }
}

#[test]
fn the_texts_of_the_held_out_side_reach_no_fit_and_no_choice() {
    let records = synthetic_records();
    let data = EvalLogs::new(&LogsFrame::from_records(&records).unwrap());
    let folds = mixed_first(&data, 3);
    let settings = settings();
    let held_out = folds.mask(0, data.groups());
    let result = evaluate_fold(&data, &held_out, &[], &settings, &mut budget()).unwrap();

    // Other texts on the held-out side, same groups and labels.
    let changed: Vec<LogRecord> = records
        .iter()
        .map(|record| {
            let mut record = record.clone();
            if folds.held_out(0).contains(record.group.as_ref().unwrap()) {
                record.text = format!("{}&extra=zzzzzz{}", record.text, record.first_position);
            }
            record
        })
        .collect();
    let changed = EvalLogs::new(&LogsFrame::from_records(&changed).unwrap());
    let other = evaluate_fold(&changed, &held_out, &[], &settings, &mut budget()).unwrap();

    assert_eq!(result.inner, other.inner);
    for (a, b) in result.by_penalty.iter().zip(&other.by_penalty) {
        assert_eq!(a.fit, b.fit, "the fit saw the fitting side only");
    }
    for (a, b) in result.calibration.iter().zip(&other.calibration) {
        assert_eq!(a.fit, b.fit);
        assert_eq!(a.calibration_logs, b.calibration_logs);
    }
    assert_ne!(
        result.by_penalty[0].ratios, other.by_penalty[0].ratios,
        "the held-out texts did change"
    );
}

#[test]
fn a_held_out_log_whose_text_was_fitted_on_stops_the_evaluation() {
    // The same text under two group keys: one copy is fitted on, the other held out.
    let mut records = synthetic_records();
    let data = EvalLogs::new(&LogsFrame::from_records(&records).unwrap());
    let folds = mixed_first(&data, 3);
    let held_group = folds.held_out(0).iter().next().unwrap().clone();
    let fitted = records
        .iter()
        .find(|record| !folds.held_out(0).contains(record.group.as_ref().unwrap()))
        .unwrap()
        .clone();
    records.push(LogRecord {
        group: Some(held_group),
        first_position: 9_999,
        ..fitted
    });
    let data = EvalLogs::new(&LogsFrame::from_records(&records).unwrap());
    let held_out = folds.mask(0, data.groups());
    match evaluate_fold(&data, &held_out, &[], &settings(), &mut budget()) {
        Err(L2dError::Runtime { detail }) => {
            assert!(detail.contains("fitted on"), "{detail}")
        }
        other => panic!("expected a refusal, got {:?}", other.map(|_| "a result")),
    }
}

#[test]
fn a_fold_repeats_bit_for_bit() {
    let data = synthetic();
    let folds = mixed_first(&data, 3);
    let held_out = folds.mask(1, data.groups());
    let a = evaluate_fold(&data, &held_out, &[], &settings(), &mut budget()).unwrap();
    let b = evaluate_fold(&data, &held_out, &[], &settings(), &mut budget()).unwrap();
    assert!(same(&a, &b));
}

#[test]
fn without_inner_folds_nothing_is_chosen_and_nothing_is_calibrated() {
    let data = synthetic();
    let folds = mixed_first(&data, 3);
    let settings = EvalSettings {
        inner_folds: 0,
        penalties: vec![1.0],
        ..settings()
    };
    let held_out = folds.mask(1, data.groups());
    let result = evaluate_fold(&data, &held_out, &[], &settings, &mut budget()).unwrap();
    assert_eq!(result.inner, None);
    assert!(result.calibration.is_empty());
    assert!(result.chosen().is_none());
    assert_eq!(result.by_penalty.len(), 1);
}

#[test]
fn groups_that_stay_together_share_an_inner_fold() {
    let data = synthetic();
    let together = vec![vec![
        "/tienda/e1.jsp".to_string(),
        "/tienda/e4.jsp".to_string(),
    ]];
    let all = units(data.groups(), &together).unwrap();
    let folds = Folds::dealt(&all, 3, &data.mixed_groups()).unwrap();
    assert_eq!(
        folds.fold_of("/tienda/e1.jsp"),
        folds.fold_of("/tienda/e4.jsp")
    );
    let twin_fold = folds.fold_of("/tienda/e1.jsp").unwrap();
    let other = (twin_fold + 1) % 3;
    let settings = EvalSettings {
        inner_folds: 3,
        ..settings()
    };
    let held_out = folds.mask(other, data.groups());
    let result = evaluate_fold(&data, &held_out, &together, &settings, &mut budget()).unwrap();
    let inner = result.inner.unwrap();
    let holding = |group: &str| inner.folds.iter().position(|fold| fold.contains(group));
    assert!(holding("/tienda/e1.jsp").is_some());
    assert_eq!(holding("/tienda/e1.jsp"), holding("/tienda/e4.jsp"));
}

#[test]
fn settings_that_make_no_sense_are_refused() {
    let data = synthetic();
    let folds = mixed_first(&data, 3);
    let held_out = folds.mask(0, data.groups());
    let invalid = |settings: EvalSettings, mask: &[bool]| {
        matches!(
            evaluate_fold(&data, mask, &[], &settings, &mut budget()),
            Err(L2dError::InvalidInput { .. })
        )
    };
    // The default penalty is not in the grid.
    assert!(invalid(
        EvalSettings {
            penalties: vec![0.1, 10.0],
            ..settings()
        },
        &held_out
    ));
    assert!(invalid(
        EvalSettings {
            penalties: vec![1.0, 1.0],
            ..settings()
        },
        &held_out
    ));
    assert!(invalid(
        EvalSettings {
            inner_folds: 1,
            ..settings()
        },
        &held_out
    ));
    assert!(invalid(
        EvalSettings {
            budget_share: 1.5,
            ..settings()
        },
        &held_out
    ));
    // Nothing held out, everything held out, a mask of another length.
    assert!(invalid(settings(), &vec![false; data.len()]));
    assert!(invalid(settings(), &vec![true; data.len()]));
    assert!(invalid(settings(), &held_out[1..]));
}

#[test]
fn a_fit_that_does_not_fit_the_memory_limit_is_refused_before_it_runs() {
    let data = synthetic();
    let folds = mixed_first(&data, 3);
    let held_out = folds.mask(0, data.groups());
    // 33 MiB: 1 MiB beside what the tool keeps for itself. A fit with 65,536 buckets
    // needs about 25 MiB for the solver alone.
    let settings = EvalSettings {
        baseline: BaselineSettings {
            routing: RoutingMode::Strip,
            ..BaselineSettings::default()
        },
        ..settings()
    };
    let mut small = budget_with_limit(Some(33 * 1024 * 1024));
    match evaluate_fold(&data, &held_out, &[], &settings, &mut small) {
        Err(L2dError::Refused { reason }) => assert!(reason.contains("memory"), "{reason}"),
        other => panic!("expected a refusal, got {:?}", other.map(|_| "a result")),
    }
    assert_eq!(small.held_bytes(), 0, "the budget is given back as it was");
}
