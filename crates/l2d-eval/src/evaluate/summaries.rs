//! Quality and calibration summaries across folds.
//! The predictions frame retains the individual held-out results.

use super::held_metrics::block;
use super::{
    BudgetFigures, BudgetSummary, CalibrationSummary, EvalLogs, EvalSettings, FoldResult,
    PenaltyResult, RuleSummary, SingleLabel,
};
use crate::metrics::spread;
use l2d_core::L2dError;
use l2d_core::polars::prelude::{Column, DataFrame};
use l2d_decide::ScorerKind;
use std::collections::BTreeMap;

fn defined(values: &[Option<f64>]) -> Vec<f64> {
    values.iter().flatten().copied().collect()
}

/// The figures of one penalty rule over `folds`, the folds of an arrangement in one
/// mode. `pick` names the result of a fold the rule uses: `FoldResult::default_penalty`,
/// `FoldResult::chosen`, or a fixed penalty of the grid.
///
/// Three ways of pooling are stated side by side, because the choice matters:
///
/// - per fold (`fold_roc_auc`, with `roc_auc` as its mean and spread over the folds):
///   the ROC AUC over the fold's held-out logs of group keys with both labels. Its mean
///   is the gate figure of task 1.12 and the figure of the science gate.
/// - per endpoint (`per_endpoint`, `endpoint_roc_auc`): each group key with both labels
///   on its own; the mean counts every endpoint once, whatever its size.
/// - pooled over the folds (`pooled`): the held-out logs of all folds as one ranking.
///   Their ratios come from different fits, so a shift of the ratios between folds
///   counts against this figure.
pub fn rule_summary<'a>(
    data: &EvalLogs,
    folds: &'a [FoldResult],
    settings: &EvalSettings,
    pick: impl Fn(&'a FoldResult) -> Option<&'a PenaltyResult>,
) -> RuleSummary {
    let mixed = data.mixed_groups();
    let picked: Vec<Option<&PenaltyResult>> = folds.iter().map(pick).collect();
    let of = |figure: &dyn Fn(&PenaltyResult) -> Option<f64>| -> Vec<Option<f64>> {
        picked
            .iter()
            .map(|result| result.and_then(figure))
            .collect()
    };
    let fold_roc_auc = of(&|result| result.metrics.cross_endpoint.roc_auc);
    let fold_average_precision = of(&|result| result.metrics.cross_endpoint.average_precision);
    let fold_overall_roc_auc = of(&|result| result.metrics.overall.roc_auc);

    // All folds as one ranking.
    let (mut bad, mut ratios, mut cross) = (Vec::new(), Vec::new(), Vec::new());
    let mut per_endpoint = BTreeMap::new();
    let mut single_label = SingleLabel::default();
    for (fold, result) in folds.iter().zip(&picked) {
        let Some(result) = result else { continue };
        for (&row, &ratio) in fold.held_rows.iter().zip(&result.ratios) {
            if mixed.contains(&data.groups[row as usize]) {
                cross.push(bad.len());
            }
            bad.push(data.bad[row as usize]);
            ratios.push(ratio);
        }
        for (group, block) in &result.metrics.per_endpoint {
            per_endpoint
                .entry(group.clone())
                .or_insert_with(|| block.clone());
        }
        single_label.groups += result.metrics.single_label.groups;
        single_label.logs += result.metrics.single_label.logs;
        single_label.good += result.metrics.single_label.good;
        single_label.bad += result.metrics.single_label.bad;
    }
    let all: Vec<usize> = (0..bad.len()).collect();
    let endpoint_areas = |large: bool| -> Vec<f64> {
        per_endpoint
            .values()
            .filter(|block| {
                !large
                    || (block.good >= settings.small_endpoint
                        && block.bad >= settings.small_endpoint)
            })
            .filter_map(|block| block.roc_auc)
            .collect()
    };

    let budgets = (0..2)
        .map(|index| {
            let figures: Vec<&BudgetFigures> = picked
                .iter()
                .flatten()
                .map(|result| &result.metrics.budgets[index])
                .collect();
            // The share of the single-label logs of all folds: each fold's share
            // weighted by its number of such logs.
            let weighted = |share: &dyn Fn(&BudgetFigures) -> Option<f64>,
                            count: &dyn Fn(&SingleLabel) -> u64| {
                let (mut inside, mut logs) = (0.0_f64, 0_u64);
                for result in picked.iter().flatten() {
                    let count = count(&result.metrics.single_label);
                    if let Some(share) = share(&result.metrics.budgets[index]) {
                        inside += share * count as f64;
                        logs += count;
                    }
                }
                (logs > 0).then(|| inside / logs as f64)
            };
            let recalls: Vec<Option<f64>> = figures.iter().map(|figures| figures.recall).collect();
            BudgetSummary {
                name: figures
                    .first()
                    .map_or_else(String::new, |figures| figures.name.clone()),
                fold_budget: figures.iter().map(|figures| figures.budget).collect(),
                recall: spread(&defined(&recalls)),
                single_label_share: weighted(&|f| f.single_label_share, &|s| s.logs),
                single_label_bad_share: weighted(&|f| f.single_label_bad_share, &|s| s.bad),
                single_label_good_share: weighted(&|f| f.single_label_good_share, &|s| s.good),
            }
        })
        .collect();

    RuleSummary {
        penalties: picked
            .iter()
            .map(|result| result.map(|result| result.penalty))
            .collect(),
        roc_auc: spread(&defined(&fold_roc_auc)),
        average_precision: spread(&defined(&fold_average_precision)),
        overall_roc_auc: spread(&defined(&fold_overall_roc_auc)),
        fold_roc_auc,
        fold_average_precision,
        fold_overall_roc_auc,
        pooled: block(&bad, &ratios, &cross),
        pooled_overall: block(&bad, &ratios, &all),
        endpoint_roc_auc: spread(&endpoint_areas(false)),
        large_endpoint_roc_auc: spread(&endpoint_areas(true)),
        per_endpoint,
        single_label,
        budgets,
    }
}

/// The calibrated decisions over `folds`: of the calibration at the default penalty, or
/// with `chosen` of the one at the penalty chosen inside each fold (requirement 11.8).
pub fn calibration_summary(folds: &[FoldResult], chosen: bool) -> CalibrationSummary {
    let mut summary = CalibrationSummary::default();
    for (index, fold) in folds.iter().enumerate() {
        let penalty = match (&fold.inner, chosen) {
            (Some(inner), true) => inner.chosen,
            _ => fold.default,
        };
        let Some(calibration) = fold
            .calibration
            .iter()
            .find(|calibration| calibration.penalty == penalty)
        else {
            continue;
        };
        summary
            .fold_calibration_logs
            .push(calibration.calibration_logs);
        summary.fold_lists.push(calibration.lists);
        if let Some(reason) = &calibration.refused {
            summary.refused.push((index, reason.clone()));
            summary.fold_overall.push(None);
            continue;
        }
        summary.folds += 1;
        summary.overall.merge(&calibration.overall);
        summary.cross_endpoint.merge(&calibration.cross_endpoint);
        summary.single_label.merge(&calibration.single_label);
        for (group, coverage) in &calibration.per_group {
            summary
                .per_group
                .entry(group.clone())
                .or_default()
                .merge(coverage);
        }
        summary.fold_overall.push(Some(calibration.overall.clone()));
    }
    summary
}

/// The predictions frame of the design's "Data frames": one row per held-out log of
/// every fold, fold after fold, with the columns `text`, `label`, `group` (null for a
/// log without a group key), `fold` UInt32, `scorer`, `ratio` Float32 and `label_set`.
///
/// `pick` names the result of each fold, as for [`rule_summary`]; a fold without one is
/// left out. `label_set` is the set the fold's calibration at that penalty gave the log
/// and null where there is none; it was decided on the ratio of the scorer that was
/// calibrated, which is not the scorer of the `ratio` column (see the module
/// documentation).
pub fn predictions_frame<'a>(
    data: &EvalLogs,
    folds: &'a [FoldResult],
    pick: impl Fn(&'a FoldResult) -> Option<&'a PenaltyResult>,
) -> Result<DataFrame, L2dError> {
    let (mut text, mut label, mut group) = (Vec::new(), Vec::new(), Vec::new());
    let (mut number, mut ratio, mut label_set) = (Vec::new(), Vec::new(), Vec::new());
    for (index, fold) in folds.iter().enumerate() {
        let Some(result) = pick(fold) else { continue };
        let sets = fold
            .calibration
            .iter()
            .find(|calibration| calibration.penalty == result.penalty)
            .filter(|calibration| calibration.label_sets.len() == fold.held_rows.len());
        for (place, (&row, &value)) in fold.held_rows.iter().zip(&result.ratios).enumerate() {
            let record = &data.records[row as usize];
            text.push(record.text.as_str());
            label.push(record.label.as_str());
            group.push(record.group.as_deref());
            number.push(index as u32);
            ratio.push(value);
            label_set.push(sets.map(|calibration| calibration.label_sets[place].as_str()));
        }
    }
    let rows = text.len();
    DataFrame::new(vec![
        Column::new("text".into(), text),
        Column::new("label".into(), label),
        Column::new("group".into(), group),
        Column::new("fold".into(), number),
        Column::new("scorer".into(), vec![ScorerKind::Baseline.as_str(); rows]),
        Column::new("ratio".into(), ratio),
        Column::new("label_set".into(), label_set),
    ])
    .map_err(|error| L2dError::Runtime {
        detail: format!("building the predictions frame failed: {error}"),
    })
}
