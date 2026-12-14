//! JSON for one fold's fits, metrics and calibration.
//! Held-out group membership is reported alongside the scores.

use super::{number, short};
use crate::evaluate::{
    Block, BudgetFigures, CalibrationResult, Coverage, FitNote, FoldResult, HeldMetrics,
    InnerChoice, SingleLabel,
};
use crate::metrics::Spread;
use serde_json::{Map, Value, json};
use std::collections::BTreeSet;

pub(super) fn spread_json(spread: &Option<Spread>) -> Value {
    match spread {
        Some(spread) => json!({
            "count": spread.count,
            "mean": spread.mean,
            "min": spread.min,
            "max": spread.max,
            "sd": spread.sd,
        }),
        None => Value::Null,
    }
}

pub(super) fn block_json(block: &Block) -> Value {
    json!({
        "logs": block.logs,
        "good": block.good,
        "bad": block.bad,
        "roc_auc": number(block.roc_auc),
        "average_precision": number(block.average_precision),
    })
}

pub(super) fn blocks_json<'b>(blocks: impl Iterator<Item = (&'b String, &'b Block)>) -> Value {
    Value::Object(
        blocks
            .map(|(group, block)| (group.clone(), block_json(block)))
            .collect::<Map<String, Value>>(),
    )
}

pub(super) fn single_json(single: &SingleLabel) -> Value {
    json!({
        "groups": single.groups,
        "logs": single.logs,
        "good": single.good,
        "bad": single.bad,
    })
}

fn budget_json(figures: &BudgetFigures) -> Value {
    json!({
        "name": figures.name,
        "budget_logs": figures.budget,
        "recall": number(figures.recall),
        "cross_endpoint_recall": number(figures.cross_endpoint_recall),
        "single_label_share": number(figures.single_label_share),
        "single_label_bad_share": number(figures.single_label_bad_share),
        "single_label_good_share": number(figures.single_label_good_share),
    })
}

fn metrics_json(metrics: &HeldMetrics) -> Value {
    json!({
        "overall": block_json(&metrics.overall),
        "cross_endpoint": block_json(&metrics.cross_endpoint),
        "per_endpoint": blocks_json(metrics.per_endpoint.iter()),
        "single_label": single_json(&metrics.single_label),
        "budgets": metrics.budgets.iter().map(budget_json).collect::<Vec<_>>(),
    })
}

fn fit_json(fit: &FitNote) -> Value {
    json!({
        "penalty": fit.penalty,
        "rows": fit.rows,
        "good": fit.good,
        "bad": fit.bad,
        "iterations": fit.iterations,
        "termination": fit.termination,
        "gradient_converged": fit.gradient_converged,
        "rows_without_features": fit.no_feature_rows,
        "estimated_bytes": fit.estimated_bytes,
    })
}

fn label_json(coverage: &Coverage, label: usize) -> Value {
    json!({
        "logs": coverage.logs[label],
        "missed": coverage.missed[label],
        "achieved_error_rate": number(coverage.error_rate(label)),
    })
}

pub(super) fn coverage_json(coverage: &Coverage) -> Value {
    let logs = coverage.logs[0] + coverage.logs[1];
    let share = |count: u64| number((logs > 0).then(|| count as f64 / logs as f64));
    json!({
        "good": label_json(coverage, 0),
        "bad": label_json(coverage, 1),
        "label_set_share": {
            "good": share(coverage.sets[0]),
            "bad": share(coverage.sets[1]),
            "both": share(coverage.sets[2]),
            "neither": share(coverage.sets[3]),
        },
    })
}

/// The members of `groups` that hold both labels in the whole dataset.
pub(super) fn both_labels(groups: &BTreeSet<String>, mixed: &BTreeSet<String>) -> Vec<String> {
    groups.intersection(mixed).cloned().collect()
}

fn inner_json(inner: &InnerChoice, mixed: &BTreeSet<String>) -> Value {
    json!({
        "folds": inner.folds.iter().map(|fold| json!({
            "groups": fold.len(),
            "groups_with_both_labels": both_labels(fold, mixed),
        })).collect::<Vec<_>>(),
        "scores": inner.scores.iter().map(|score| json!({
            "penalty": score.penalty,
            "log_loss": score.log_loss,
            "roc_auc": number(score.roc_auc),
            "fits": score.fits.iter().map(fit_json).collect::<Vec<_>>(),
        })).collect::<Vec<_>>(),
        "chosen": inner.chosen,
        "chosen_by_roc_auc": number(inner.chosen_by_roc_auc),
    })
}

fn calibration_json(calibration: &CalibrationResult, mixed: &BTreeSet<String>) -> Value {
    let mut value = coverage_json(&calibration.overall);
    let object = value.as_object_mut().expect("a coverage is an object");
    object.insert("penalty".into(), json!(calibration.penalty));
    object.insert("fit".into(), fit_json(&calibration.fit));
    object.insert(
        "calibration_groups".into(),
        json!(calibration.calibration_groups.len()),
    );
    object.insert(
        "calibration_groups_with_both_labels".into(),
        json!(both_labels(&calibration.calibration_groups, mixed)),
    );
    object.insert(
        "calibration_logs".into(),
        json!({ "good": calibration.calibration_logs[0], "bad": calibration.calibration_logs[1] }),
    );
    object.insert("lists".into(), json!(calibration.lists));
    object.insert(
        "smallest_supported_error_rate".into(),
        calibration.smallest_supported.map_or(Value::Null, short),
    );
    object.insert("refused".into(), json!(calibration.refused));
    object.insert(
        "cross_endpoint".into(),
        coverage_json(&calibration.cross_endpoint),
    );
    object.insert(
        "single_label".into(),
        coverage_json(&calibration.single_label),
    );
    object.insert(
        "per_group".into(),
        Value::Object(
            calibration
                .per_group
                .iter()
                .map(|(group, coverage)| (group.clone(), coverage_json(coverage)))
                .collect(),
        ),
    );
    value
}

pub(super) fn fold_json(index: usize, fold: &FoldResult, mixed: &BTreeSet<String>) -> Value {
    json!({
        "fold": index,
        "fitting_logs": fold.fitting_logs,
        "held_out_logs": fold.held_rows.len(),
        "inner": fold.inner.as_ref().map_or(Value::Null, |inner| inner_json(inner, mixed)),
        "by_penalty": fold.by_penalty.iter().map(|result| {
            let mut value = metrics_json(&result.metrics);
            let object = value.as_object_mut().expect("metrics are an object");
            object.insert("penalty".into(), json!(result.penalty));
            object.insert("fit".into(), fit_json(&result.fit));
            value
        }).collect::<Vec<_>>(),
        "calibration": fold.calibration.iter()
            .map(|calibration| calibration_json(calibration, mixed)).collect::<Vec<_>>(),
    })
}
