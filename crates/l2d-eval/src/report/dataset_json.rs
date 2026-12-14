//! Dataset, settings and definitions for the JSON report.
//! The report collects the results for each arrangement and routing mode.

use super::fold_json::{
    block_json, blocks_json, both_labels, coverage_json, fold_json, single_json, spread_json,
};
use super::{Report, number, routing_name, rules, short};
use crate::evaluate::{CalibrationSummary, EvalSettings, GATE_ROC_AUC, RuleSummary};
use serde_json::{Value, json};

fn calibration_summary_json(summary: &CalibrationSummary, error_rate: f32) -> Value {
    let mut value = coverage_json(&summary.overall);
    let object = value.as_object_mut().expect("a coverage is an object");
    object.insert("chosen_error_rate".into(), short(error_rate));
    object.insert("folds".into(), json!(summary.folds));
    object.insert(
        "refused".into(),
        json!(
            summary
                .refused
                .iter()
                .map(|(fold, reason)| json!({ "fold": fold, "reason": reason }))
                .collect::<Vec<_>>()
        ),
    );
    object.insert(
        "cross_endpoint".into(),
        coverage_json(&summary.cross_endpoint),
    );
    object.insert("single_label".into(), coverage_json(&summary.single_label));
    object.insert(
        "per_group".into(),
        Value::Object(
            summary
                .per_group
                .iter()
                .map(|(group, coverage)| (group.clone(), coverage_json(coverage)))
                .collect(),
        ),
    );
    object.insert(
        "per_fold".into(),
        json!(
            summary
                .fold_overall
                .iter()
                .map(|coverage| coverage.as_ref().map_or(Value::Null, coverage_json))
                .collect::<Vec<_>>()
        ),
    );
    object.insert(
        "per_fold_calibration_logs".into(),
        json!(
            summary
                .fold_calibration_logs
                .iter()
                .map(|logs| json!({ "good": logs[0], "bad": logs[1] }))
                .collect::<Vec<_>>()
        ),
    );
    object.insert("per_fold_lists".into(), json!(summary.fold_lists));
    value
}

/// Whether the mean over the folds of the cross-endpoint ROC AUC reaches the gate.
fn gate_json(summary: &RuleSummary) -> Value {
    match &summary.roc_auc {
        Some(spread) => json!({
            "figure": "mean over the folds of the cross-endpoint ROC AUC",
            "threshold": GATE_ROC_AUC,
            "value": spread.mean,
            "passed": spread.mean >= GATE_ROC_AUC,
            "lowest_fold": spread.min,
            "folds_below_threshold": summary.fold_roc_auc.iter().flatten()
                .filter(|area| **area < GATE_ROC_AUC).count(),
        }),
        None => Value::Null,
    }
}

fn rule_json(summary: &RuleSummary, calibration: Option<(&CalibrationSummary, f32)>) -> Value {
    json!({
        "penalties": summary.penalties.iter().map(|penalty| number(*penalty)).collect::<Vec<_>>(),
        "cross_endpoint": {
            "per_fold_roc_auc": summary.fold_roc_auc.iter().map(|v| number(*v)).collect::<Vec<_>>(),
            "per_fold_average_precision":
                summary.fold_average_precision.iter().map(|v| number(*v)).collect::<Vec<_>>(),
            "roc_auc": spread_json(&summary.roc_auc),
            "average_precision": spread_json(&summary.average_precision),
            "pooled_over_folds": block_json(&summary.pooled),
            "per_endpoint": blocks_json(summary.per_endpoint.iter()),
            "endpoint_roc_auc": spread_json(&summary.endpoint_roc_auc),
            "large_endpoint_roc_auc": spread_json(&summary.large_endpoint_roc_auc),
        },
        "overall": {
            "per_fold_roc_auc":
                summary.fold_overall_roc_auc.iter().map(|v| number(*v)).collect::<Vec<_>>(),
            "roc_auc": spread_json(&summary.overall_roc_auc),
            "pooled_over_folds": block_json(&summary.pooled_overall),
        },
        "single_label": single_json(&summary.single_label),
        "budgets": summary.budgets.iter().map(|budget| json!({
            "name": budget.name,
            "per_fold_budget_logs": budget.fold_budget,
            "recall": spread_json(&budget.recall),
            "single_label_share": number(budget.single_label_share),
            "single_label_bad_share": number(budget.single_label_bad_share),
            "single_label_good_share": number(budget.single_label_good_share),
        })).collect::<Vec<_>>(),
        "calibration": calibration.map_or(Value::Null, |(summary, error_rate)| {
            calibration_summary_json(summary, error_rate)
        }),
        "gate": gate_json(summary),
    })
}

fn settings_json(settings: &EvalSettings) -> Value {
    json!({
        "routing": routing_name(settings.baseline.routing),
        "buckets": settings.baseline.buckets,
        "ngram_max": settings.baseline.ngram_max,
        "max_iter": settings.baseline.max_iter,
        "tolerance": settings.baseline.tolerance,
        "default_penalty": settings.baseline.l2,
        "penalties": settings.penalties,
        "inner_folds": settings.inner_folds,
        "penalty_choice": if settings.inner_folds >= 2 {
            "smallest mean log loss over the inner held-out logs of the fitting side"
        } else {
            "none"
        },
        "error_rate": short(settings.error_rate),
        "calibration_min_per_group": settings.calibration.min_per_group,
        "budget_share": settings.budget_share,
        "small_endpoint_logs_per_label": settings.small_endpoint,
    })
}

fn dataset_json(report: &Report) -> Value {
    let data = report.data;
    let summary = &report.dataset.summary;
    let mixed = data.mixed_groups();
    let counts = data.group_counts();
    let bad = data.bad().iter().filter(|bad| **bad).count();
    let single = counts.iter().filter(|(group, _)| !mixed.contains(*group));
    let (mut good_only, mut bad_only, mut single_good, mut single_bad) =
        (0_u64, 0_u64, 0_u64, 0_u64);
    for (_, (good, bad)) in single {
        if *bad == 0 {
            good_only += 1;
        } else {
            bad_only += 1;
        }
        single_good += good;
        single_bad += bad;
    }
    json!({
        "name": report.dataset.name,
        "path": summary.source_path.display().to_string(),
        "sha256": summary.content_sha256,
        "records": summary.records,
        "distinct_texts": summary.distinct_texts,
        "skipped_records": summary.skipped.len(),
        "evaluated_logs": data.len(),
        "good": data.len() - bad,
        "bad": bad,
        "unlabelled_left_out": data.unknown_left_out(),
        "group_keys": counts.len(),
        "groups_with_both_labels": Value::Object(
            counts.iter().filter(|(group, _)| mixed.contains(*group))
                .map(|(group, (good, bad))| (group.clone(), json!({ "good": good, "bad": bad })))
                .collect(),
        ),
        "single_label_groups": {
            "groups": good_only + bad_only,
            "good_only_groups": good_only,
            "bad_only_groups": bad_only,
            "logs": single_good + single_bad,
            "good": single_good,
            "bad": single_bad,
        },
    })
}

fn definitions() -> Value {
    json!({
        "logs": "distinct texts; every figure counts a text once, whatever its occurrences",
        "ratio": "the baseline scorer's bad/good ratio, higher is more likely bad",
        "cross_endpoint": "the held-out logs of the group keys that hold both labels in the \
            whole dataset",
        "per_fold": "the ROC AUC and average precision over one fold's held-out cross-endpoint \
            logs, pooled; the mean over the folds is the gate figure",
        "per_endpoint": "one group key with both labels, from the fold that held it out; the \
            mean counts each endpoint once",
        "pooled_over_folds": "the held-out logs of all folds as one ranking; their ratios come \
            from different fits",
        "overall": "all held-out logs, single-label groups included",
        "single_label": "the logs of group keys that hold one label; never in a cross-endpoint \
            figure",
        "budgets": "the held-out side of a fold ranked by ratio as a whole; share: the \
            configured share of its logs, rounded down; bad_count: as many logs as it holds \
            bad logs; a tie at the budget is shared between the tied logs",
        "default": "the default L2 penalty of the baseline scorer",
        "chosen_inside_fold": "the penalty of the grid with the smallest mean log loss over \
            inner folds of the fitting side; the held-out side plays no part",
        "chosen_by_inner_roc_auc": "the penalty of the grid with the highest mean ROC AUC over \
            the inner folds of the fitting side; a second rule in which the held-out side plays \
            no part, reported beside the first; it has no calibration of its own",
        "sensitivity": "every penalty of the grid on the held-out side; not a setting, because \
            picking from it uses held-out labels",
        "calibration": "the calibration logs are the first inner fold of the fitting side; the \
            calibrated scorer was fitted on the fitting side less those logs and judges the \
            held-out logs; achieved_error_rate is the share of the logs of a label whose label \
            set does not hold it",
        "spread": "count, mean, min, max and sample standard deviation (divisor count - 1) \
            over the folds or endpoints where the figure is defined",
    })
}

/// The report as JSON: the same value, and the same text when printed, for the same
/// results.
pub fn report_json(report: &Report) -> Value {
    let data = report.data;
    let mixed = data.mixed_groups();
    let arrangements: Vec<Value> = report
        .arrangements
        .iter()
        .zip(report.results)
        .map(|(plan, result)| {
            let folds: Vec<Value> = (0..plan.folds.len())
                .map(|fold| {
                    let held = plan.folds.held_out(fold);
                    let mask = plan.folds.mask(fold, data.groups());
                    let logs = mask.iter().filter(|held| **held).count();
                    let bad = mask
                        .iter()
                        .zip(data.bad())
                        .filter(|(held, bad)| **held && **bad)
                        .count();
                    json!({
                        "fold": fold,
                        "held_out_groups": held,
                        "held_out_group_count": held.len(),
                        "held_out_groups_with_both_labels": both_labels(held, &mixed),
                        "held_out_sha256": plan.folds.membership_sha256(fold),
                        "held_out_logs": logs,
                        "held_out_good": logs - bad,
                        "held_out_bad": bad,
                    })
                })
                .collect();
            let modes: Vec<Value> = report
                .modes
                .iter()
                .zip(&result.modes)
                .map(|(settings, mode)| {
                    let rules = rules(data, &mode.folds, settings);
                    let with_choice = settings.inner_folds >= 2;
                    json!({
                        "settings": settings_json(settings),
                        "folds": mode.folds.iter().enumerate()
                            .map(|(index, fold)| fold_json(index, fold, &mixed))
                            .collect::<Vec<_>>(),
                        "summary": {
                            "default": rule_json(
                                &rules.default,
                                with_choice.then_some((&rules.default_calibration, settings.error_rate)),
                            ),
                            "chosen_inside_fold": rules.chosen.as_ref().map_or(
                                Value::Null,
                                |(summary, calibration)| {
                                    rule_json(summary, Some((calibration, settings.error_rate)))
                                },
                            ),
                            "chosen_by_inner_roc_auc": rules.by_roc_auc.as_ref()
                                .map_or(Value::Null, |summary| rule_json(summary, None)),
                            "sensitivity": rules.sensitivity.iter().map(|(penalty, summary)| {
                                let mut value = rule_json(summary, None);
                                value.as_object_mut().expect("a rule is an object")
                                    .insert("penalty".into(), json!(penalty));
                                value
                            }).collect::<Vec<_>>(),
                        },
                    })
                })
                .collect();
            json!({
                "name": plan.name,
                "rule": plan.rule,
                "kept_together": plan.together,
                "folds": folds,
                "modes": modes,
            })
        })
        .collect();
    json!({
        "task": report.task,
        "date": report.date,
        "dataset": dataset_json(report),
        "definitions": definitions(),
        "gate_threshold": GATE_ROC_AUC,
        "notes": report.notes,
        "arrangements": arrangements,
    })
}
