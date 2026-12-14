//! Markdown tables for an evaluation report.
//! The tables present the dataset, settings, fold metrics and calibration.

use super::fold_json::both_labels;
use super::{Report, routing_name, rules};
use crate::evaluate::{Block, Coverage, GATE_ROC_AUC, RuleSummary};
use crate::metrics::Spread;
use std::fmt::Write as _;

fn figure(value: Option<f64>) -> String {
    value.map_or_else(|| "n/a".to_string(), |value| format!("{value:.4}"))
}

fn percent(value: Option<f64>) -> String {
    value.map_or_else(
        || "n/a".to_string(),
        |value| format!("{:.1} %", 100.0 * value),
    )
}

fn spread_cells(spread: &Option<Spread>) -> String {
    match spread {
        Some(spread) => format!(
            "{:.4} | {:.4} | {:.4} | {:.4}",
            spread.mean, spread.min, spread.max, spread.sd
        ),
        None => "n/a | n/a | n/a | n/a".to_string(),
    }
}

fn rule_row(out: &mut String, name: &str, summary: &RuleSummary) {
    let folds: Vec<String> = summary.fold_roc_auc.iter().map(|v| figure(*v)).collect();
    let verdict = match &summary.roc_auc {
        Some(spread) if spread.mean >= GATE_ROC_AUC => "pass",
        Some(_) => "FAIL",
        None => "n/a",
    };
    let _ = writeln!(
        out,
        "| {name} | {} | {} | {} | {} | {} | {} | {verdict} |",
        folds.join(" / "),
        spread_cells(&summary.roc_auc),
        figure(summary.pooled.roc_auc),
        figure(summary.endpoint_roc_auc.map(|spread| spread.mean)),
        figure(summary.large_endpoint_roc_auc.map(|spread| spread.mean)),
        figure(summary.average_precision.map(|spread| spread.mean)),
    );
}

fn coverage_row(out: &mut String, name: &str, coverage: &Coverage) {
    let logs = coverage.logs[0] + coverage.logs[1];
    let share = |count: u64| percent((logs > 0).then(|| count as f64 / logs as f64));
    let _ = writeln!(
        out,
        "| {name} | {} | {} | {} | {} | {} | {} | {} | {} |",
        coverage.logs[0],
        percent(coverage.error_rate(0)),
        coverage.logs[1],
        percent(coverage.error_rate(1)),
        share(coverage.sets[0]),
        share(coverage.sets[1]),
        share(coverage.sets[2]),
        share(coverage.sets[3]),
    );
}

const COVERAGE_HEAD: &str = "| Logs | Good logs | Good wrongly ruled out | Bad logs | Bad wrongly \
    ruled out | Set good | Set bad | Set both | Set neither |\n| --- | ---: | ---: | ---: | ---: | \
    ---: | ---: | ---: | ---: |\n";

/// The report as a readable summary in Markdown: the same figures as the JSON, without
/// the per-fold detail of the fits.
pub fn report_markdown(report: &Report) -> String {
    let data = report.data;
    let summary = &report.dataset.summary;
    let mixed = data.mixed_groups();
    let mut out = String::new();
    let _ = writeln!(
        out,
        "# Grouped evaluation of the baseline scorer: {}\n",
        report.dataset.name
    );
    let _ = writeln!(out, "Date: {} · {}\n", report.date, report.task);
    let _ = writeln!(
        out,
        "Dataset: `{}`, SHA-256 `{}`, {} records, {} distinct texts, {} evaluated ({} good, {} \
         bad, {} left out as unlabelled), {} group keys, {} of them with both labels.\n",
        summary.source_path.display(),
        summary.content_sha256,
        summary.records,
        summary.distinct_texts,
        data.len(),
        data.bad().iter().filter(|bad| !**bad).count(),
        data.bad().iter().filter(|bad| **bad).count(),
        data.unknown_left_out(),
        data.group_counts().len(),
        mixed.len(),
    );
    let _ = writeln!(
        out,
        "All figures count distinct texts. Cross-endpoint figures use the held-out logs of group \
         keys that hold both labels. The gate is a mean over the folds of the cross-endpoint ROC \
         AUC of at least {GATE_ROC_AUC}. The rows of a penalty of the grid are a sensitivity \
         table, not a setting.\n"
    );
    let _ = writeln!(
        out,
        "| Group key with both labels | Good | Bad |\n| --- | ---: | ---: |"
    );
    for group in &mixed {
        let (good, bad) = data.group_counts()[group];
        let _ = writeln!(out, "| `{group}` | {good} | {bad} |");
    }

    for (plan, result) in report.arrangements.iter().zip(report.results) {
        let _ = writeln!(out, "\n## Arrangement `{}`\n\n{}\n", plan.name, plan.rule);
        let _ = writeln!(
            out,
            "| Fold | Held-out group keys with both labels | Held-out group keys | Held-out logs | \
             SHA-256 of the held-out keys |\n| ---: | --- | ---: | ---: | --- |"
        );
        for fold in 0..plan.folds.len() {
            let held = plan.folds.held_out(fold);
            let logs = plan
                .folds
                .mask(fold, data.groups())
                .iter()
                .filter(|held| **held)
                .count();
            let _ = writeln!(
                out,
                "| {fold} | {} | {} | {logs} | `{}` |",
                both_labels(held, &mixed)
                    .iter()
                    .map(|group| format!("`{group}`"))
                    .collect::<Vec<_>>()
                    .join(", "),
                held.len(),
                plan.folds.membership_sha256(fold),
            );
        }
        for (settings, mode) in report.modes.iter().zip(&result.modes) {
            let rules = rules(data, &mode.folds, settings);
            let _ = writeln!(
                out,
                "\n### `{}`, routing `{}`\n",
                plan.name,
                routing_name(settings.baseline.routing)
            );
            let _ = writeln!(
                out,
                "Cross-endpoint ROC AUC.\n\n| Penalty rule | Per fold | Mean | Min | Max | SD | \
                 Pooled over folds | Mean of endpoints | Mean of large endpoints | Average \
                 precision, mean | Gate |\n| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | \
                 ---: | ---: | --- |"
            );
            rule_row(
                &mut out,
                &format!("default ({})", settings.baseline.l2),
                &rules.default,
            );
            let used = |summary: &RuleSummary| -> String {
                summary
                    .penalties
                    .iter()
                    .map(|penalty| penalty.map_or_else(|| "n/a".into(), |p| p.to_string()))
                    .collect::<Vec<String>>()
                    .join(" / ")
            };
            if let Some((chosen, _)) = &rules.chosen {
                rule_row(
                    &mut out,
                    &format!(
                        "chosen inside the fold by inner log loss ({})",
                        used(chosen)
                    ),
                    chosen,
                );
            }
            if let Some(chosen) = &rules.by_roc_auc {
                rule_row(
                    &mut out,
                    &format!("chosen inside the fold by inner ROC AUC ({})", used(chosen)),
                    chosen,
                );
            }
            for (penalty, summary) in &rules.sensitivity {
                rule_row(&mut out, &format!("sensitivity: {penalty}"), summary);
            }

            let _ = writeln!(
                out,
                "\nPer endpoint, ROC AUC (average precision).\n\n| Endpoint | Good | Bad | Default \
                 | Chosen by inner log loss | Chosen by inner ROC AUC |\n| --- | ---: | ---: | --- | \
                 --- | --- |"
            );
            for (group, block) in &rules.default.per_endpoint {
                let chosen = rules
                    .chosen
                    .as_ref()
                    .and_then(|(summary, _)| summary.per_endpoint.get(group));
                let by_roc_auc = rules
                    .by_roc_auc
                    .as_ref()
                    .and_then(|summary| summary.per_endpoint.get(group));
                let cell = |block: &Block| {
                    format!(
                        "{} ({})",
                        figure(block.roc_auc),
                        figure(block.average_precision)
                    )
                };
                let _ = writeln!(
                    out,
                    "| `{group}` | {} | {} | {} | {} | {} |",
                    block.good,
                    block.bad,
                    cell(block),
                    chosen.map_or_else(|| "n/a".to_string(), cell),
                    by_roc_auc.map_or_else(|| "n/a".to_string(), cell),
                );
            }

            if mode.folds.iter().any(|fold| fold.inner.is_some()) {
                let _ = writeln!(
                    out,
                    "\nInner mean log loss per penalty (inner ROC AUC), and the choice.\n\n| Fold \
                     | {} | Chosen by log loss | By inner ROC AUC |\n| ---: | {}--- | --- |",
                    settings
                        .penalties
                        .iter()
                        .map(|penalty| penalty.to_string())
                        .collect::<Vec<_>>()
                        .join(" | "),
                    "--- | ".repeat(settings.penalties.len()),
                );
                for (index, fold) in mode.folds.iter().enumerate() {
                    let Some(inner) = &fold.inner else { continue };
                    let cells: Vec<String> = inner
                        .scores
                        .iter()
                        .map(|score| format!("{:.4} ({})", score.log_loss, figure(score.roc_auc)))
                        .collect();
                    let _ = writeln!(
                        out,
                        "| {index} | {} | {} | {} |",
                        cells.join(" | "),
                        inner.chosen,
                        inner
                            .chosen_by_roc_auc
                            .map_or_else(|| "n/a".to_string(), |p| p.to_string()),
                    );
                }

                let _ = write!(
                    out,
                    "\nCalibration at error rate {}: achieved error rates and label sets on the \
                     held-out side, all folds together.\n\n{COVERAGE_HEAD}",
                    settings.error_rate
                );
                let mut rows = vec![("default", &rules.default_calibration)];
                if let Some((_, calibration)) = &rules.chosen {
                    rows.push(("chosen", calibration));
                }
                for (name, calibration) in rows {
                    coverage_row(&mut out, &format!("{name}: all"), &calibration.overall);
                    coverage_row(
                        &mut out,
                        &format!("{name}: both-label groups"),
                        &calibration.cross_endpoint,
                    );
                    coverage_row(
                        &mut out,
                        &format!("{name}: single-label groups"),
                        &calibration.single_label,
                    );
                    for (group, coverage) in &calibration.per_group {
                        coverage_row(&mut out, &format!("{name}: `{group}`"), coverage);
                    }
                    for (fold, reason) in &calibration.refused {
                        let _ = writeln!(
                            out,
                            "| {name}: fold {fold} refused: {reason} | | | | | | | | |"
                        );
                    }
                }
            }

            let single = &rules.default.single_label;
            let _ = writeln!(
                out,
                "\nSingle-label groups (default penalty): {} groups, {} logs ({} good, {} bad).\n\n\
                 | Budget | Per fold, logs | Recall, mean over folds | Single-label logs within \
                 the budget | Bad ones | Good ones |\n| --- | --- | ---: | ---: | ---: | ---: |",
                single.groups, single.logs, single.good, single.bad
            );
            for budget in &rules.default.budgets {
                let _ = writeln!(
                    out,
                    "| {} | {} | {} | {} | {} | {} |",
                    budget.name,
                    budget
                        .fold_budget
                        .iter()
                        .map(u64::to_string)
                        .collect::<Vec<_>>()
                        .join(" / "),
                    figure(budget.recall.map(|spread| spread.mean)),
                    percent(budget.single_label_share),
                    percent(budget.single_label_bad_share),
                    percent(budget.single_label_good_share),
                );
            }
        }
    }
    out
}
