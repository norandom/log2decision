//! Fitted-group and held-out-group comparisons.
//! The report reserves its workspace before fitting and scoring each fold.

use super::{FOLD_RULE, HeldOutFold, HeldOutReport, HeldOutSettings};
use crate::evaluate::{Block, EvalLogs};
use crate::metrics::{average_precision, roc_auc};
use crate::split::{Folds, hash_fold, units};
use l2d_baseline::{BaselineScorer, FitError, MarkFit};
use l2d_core::{L2dError, LogRecord, LogsFrame, MemoryBudget};

fn block(ratios: &[f32], bad: &[bool]) -> Block {
    let bad_count = bad.iter().filter(|bad| **bad).count() as u64;
    let logs = bad.len() as u64;
    let both = bad_count > 0 && bad_count < logs;
    Block {
        logs,
        good: logs - bad_count,
        bad: bad_count,
        roc_auc: roc_auc(ratios, bad),
        average_precision: both.then(|| average_precision(ratios, bad)).flatten(),
    }
}

/// The ratios and labels of one side of the report.
#[derive(Default)]
struct Side {
    ratios: Vec<f32>,
    bad: Vec<bool>,
}

impl Side {
    fn push(&mut self, ratio: f32, bad: bool) {
        self.ratios.push(ratio);
        self.bad.push(bad);
    }

    fn block(&self) -> Block {
        block(&self.ratios, &self.bad)
    }

    fn extend(&mut self, other: &Side) {
        self.ratios.extend_from_slice(&other.ratios);
        self.bad.extend_from_slice(&other.bad);
    }
}

/// The held-out-group report of the score `fit` (module documentation). `None` when no
/// fitted log has a group key (16.9 applies where group keys exist).
///
/// - [`L2dError::InvalidInput`]: settings out of range; fewer groups than folds.
/// - [`L2dError::Refused`]: a fold's fit does not fit the memory limit (with the
///   figures).
/// - [`L2dError::Runtime`]: a model was asked to score a text it was fitted on.
pub fn held_out_report(
    fit: &MarkFit,
    settings: &HeldOutSettings,
    budget: &mut MemoryBudget,
) -> Result<Option<HeldOutReport>, L2dError> {
    held_out_report_with_group_key(fit, settings, &fit.group_key.name(), budget)
}

/// Evaluate a frame whose endpoint keys have already been resolved by the caller.
pub fn held_out_report_with_group_key(
    fit: &MarkFit,
    settings: &HeldOutSettings,
    group_key: &str,
    budget: &mut MemoryBudget,
) -> Result<Option<HeldOutReport>, L2dError> {
    let guard = l2d_core::resource::ResourceGuard::tracked(
        "held-out fold evaluation",
        l2d_core::resource::busy_choice(),
        budget.usage(),
    )?;
    settings.validate()?;
    if fit
        .logs
        .frame()
        .column(LogsFrame::GROUP)
        .expect("checked logs frame")
        .null_count()
        == fit.logs.len()
    {
        return Ok(None);
    }
    let before = budget.held_bytes();
    let report = report(fit, settings, budget, before, group_key);
    budget.hold(before);
    guard.finish()?;
    report.map(Some)
}

/// A nonallocating bound for everything the report keeps beside a fold's model.
/// Count every row as a distinct group, including text-derived keys for absent groups.
/// Four text copies cover EvalLogs, fitting records and the Polars frame with growth.
/// Ten key copies cover those records/frame, EvalLogs' keys and counts, units, folds,
/// and transient key copies. The 2 KiB per row covers Vec growth, BTree nodes, frame
/// arrays, three index vectors, both pooled sides plus both fold sides, and metric
/// sorting/tie scratch (each log contributes at most once to each pooled side).
/// Fold results and their strings get 1 KiB per fold; fixed frame/schema allocations
/// and small diagnostic strings get 256 KiB. These bounds deliberately overlap: the
/// full workspace remains reserved through fitting, scoring and pooled metrics.
fn report_workspace(fit: &MarkFit, settings: &HeldOutSettings) -> u64 {
    let frame = fit.logs.frame();
    let texts = frame
        .column(LogsFrame::TEXT)
        .expect("checked logs frame")
        .str()
        .expect("text column");
    let groups = frame
        .column(LogsFrame::GROUP)
        .expect("checked logs frame")
        .str()
        .expect("group column");
    let mut bytes = (256_u64 * 1024).saturating_add((settings.folds as u64).saturating_mul(1024));
    for (text, group) in texts.iter().zip(groups.iter()) {
        let text = text.expect("non-null text").len() as u64;
        // EvalLogs prefixes a missing group's text with a 14-byte sentinel.
        let group = group.map_or(text.saturating_add(14), |group| group.len() as u64);
        bytes = bytes
            .saturating_add(text.saturating_mul(4))
            .saturating_add(group.saturating_mul(10))
            .saturating_add(2048);
    }
    // A configured pattern can be much longer than its captured group keys. The
    // report keeps its display name and may repeat it in the warning string.
    if let l2d_baseline::markscore::GroupKeyRule::Pattern { pattern } = &fit.group_key {
        bytes = bytes.saturating_add((pattern.len() as u64).saturating_mul(4));
    }
    bytes
}

fn report(
    fit: &MarkFit,
    settings: &HeldOutSettings,
    budget: &mut MemoryBudget,
    before: u64,
    group_key: &str,
) -> Result<HeldOutReport, L2dError> {
    let workspace = report_workspace(fit, settings);
    budget.require_whole(workspace, "the held-out-group report workspace")?;
    budget.hold(before.saturating_add(workspace));
    let data = EvalLogs::new(&fit.logs);
    let found = units(data.groups(), &[])?;
    let groups = found.len() as u64;
    let folds = Folds::hashed(&found, settings.folds)?;
    let group_fold: Vec<usize> = data
        .groups()
        .iter()
        .map(|group| folds.fold_of(group).expect("every group key is in a fold"))
        .collect();
    let text_part: Vec<usize> = data
        .records()
        .iter()
        .map(|record| hash_fold(&record.text, settings.folds))
        .collect();

    let mut held_all = Side::default();
    let mut fitted_all = Side::default();
    let mut fold_results = Vec::with_capacity(folds.len());
    for fold in 0..folds.len() {
        let held_groups = folds.held_out(fold).len() as u64;
        let fitting: Vec<usize> = (0..data.len())
            .filter(|&row| group_fold[row] != fold && text_part[row] != fold)
            .collect();
        let mut result = HeldOutFold {
            fold,
            held_out_groups: held_groups,
            held_out_groups_sha256: folds.membership_sha256(fold),
            fitted_on: 0,
            held_out: block(&[], &[]),
            fitted: block(&[], &[]),
            not_fitted: None,
        };
        if held_groups == 0 {
            result.not_fitted = Some("no group key hashes to this fold".into());
            fold_results.push(result);
            continue;
        }
        let records: Vec<LogRecord> = fitting
            .iter()
            .map(|&row| data.records()[row].clone())
            .collect();
        let frame = LogsFrame::from_records(&records)?;
        drop(records);
        let scorer = match BaselineScorer::fit_redacted_with(
            &frame,
            &[],
            fit.scorer.settings(),
            fit.scorer.rules(),
            budget,
        ) {
            Ok(scorer) => scorer,
            Err(error @ FitError::TooFewLabels { .. }) => {
                result.not_fitted = Some(error.to_string());
                fold_results.push(result);
                continue;
            }
            Err(error) => return Err(error.into()),
        };
        drop(frame);
        result.fitted_on = scorer.fit_report().rows;
        // Held-out texts may be longer than every text on the fitting side. Check
        // their hashing scratch beside the live model and the report workspace.
        let longest = data
            .records()
            .iter()
            .map(|record| record.text.len() as u64)
            .max()
            .unwrap_or(0);
        budget.require_whole(
            scorer
                .held_bytes()
                .saturating_add(scorer.scoring_bytes(longest)),
            "scoring the held-out-group report",
        )?;

        let mut held = Side::default();
        let mut seen = Side::default();
        for row in 0..data.len() {
            let unseen = group_fold[row] == fold;
            if !unseen && text_part[row] != fold {
                continue;
            }
            let text = &data.records()[row].text;
            if scorer.was_fitted_on_text(text) != Some(false) {
                return Err(L2dError::Runtime {
                    detail: format!(
                        "the held-out-group report leaks: the log first seen at position {} \
                         is to be scored by a model of fold {fold} that was fitted on its text",
                        data.records()[row].first_position
                    ),
                });
            }
            let ratio = scorer.ratio(text);
            if unseen {
                held.push(ratio, data.bad()[row]);
            } else {
                seen.push(ratio, data.bad()[row]);
            }
        }
        result.held_out = held.block();
        result.fitted = seen.block();
        held_all.extend(&held);
        fitted_all.extend(&seen);
        fold_results.push(result);
    }

    let held_out = held_all.block();
    let fitted = fitted_all.block();
    let difference = match (fitted.roc_auc, held_out.roc_auc) {
        (Some(fitted), Some(held)) => Some(fitted - held),
        _ => None,
    };
    let warning = difference
        .filter(|difference| *difference > settings.margin)
        .map(|difference| {
            format!(
                "the score depends on the groups it has seen: on groups held out of fitting \
                 its ROC AUC is {:.4}, on the groups it was fitted on {:.4}, lower by {:.4}, \
                 more than the margin of {} (group key: {group_key})",
                held_out.roc_auc.unwrap_or(f64::NAN),
                fitted.roc_auc.unwrap_or(f64::NAN),
                difference,
                settings.margin
            )
        });
    Ok(HeldOutReport {
        group_key: group_key.to_owned(),
        groups,
        logs: data.len() as u64,
        fold_rule: FOLD_RULE,
        folds: fold_results,
        held_out,
        fitted,
        difference,
        margin: settings.margin,
        warning,
    })
}
