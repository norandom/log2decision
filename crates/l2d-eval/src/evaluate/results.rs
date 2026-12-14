//! Fit, calibration and fold results.
//! These records also describe the arrangements and summaries across folds.

use super::{Block, HeldMetrics, SingleLabel};
use crate::metrics::Spread;
use crate::split::Folds;
use l2d_core::Label;
use l2d_decide::LabelSet;
use std::collections::{BTreeMap, BTreeSet};

// Named by intra-doc links only.
#[cfg(doc)]
use super::EvalLogs;

/// How a fit ended. Everything here repeats exactly on a rerun.
#[derive(Debug, Clone, PartialEq)]
pub struct FitNote {
    pub penalty: f64,
    pub rows: u64,
    pub good: u64,
    pub bad: u64,
    pub iterations: u64,
    /// `converged`, `iteration_cap` or `line_search_stopped`.
    pub termination: String,
    /// Whether the gradient criterion was met.
    pub gradient_converged: bool,
    pub no_feature_rows: u64,
    /// What the fit asked the memory budget for.
    pub estimated_bytes: u64,
}

/// One penalty of the grid on the inner folds of a fitting side.
#[derive(Debug, Clone, PartialEq)]
pub struct InnerScore {
    pub penalty: f64,
    /// Mean log loss over the inner held-out logs of all inner folds.
    pub log_loss: f64,
    /// Mean over the inner folds of the ROC AUC on the inner held-out logs of the group
    /// keys that hold both labels on the fitting side. Reported, not used for the
    /// choice.
    pub roc_auc: Option<f64>,
    /// The fit of each inner fold.
    pub fits: Vec<FitNote>,
}

/// The choice of the penalty on a fitting side.
#[derive(Debug, Clone, PartialEq)]
pub struct InnerChoice {
    /// The group keys each inner fold holds out.
    pub folds: Vec<BTreeSet<String>>,
    /// One entry per penalty of the grid, in its order.
    pub scores: Vec<InnerScore>,
    /// The penalty with the smallest `log_loss`; the smaller penalty on a tie.
    pub chosen: f64,
    /// The penalty with the highest `roc_auc`, for comparison; the smaller on a tie.
    pub chosen_by_roc_auc: Option<f64>,
}

/// Calibrated decisions on a set of logs, counted. Index 0 is good, 1 is bad.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Coverage {
    /// Logs per true label.
    pub logs: [u64; 2],
    /// Logs per true label whose label set does not hold the true label.
    pub missed: [u64; 2],
    /// Logs per label set: good, bad, both, neither.
    pub sets: [u64; 4],
}

impl Coverage {
    pub(crate) fn add(&mut self, bad: bool, set: LabelSet) {
        let label = if bad { Label::Bad } else { Label::Good };
        let index = usize::from(bad);
        self.logs[index] += 1;
        self.missed[index] += u64::from(!set.contains(label));
        self.sets[match set {
            LabelSet::Good => 0,
            LabelSet::Bad => 1,
            LabelSet::Both => 2,
            LabelSet::Neither => 3,
        }] += 1;
    }

    pub(crate) fn merge(&mut self, other: &Coverage) {
        for index in 0..2 {
            self.logs[index] += other.logs[index];
            self.missed[index] += other.missed[index];
        }
        for index in 0..4 {
            self.sets[index] += other.sets[index];
        }
    }

    /// The achieved error rate of a label (0 good, 1 bad): the share of its logs whose
    /// label set misses it. `None` without a log of that label.
    pub fn error_rate(&self, label: usize) -> Option<f64> {
        (self.logs[label] > 0).then(|| self.missed[label] as f64 / self.logs[label] as f64)
    }
}

/// The calibration of one fold at one penalty and its decisions on the held-out side.
#[derive(Debug, Clone, PartialEq)]
pub struct CalibrationResult {
    pub penalty: f64,
    /// The fit of the scorer that was calibrated: the fitting side less the calibration
    /// logs.
    pub fit: FitNote,
    /// The group keys of the calibration logs: the first inner fold.
    pub calibration_groups: BTreeSet<String>,
    /// Calibration logs: good, bad.
    pub calibration_logs: [u64; 2],
    /// Lists of the calibration (pooled and per group).
    pub lists: u64,
    /// The smallest error rate the calibration supports.
    pub smallest_supported: Option<f32>,
    /// Why there are no decisions: the calibration could not be made, or it does not
    /// support the chosen error rate.
    pub refused: Option<String>,
    /// All held-out logs.
    pub overall: Coverage,
    /// The held-out logs of the group keys that hold both labels.
    pub cross_endpoint: Coverage,
    /// The held-out logs of the single-label group keys.
    pub single_label: Coverage,
    /// Each held-out group key that holds both labels.
    pub per_group: BTreeMap<String, Coverage>,
    /// The label set of every held-out log, in the order of `FoldResult::held_rows`;
    /// empty when refused.
    pub label_sets: Vec<LabelSet>,
}

/// One penalty of the grid, fitted on the whole fitting side.
#[derive(Debug, Clone, PartialEq)]
pub struct PenaltyResult {
    pub penalty: f64,
    pub fit: FitNote,
    /// The ratio of every held-out log, in the order of `FoldResult::held_rows`.
    pub ratios: Vec<f32>,
    pub metrics: HeldMetrics,
}

/// Time a fold took. Not part of a report: it does not repeat.
#[derive(Debug, Clone, Default)]
pub struct FoldTiming {
    pub fits: u64,
    pub fit_seconds: f64,
    pub score_seconds: f64,
    pub total_seconds: f64,
}

/// One fold of an evaluation in one routing mode.
#[derive(Debug, Clone)]
pub struct FoldResult {
    /// The held-out logs: row numbers of the [`EvalLogs`], ascending.
    pub held_rows: Vec<u32>,
    pub fitting_logs: u64,
    /// `None` when the settings ask for no inner folds.
    pub inner: Option<InnerChoice>,
    /// One entry per penalty of the grid, in its order.
    pub by_penalty: Vec<PenaltyResult>,
    /// The calibration at the default penalty and, when it differs, at the chosen one.
    pub calibration: Vec<CalibrationResult>,
    /// The default penalty of the settings.
    pub default: f64,
    pub timing: FoldTiming,
}

impl FoldResult {
    /// The result at `penalty`.
    pub fn at(&self, penalty: f64) -> Option<&PenaltyResult> {
        self.by_penalty
            .iter()
            .find(|result| result.penalty == penalty)
    }

    /// The result at the default penalty.
    pub fn default_penalty(&self) -> Option<&PenaltyResult> {
        self.at(self.default)
    }

    /// The result at the penalty chosen inside the fold; `None` without inner folds.
    pub fn chosen(&self) -> Option<&PenaltyResult> {
        self.inner.as_ref().and_then(|inner| self.at(inner.chosen))
    }

    /// The result at the penalty with the highest inner ROC AUC: a second rule that
    /// reads the fitting side only, reported beside [`FoldResult::chosen`]. `None`
    /// without inner folds, or when no inner fold had both labels to rank.
    pub fn chosen_by_roc_auc(&self) -> Option<&PenaltyResult> {
        self.inner
            .as_ref()
            .and_then(|inner| inner.chosen_by_roc_auc)
            .and_then(|penalty| self.at(penalty))
    }
}

/// A way of cutting the logs into folds.
#[derive(Debug, Clone)]
pub struct Arrangement {
    pub name: String,
    /// The rule in words, for the report.
    pub rule: String,
    pub folds: Folds,
    /// Sets of group keys that stay on one side, in the inner folds too.
    pub together: Vec<Vec<String>>,
}

/// The folds of an arrangement in one routing mode.
#[derive(Debug, Clone)]
pub struct ModeResult {
    pub folds: Vec<FoldResult>,
}

/// An arrangement evaluated in every routing mode.
#[derive(Debug, Clone)]
pub struct ArrangementResult {
    pub modes: Vec<ModeResult>,
}

/// The figures of one penalty rule over the folds of an arrangement.
#[derive(Debug, Clone, PartialEq)]
pub struct RuleSummary {
    /// The penalty used in each fold.
    pub penalties: Vec<Option<f64>>,
    /// Per fold: ROC AUC over its held-out logs of group keys with both labels.
    pub fold_roc_auc: Vec<Option<f64>>,
    pub fold_average_precision: Vec<Option<f64>>,
    /// Per fold: ROC AUC over all its held-out logs.
    pub fold_overall_roc_auc: Vec<Option<f64>>,
    /// Mean and spread of `fold_roc_auc` over the folds where it is defined.
    pub roc_auc: Option<Spread>,
    pub average_precision: Option<Spread>,
    pub overall_roc_auc: Option<Spread>,
    /// The held-out logs of group keys with both labels of all folds as one ranking.
    pub pooled: Block,
    /// All held-out logs of all folds as one ranking.
    pub pooled_overall: Block,
    /// Each group key with both labels, from the fold that held it out.
    pub per_endpoint: BTreeMap<String, Block>,
    /// Mean and spread of the ROC AUC over those group keys, each counting once.
    pub endpoint_roc_auc: Option<Spread>,
    /// The same over the group keys with at least `small_endpoint` good and bad logs.
    pub large_endpoint_roc_auc: Option<Spread>,
    /// The single-label group keys of all folds.
    pub single_label: SingleLabel,
    pub budgets: Vec<BudgetSummary>,
}

/// One review budget over the folds of an arrangement.
#[derive(Debug, Clone, PartialEq)]
pub struct BudgetSummary {
    pub name: String,
    /// Per fold: the budget in logs.
    pub fold_budget: Vec<u64>,
    /// Mean and spread of the recall over the folds.
    pub recall: Option<Spread>,
    /// The share of the single-label logs of all folds within their fold's budget.
    pub single_label_share: Option<f64>,
    pub single_label_bad_share: Option<f64>,
    pub single_label_good_share: Option<f64>,
}

/// The calibrated decisions of one penalty rule over the folds of an arrangement.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct CalibrationSummary {
    /// Folds with decisions.
    pub folds: u64,
    /// Folds without, each with the reason.
    pub refused: Vec<(usize, String)>,
    /// All held-out logs of all folds.
    pub overall: Coverage,
    pub cross_endpoint: Coverage,
    pub single_label: Coverage,
    /// Each group key that holds both labels, from the fold that held it out.
    pub per_group: BTreeMap<String, Coverage>,
    /// Per fold: all its held-out logs; `None` when refused.
    pub fold_overall: Vec<Option<Coverage>>,
    /// Per fold: calibration logs (good, bad) and lists.
    pub fold_calibration_logs: Vec<[u64; 2]>,
    pub fold_lists: Vec<u64>,
}
