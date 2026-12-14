//! Grouped evaluation of the baseline scorer (requirements 9.1, 9.2, 9.8, 11.8).
//!
//! # What a fold does
//!
//! A fold is a mask over the logs: the logs of its held-out group keys, and the rest,
//! its fitting side. [`evaluate_fold`] does, in this order:
//!
//! 1. **The choice of the penalty**, on the fitting side alone. The fitting side is cut
//!    into [`EvalSettings::inner_folds`] inner folds by group key
//!    ([`Folds::balanced`]); for every penalty of the grid and every inner fold a scorer
//!    is fitted on the fitting side less that inner fold and scores it. The penalty
//!    with the smallest log loss over all inner held-out logs is chosen (ties: the
//!    smaller penalty). The penalty with the highest inner ROC AUC is recorded beside
//!    it, as a second rule that reads the fitting side only; which of the two a default
//!    should follow is not decided here.
//! 2. **The fits on the whole fitting side**, one per penalty of the grid, each scoring
//!    the held-out side. The default penalty is one of them, the chosen one another (or
//!    the same); the others are the sensitivity table.
//! 3. **The calibration**, for the default and for the chosen penalty. The calibration
//!    logs are the first inner fold, and the scorer that is calibrated is the one of
//!    step 1 that was fitted on the fitting side less that inner fold, so it has seen
//!    neither the calibration logs nor their group keys. That scorer, not the one of
//!    step 2, then judges the held-out logs.
//!
//! # How leakage is kept out
//!
//! - The logs are distinct texts (the input adapters deduplicate before anything is
//!   split), and a split is by group key: [`evaluate_fold`] refuses a mask that puts
//!   one group key on both sides.
//! - Steps 1 and 3 are functions of a `Side`, a copy of the fitting-side rows. They
//!   are not given the held-out rows, so they cannot read them.
//! - Before a scorer scores a log, the evaluation asks it whether it was fitted on that
//!   text (the per-log check of task 1.11, `BaselineScorer::was_fitted_on_text`). A yes
//!   ends the evaluation with an error.
//! - Nothing is fitted, scaled or chosen on all logs. The feature rows are hashed per
//!   text and normalized per row; there is no vocabulary and no statistic over rows.
//! - The labels of the held-out side are read by [`summarize`] and by the coverage
//!   count of the calibration, and by nothing else. Which group keys hold both labels,
//!   the subset the cross-endpoint figure is computed on, is read from all labels: it
//!   decides which logs a metric is computed on, never a fit.
//!
//! # Memory (requirement 12)
//!
//! Every fit asks the fold's [`MemoryBudget`] (`BaselineScorer::fit_with`, which calls
//! `require_whole`), and so does every calibration. Beside its fits a fold holds copies
//! of its rows and the scorers of the calibration, and says so to the budget before the
//! first fit. [`evaluate`] gives each worker thread a budget of its own, with an equal
//! share of what the caller's budget leaves, so the shares add up to the caller's limit.

use l2d_baseline::{BaselineScorer, BaselineSettings, RoutingMode};
use l2d_core::{L2dError, LogRecord, LogsFrame};
use l2d_decide::CalibrationSettings;
use l2d_decide::conformal::DEFAULT_ERROR_RATE;
use std::collections::{BTreeMap, BTreeSet};

// Named by intra-doc links only.
#[cfg(doc)]
use crate::split::Folds;
#[cfg(doc)]
use l2d_core::MemoryBudget;

mod fitting;
mod fold;
mod held_metrics;
mod logs;
mod results;
mod summaries;
mod workers;

pub use fold::evaluate_fold;
pub use held_metrics::{Block, BudgetFigures, HeldMetrics, SingleLabel, summarize};
pub(crate) use logs::rows_bytes;
pub use results::{
    Arrangement, ArrangementResult, BudgetSummary, CalibrationResult, CalibrationSummary, Coverage,
    FitNote, FoldResult, FoldTiming, InnerChoice, InnerScore, ModeResult, PenaltyResult,
    RuleSummary,
};
pub use summaries::{calibration_summary, predictions_frame, rule_summary};
pub use workers::{Progress, evaluate, evaluate_with_progress};

/// The grid of L2 penalties of the science gate's linear head and of this evaluation.
pub const DEFAULT_PENALTIES: [f64; 5] = [0.01, 0.1, 1.0, 10.0, 100.0];
/// Inner folds of the fitting side for the choice of the penalty.
pub const DEFAULT_INNER_FOLDS: usize = 4;
/// The review budget as a share of the held-out logs.
pub const DEFAULT_BUDGET_SHARE: f64 = 0.10;
/// The cross-endpoint ROC AUC the baseline must reach (task 1.12).
pub const GATE_ROC_AUC: f64 = 0.90;
/// An endpoint with fewer good or fewer bad logs than this is reported as small.
pub const DEFAULT_SMALL_ENDPOINT: u64 = 100;

/// The settings of an evaluation in one routing mode.
#[derive(Debug, Clone, PartialEq)]
pub struct EvalSettings {
    /// The scorer's settings. Its `l2` is the default penalty.
    pub baseline: BaselineSettings,
    /// The grid of penalties, each once; holds the default penalty.
    pub penalties: Vec<f64>,
    /// Inner folds of the fitting side: at least 2, or 0 for no choice of the penalty
    /// and no calibration (the default penalty and the grid only).
    pub inner_folds: usize,
    /// The chosen error rate of the calibrated decisions.
    pub error_rate: f32,
    pub calibration: CalibrationSettings,
    /// The review budget as a share of the held-out logs of a fold: above 0, at most 1.
    pub budget_share: f64,
    /// An endpoint with fewer good or fewer bad logs is left out of the mean over the
    /// large endpoints.
    pub small_endpoint: u64,
}

/// The labelled logs of an evaluation, with a group key for every log.
#[derive(Debug, Clone)]
pub struct EvalLogs {
    records: Vec<LogRecord>,
    groups: Vec<String>,
    bad: Vec<bool>,
    unknown_left_out: u64,
    counts: BTreeMap<String, (u64, u64)>,
}

fn invalid<T>(detail: String) -> Result<T, L2dError> {
    Err(L2dError::InvalidInput { detail })
}

impl EvalSettings {
    /// The settings of task 1.12 for one routing mode: the baseline's defaults (L2
    /// penalty 1.0), the grid [`DEFAULT_PENALTIES`], [`DEFAULT_INNER_FOLDS`] inner
    /// folds, the default error rate and calibration settings, and
    /// [`DEFAULT_BUDGET_SHARE`].
    pub fn new(routing: RoutingMode) -> Self {
        Self {
            baseline: BaselineSettings {
                routing,
                ..BaselineSettings::default()
            },
            penalties: DEFAULT_PENALTIES.to_vec(),
            inner_folds: DEFAULT_INNER_FOLDS,
            error_rate: DEFAULT_ERROR_RATE,
            calibration: CalibrationSettings::default(),
            budget_share: DEFAULT_BUDGET_SHARE,
            small_endpoint: DEFAULT_SMALL_ENDPOINT,
        }
    }

    fn validate(&self) -> Result<(), L2dError> {
        if self.penalties.is_empty()
            || self
                .penalties
                .iter()
                .any(|penalty| !(penalty.is_finite() && *penalty > 0.0))
        {
            return invalid(format!(
                "the grid of penalties must hold numbers above 0; got {:?}",
                self.penalties
            ));
        }
        for (index, penalty) in self.penalties.iter().enumerate() {
            if self.penalties[..index].contains(penalty) {
                return invalid(format!("the penalty {penalty} is in the grid twice"));
            }
        }
        if !self.penalties.contains(&self.baseline.l2) {
            return invalid(format!(
                "the default penalty {} is not in the grid {:?}",
                self.baseline.l2, self.penalties
            ));
        }
        if self.inner_folds == 1 {
            return invalid(
                "the choice of the penalty needs at least 2 inner folds (or 0 for none)".into(),
            );
        }
        if !(self.budget_share > 0.0 && self.budget_share <= 1.0) {
            return invalid(format!(
                "the review budget is a share of the held-out logs above 0 and at most 1; got {}",
                self.budget_share
            ));
        }
        if !(self.error_rate > 0.0 && self.error_rate < 1.0) {
            return invalid(format!(
                "the error rate must be above 0 and below 1; got {}",
                self.error_rate
            ));
        }
        Ok(())
    }
}

/// A copy of some logs: one side of a split, or a part of one. A function that is given
/// a side can read these logs and no others.
struct Side {
    records: Vec<LogRecord>,
    groups: Vec<String>,
    bad: Vec<bool>,
    frame: LogsFrame,
}

impl Side {
    fn new(records: Vec<LogRecord>, groups: Vec<String>, bad: Vec<bool>) -> Result<Self, L2dError> {
        let frame = LogsFrame::from_records(&records)?;
        Ok(Self {
            records,
            groups,
            bad,
            frame,
        })
    }

    /// The logs of `data` whose row number `keep` accepts, in order.
    fn of(data: &EvalLogs, keep: impl Fn(usize) -> bool) -> Result<Self, L2dError> {
        let rows: Vec<usize> = (0..data.len()).filter(|&row| keep(row)).collect();
        Self::new(
            rows.iter().map(|&row| data.records[row].clone()).collect(),
            rows.iter().map(|&row| data.groups[row].clone()).collect(),
            rows.iter().map(|&row| data.bad[row]).collect(),
        )
    }

    /// The logs of this side whose entry in `mask` equals `keep`, in order.
    fn part(&self, mask: &[bool], keep: bool) -> Result<Self, L2dError> {
        let rows: Vec<usize> = (0..self.len()).filter(|&row| mask[row] == keep).collect();
        Self::new(
            rows.iter().map(|&row| self.records[row].clone()).collect(),
            rows.iter().map(|&row| self.groups[row].clone()).collect(),
            rows.iter().map(|&row| self.bad[row]).collect(),
        )
    }

    fn len(&self) -> usize {
        self.records.len()
    }

    /// Records and frame: the texts exist twice.
    fn bytes(&self) -> u64 {
        2 * rows_bytes(&self.records, &self.groups)
    }

    /// The group keys of this side that hold both labels on this side.
    fn mixed_groups(&self) -> BTreeSet<&str> {
        let mut seen: BTreeMap<&str, (bool, bool)> = BTreeMap::new();
        for (group, bad) in self.groups.iter().zip(&self.bad) {
            let entry = seen.entry(group.as_str()).or_default();
            if *bad {
                entry.1 = true;
            } else {
                entry.0 = true;
            }
        }
        seen.into_iter()
            .filter(|(_, (good, bad))| *good && *bad)
            .map(|(group, _)| group)
            .collect()
    }
}

/// A scorer of the first inner fold, kept for the calibration.
struct Seed {
    penalty: f64,
    scorer: BaselineScorer,
    fit: FitNote,
    /// Its ratio for every calibration log.
    ratios: Vec<f32>,
}

/// The calibration logs of a fold and the scorers that have not seen them.
struct Seeds {
    groups: BTreeSet<String>,
    logs: Side,
    by_penalty: Vec<Seed>,
}
