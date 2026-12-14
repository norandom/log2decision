//! The held-out-group report of a score fitted from a mark set (requirement 16.9; task
//! 1.23).
//!
//! A score must find the same kind of log on hosts and endpoints it was not fitted on
//! (Requirement 16). The report measures that on the fitted logs themselves: it fits the
//! score again, with the same settings and redaction rules, on part of them, and compares
//! the ratio quality on **groups held out of fitting** with the quality on **groups that
//! were fitted on**. When the held-out figure is lower by more than the margin (default
//! 0.05 ROC AUC, the owner's decision of 2026-11-15, to be checked by gate 2.18) it warns
//! that the score depends on the groups it has seen.
//!
//! # Folds
//!
//! The group key is the one the fitted logs carry (`l2d_baseline::markscore`: one
//! default per kind of log, CSIC the URL path, AIT the host, settable), named in the
//! report. With `k` folds:
//!
//! - a log's **group fold** is [`hash_fold`] of its group key ([`Folds::hashed`]), so a
//!   group is held out by one fold whatever the other groups and the order of the logs;
//! - a log's **text part** is [`hash_fold`] of its text.
//!
//! Fold `f` fits on the logs whose group fold and text part are both other than `f`.
//! Its **held-out** logs are those of group fold `f` (groups it never saw); its
//! **fitted-group** logs are those of the other group folds whose text part is `f`
//! (groups it saw, logs it did not). One model judges both, so the two figures differ
//! only in whether the group was seen. Over the folds every log is held out once, and
//! every log whose text part is not its group fold is a fitted-group log once. The
//! figures are pooled over the folds as one ranking each (as the gate figure of task
//! 1.12 is); each fold's figures are reported beside them. A log without a group key is
//! a group of its own, as in the evaluation of task 1.12.
//!
//! Before a model scores a log, it is asked whether it was fitted on that text; a yes
//! ends the report with an error. Nothing is random; the same fit and settings give the
//! same report.
//!
//! # Memory
//!
//! A borrowed-column preflight reserves the report workspace before copying any log:
//! data, keys, folds, fitting records/frame, indexes, pooled ratios and metric scratch.
//! Each fit and scoring pass checks its peak beside that reservation. The budget
//! holds afterwards what it held before, on success or refusal.

use crate::evaluate::Block;
use l2d_core::L2dError;
use std::fmt;

// Named by intra-doc links only.
#[cfg(doc)]
use crate::split::{Folds, hash_fold};

mod held_out;

pub use held_out::{held_out_report, held_out_report_with_group_key};

/// The margin of 16.9: held-out ROC AUC lower than fitted-group ROC AUC by more than
/// this is warned about.
pub const DEFAULT_MARGIN: f64 = 0.05;
/// Folds of the report.
pub const DEFAULT_FOLDS: usize = 5;
/// The rule of the folds, as the report names it.
pub const FOLD_RULE: &str = "group fold: the first 8 bytes of the SHA-256 of the group key, \
     little-endian, modulo the folds; text part: the same of the text";

/// The settings of the report.
#[derive(Debug, Clone, PartialEq)]
pub struct HeldOutSettings {
    /// At least 2.
    pub folds: usize,
    /// In ROC AUC; finite, 0 to 1.
    pub margin: f64,
}

impl Default for HeldOutSettings {
    fn default() -> Self {
        Self {
            folds: DEFAULT_FOLDS,
            margin: DEFAULT_MARGIN,
        }
    }
}

impl HeldOutSettings {
    fn validate(&self) -> Result<(), L2dError> {
        if self.folds < 2 {
            return Err(L2dError::InvalidInput {
                detail: format!(
                    "the held-out-group report needs at least 2 folds, not {}",
                    self.folds
                ),
            });
        }
        if !self.margin.is_finite() || !(0.0..=1.0).contains(&self.margin) {
            return Err(L2dError::InvalidInput {
                detail: format!(
                    "the margin of the held-out-group report is a ROC AUC difference from 0 \
                     to 1, not {}",
                    self.margin
                ),
            });
        }
        Ok(())
    }
}

/// One fold of the report.
#[derive(Debug, Clone, PartialEq, serde::Serialize)]
pub struct HeldOutFold {
    pub fold: usize,
    /// The group keys the fold holds out, and the SHA-256 of their list (as
    /// `Folds::membership_sha256`).
    pub held_out_groups: u64,
    pub held_out_groups_sha256: String,
    /// The logs the fold's model was fitted on; 0 when it was not fitted.
    pub fitted_on: u64,
    /// The fold's logs of groups held out of its fit.
    pub held_out: Block,
    /// The fold's logs of groups its fit saw, which it was not fitted on.
    pub fitted: Block,
    /// Why the fold has no model (too few logs of a label on its fitting side, or no
    /// group hashes to it); its logs are then in neither pooled figure.
    pub not_fitted: Option<String>,
}

/// The held-out-group report (16.9).
#[derive(Debug, Clone, PartialEq, serde::Serialize)]
pub struct HeldOutReport {
    /// The group key, as named by the fit.
    pub group_key: String,
    /// Distinct group keys among the fitted logs.
    pub groups: u64,
    /// Fitted logs the report works on (logs without a label are left out).
    pub logs: u64,
    pub fold_rule: &'static str,
    pub folds: Vec<HeldOutFold>,
    /// All held-out logs of the folds, as one ranking.
    pub held_out: Block,
    /// All fitted-group logs of the folds, as one ranking.
    pub fitted: Block,
    /// Fitted-group ROC AUC less held-out ROC AUC.
    pub difference: Option<f64>,
    pub margin: f64,
    /// Set when the difference is above the margin.
    pub warning: Option<String>,
}

fn figure(value: Option<f64>) -> String {
    value.map_or_else(|| "-".to_string(), |value| format!("{value:.4}"))
}

impl fmt::Display for HeldOutReport {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        writeln!(f, "held-out-group report (requirement 16.9)")?;
        writeln!(f, "group key: {}", self.group_key)?;
        writeln!(
            f,
            "{} logs in {} groups, {} folds ({})",
            self.logs,
            self.groups,
            self.folds.len(),
            self.fold_rule
        )?;
        writeln!(
            f,
            "fold | held-out groups | fitted on | held-out logs (bad) ROC AUC | fitted-group logs (bad) ROC AUC"
        )?;
        for fold in &self.folds {
            writeln!(
                f,
                "{} | {} | {} | {} ({}) {} | {} ({}) {}{}",
                fold.fold,
                fold.held_out_groups,
                fold.fitted_on,
                fold.held_out.logs,
                fold.held_out.bad,
                figure(fold.held_out.roc_auc),
                fold.fitted.logs,
                fold.fitted.bad,
                figure(fold.fitted.roc_auc),
                fold.not_fitted
                    .as_ref()
                    .map_or_else(String::new, |why| format!(" (not fitted: {why})"))
            )?;
        }
        writeln!(
            f,
            "pooled: held out {} logs ({} bad) ROC AUC {}; fitted groups {} logs ({} bad) ROC AUC {}",
            self.held_out.logs,
            self.held_out.bad,
            figure(self.held_out.roc_auc),
            self.fitted.logs,
            self.fitted.bad,
            figure(self.fitted.roc_auc)
        )?;
        writeln!(
            f,
            "difference (fitted less held out): {}; margin {}",
            figure(self.difference),
            self.margin
        )?;
        match &self.warning {
            Some(warning) => writeln!(f, "WARNING: {warning}"),
            None => writeln!(
                f,
                "no warning: held out is not lower by more than the margin"
            ),
        }
    }
}
