//! Conformal calibration: from a scorer's ratio to a label set with a stated error rate
//! (requirement 11).
//!
//! # Method
//!
//! Split (inductive) conformal prediction, label-conditional. It works on the ratio of
//! any scorer, so one calibration layer serves the baseline and the encoder-based
//! scorer, and the scorer is not fitted again.
//!
//! - **Calibration logs** are labelled logs the scorer was not fitted on, each with the
//!   ratio the scorer gives it.
//! - **Nonconformity** of a log for a label: `ratio` for good, `1 - ratio` for bad,
//!   computed in double precision from the 32-bit ratio. A higher value means the log
//!   fits the label worse.
//! - **P-value** of a new log for a label:
//!   `(1 + number of calibration logs of that label with nonconformity >= the new log's)
//!   / (n + 1)`, where `n` is the length of the list used. Ties count as greater or
//!   equal. Nothing is randomized.
//! - **Label set** at error rate `e`: every label whose p-value is greater than `e`:
//!   good, bad, both (the log is uncertain) or neither (the log is unlike the
//!   calibration logs of either label).
//! - **Guarantee**: for new logs that are exchangeable with the calibration logs of a
//!   list, the true label is missing from the set with probability at most `e`, for
//!   good logs and for bad logs separately (requirement 11.3). It says nothing about
//!   logs that do not resemble the calibration logs ([`EXCHANGEABILITY_NOTE`]).
//!
//! ## Lists (strata)
//!
//! Each label has a **pooled** list of all its calibration logs. A group that holds at
//! least [`CalibrationSettings::min_per_group`] calibration logs of a label gets a list
//! of its own for that label in addition (requirement 11.4). A new log is judged, per
//! label, on its group's list where there is one and on the pooled list otherwise; a
//! log without a group or of a group never seen always uses the pooled lists. Group
//! names are compared byte for byte. One log can therefore use its group's list for one
//! label and the pooled list for the other, and [`Calibrated`] names the list used for
//! each label.
//!
//! ## Supported error rates
//!
//! The smallest p-value a list of `n` logs can give is `1 / (n + 1)`, so a list can rule
//! a label out only at error rates of at least that. An error rate below the
//! `1 / (n + 1)` of the shortest list of the calibration is refused for every log with
//! [`CalibrationError::TooFewLogs`], which states the lengths of the shortest list of
//! each label and the smallest supported rate (requirement 11.5). A calibration without
//! logs of one of the labels supports no rate and is refused when it is fitted.
//!
//! ## Numbers
//!
//! P-values and error rates are compared as 32-bit floats: the p-value is computed in
//! double precision and rounded to `f32`, and that value is both what [`Calibrated`]
//! reports and what is compared with the error rate. A set can therefore be checked
//! from the reported numbers, and a rate typed as a decimal (`0.01`) is treated as the
//! fraction it stands for (`1 / 100`) at the limit.
//!
//! # The count
//!
//! Everything here is own code (owner decision of 2026-11-12, task 1.18). Each list is
//! kept once, sorted ascending, which is also the form it is saved and hashed in. The
//! number of calibration logs whose nonconformity is at least the new log's is the
//! length of the list less the number of values below the new one, found by binary
//! search; a decision therefore costs time in proportion to the logarithm of the
//! lengths of the two lists it uses. The p-value is
//! `(count as f64 + 1.0) / (n as f64 + 1.0)` rounded to `f32`.
//!
//! Task 1.13 took the count from the crate `conformal-prediction` 2.0.1, which scanned
//! a second copy of each list. Count and arithmetic are the same, so p-values, label
//! sets, revisions and saved files are those of task 1.13;
//! `tests/conformal_fixture/recorded.rs` compares them with files written by that code.
//!
//! # Memory
//!
//! Calibration needs all calibration points at once (requirement 12.5).
//! [`ConformalCalibrator::fit_with`] checks [`estimated_bytes`] with
//! [`MemoryBudget::require_whole`] before it allocates anything.
//!
//! A calibration, fitted or loaded, is not transient: it keeps its lists for as long as
//! it lives. [`ConformalCalibrator::held_bytes`] states how much (8 bytes per value of
//! every list, and a little per list and group), and an operation that uses a
//! calibration holds that figure in its memory budget (requirement 12.9); triage does.
//! [`ConformalCalibrator::load`] itself takes no budget: while it runs it takes about
//! twice what the calibration then keeps, up to three times for a calibration of many
//! small groups (measured in `tests/triage_memory/main.rs`).
//!
//! # Abstentions
//!
//! A log its scorer abstained on has no ratio and is not a calibration log:
//! [`calibration_points`] leaves it out. [`ConformalCalibrator::fit_baseline`] and
//! [`ConformalCalibrator::fit_scorer`] (any scorer under the [`Scorer`] contract) go
//! through it.
//!
//! # Saved form
//!
//! [`ConformalCalibrator::save`] writes `models/calibrations/<name>-<rev12>/` with two
//! files, following the conventions of the baseline scorer:
//!
//! - `scores.bin`: the nonconformity values of all lists, list after list, each list
//!   sorted ascending, as IEEE 754 doubles, little-endian, 8 bytes each.
//! - `calibration.json`: format number, kind, revision, tool version, the scorer's kind
//!   and revision, the settings, the number of good and bad calibration logs, and the
//!   lists in file order with label, group (`null` for the pooled list) and length.
//!
//! The lists are in a fixed order: the good lists, then the bad lists; within a label
//! the pooled list first, then the groups in byte order of their names.
//!
//! The directory is written under a temporary name beside its final place and renamed
//! when complete. Saving a calibration whose directory already holds the same revision
//! writes nothing.
//!
//! ## Revision
//!
//! The revision is the first 40 hexadecimal characters of the SHA-256 of these bytes
//! (all integers and bit patterns little-endian):
//!
//! ```text
//! "l2d-conformal-calibration/1\n"   28 bytes
//! scorer kind                       u8: 0 baseline, 1 neighbour
//! scorer revision                   u64 length, then the bytes
//! min_per_group                     u32
//! number of lists                   u64
//! per list, in file order:
//!   label                           u8: 0 good, 1 bad
//!   stratum                         u8: 0 pooled, 1 group
//!   group name                      u64 length, then the bytes (length 0 when pooled)
//!   length of the list              u64
//!   values                          f64 bit patterns (the list's bytes in scores.bin)
//! ```
//!
//! [`ConformalCalibrator::load`] checks the shape of the content, computes the revision
//! again and refuses a directory whose stored revision or name does not match. Equal
//! calibration logs give the same revision whatever their order.
//!
//! # Untrusted data
//!
//! Group names are data: they are compared and stored, never used as paths. The
//! calibration name is the only caller-supplied part of a path and is restricted to
//! letters, digits, `.`, `_` and `-`.

// The blocks of `impl ConformalCalibrator` are in `fit`, `lists`, `predict` and
// `saved`, in the order they had in this file. rustdoc lists the blocks of a type
// in the order of the `mod` lines, which rustfmt sorts by name, so these names sort
// in the order of the blocks.
mod error;
mod fit;
mod held_out;
mod lists;
mod p_value;
mod points;
mod predict;
mod saved;

use std::collections::BTreeMap;
use std::fmt;

use l2d_core::Label;
use l2d_core::polars::prelude::{Column, PolarsError};
use serde::{Deserialize, Serialize};

use crate::ScorerKind;

pub use error::CalibrationError;
pub use held_out::{
    HELD_OUT_ROW_BYTES, HeldOut, HeldOutCheck, PARTIAL_NOTE, WHOLE_FILE_NOTE, held_out_logs,
    require_held_out,
};
pub use points::{
    CalibrationPoint, POINTS_GROUP, POINTS_LABEL, POINTS_RATIO, calibration_points, points_frame,
    points_schema,
};
pub use predict::{Calibrated, LabelSet, Stratum, StratumCount};

use p_value::{nonconformity, p_value_of};

// Named by intra-doc links only.
#[cfg(doc)]
use crate::scorer::Scorer;
#[cfg(doc)]
use l2d_core::MemoryBudget;

/// The error rate used when the analyst names none (decision of 2026-11-11).
pub const DEFAULT_ERROR_RATE: f32 = 0.05;
/// How many calibration logs of a label a group needs for a list of its own.
pub const DEFAULT_MIN_PER_GROUP: u32 = 100;

/// Requirement 11.9: what every output that shows calibrated decisions states.
pub const EXCHANGEABILITY_NOTE: &str = "The error rate holds only for logs that resemble the \
     calibration logs (the same kind of logs, from the same sources, as the logs the \
     calibration was made on); `l2d shift` tests whether two sets of logs differ.";

/// The file of a calibration directory that describes it.
pub const MANIFEST_FILE: &str = "calibration.json";
/// The file of a calibration directory that holds the nonconformity lists.
pub const SCORES_FILE: &str = "scores.bin";
/// Longest calibration name, in bytes.
pub const MAX_NAME_BYTES: usize = 64;

const KIND: &str = "conformal-calibration";
const FORMAT: u32 = 1;
const REVISION_CHARS: usize = 40;
const REVISION_DOMAIN: &[u8] = b"l2d-conformal-calibration/1\n";
const OPERATION: &str = "calibrating";
const COUNT: &str = "logs";

/// Memory per calibration point, see [`estimated_bytes`].
const ESTIMATE_BYTES_PER_POINT: u64 = 200;
/// Memory per byte of group key, see [`estimated_bytes`].
const ESTIMATE_PER_GROUP_BYTE: u64 = 2;
/// Memory of a calibration whatever its size, see [`estimated_bytes`].
const ESTIMATE_FIXED_BYTES: u64 = 1024 * 1024;
/// Memory per row of the scores frame of [`ConformalCalibrator::fit_baseline`].
const SCORING_BYTES_PER_ROW: u64 = 48;
/// What one group costs in the index of the groups beside its name: the entry (the
/// name's 24 bytes and the 8 of the list's number) in a tree whose nodes are at least
/// half full, with the nodes above them. See [`ConformalCalibrator::held_bytes`].
pub const GROUP_INDEX_ENTRY_BYTES: usize = 96;

/// The memory a calibration of `points` rows, whose group keys take `group_bytes` bytes
/// in all, is estimated to need at its peak, in bytes:
/// `1 MiB + 200 * points + 2 * group_bytes`.
///
/// Per point that is 16 bytes kept (the value in the pooled list and in at most one
/// group list) and room for counting the logs per label and group in Polars, which also
/// copies each distinct group key and takes most of the peak. The figure was set in
/// task 1.13, when every value was kept twice more (32 bytes kept and 24 while a list
/// was built); task 1.18 left it as it was, so it now leaves more room.
/// `tests/conformal_csic/main.rs` asserts that the heap a calibration takes stays within it.
pub fn estimated_bytes(points: u64, group_bytes: u64) -> u64 {
    ESTIMATE_FIXED_BYTES
        .saturating_add(points.saturating_mul(ESTIMATE_BYTES_PER_POINT))
        .saturating_add(group_bytes.saturating_mul(ESTIMATE_PER_GROUP_BYTE))
}

/// The bytes the non-null strings of `column` take.
fn string_bytes(column: &Column) -> Result<u64, PolarsError> {
    Ok(column
        .str()?
        .iter()
        .flatten()
        .map(|text| text.len() as u64)
        .sum())
}

/// The settings of a calibration; part of its revision.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct CalibrationSettings {
    /// How many calibration logs of a label a group needs for a list of its own; at
    /// least 1.
    pub min_per_group: u32,
}

impl Default for CalibrationSettings {
    fn default() -> Self {
        Self {
            min_per_group: DEFAULT_MIN_PER_GROUP,
        }
    }
}

fn internal(doing: &str, error: impl fmt::Display) -> CalibrationError {
    CalibrationError::Internal {
        detail: format!("{doing}: {error}"),
    }
}

/// One list of nonconformity values.
struct List {
    bad: bool,
    stratum: Stratum,
    /// Sorted ascending and not empty; what is saved, hashed and searched.
    scores: Vec<f64>,
}

impl List {
    fn label(&self) -> Label {
        if self.bad { Label::Bad } else { Label::Good }
    }

    fn logs(&self) -> u64 {
        self.scores.len() as u64
    }

    /// The p-value of a log with this ratio for the list's label, as the 32-bit value
    /// that is reported and compared with the error rate.
    fn p_value(&self, ratio: f32) -> f32 {
        p_value_of(&self.scores, nonconformity(ratio, self.bad)) as f32
    }
}

/// A scorer's ratio turned into label sets with a stated error rate. See the module
/// documentation.
pub struct ConformalCalibrator {
    scorer: ScorerKind,
    scorer_revision: String,
    settings: CalibrationSettings,
    /// In file order: good pooled, good groups, bad pooled, bad groups.
    lists: Vec<List>,
    /// Index of the pooled list of good and of bad.
    pooled: [usize; 2],
    /// Index of each group's list, for good and for bad.
    groups: [BTreeMap<String, usize>; 2],
    /// Length of the shortest list of good and of bad.
    shortest: [u64; 2],
    smallest_supported: f32,
    revision: String,
}

impl fmt::Debug for ConformalCalibrator {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ConformalCalibrator")
            .field("scorer", &self.scorer)
            .field("scorer_revision", &self.scorer_revision)
            .field("settings", &self.settings)
            .field("revision", &self.revision)
            .field("strata", &self.strata())
            .finish()
    }
}

/// Two calibrators are equal when they were made for the same scorer with the same
/// settings and hold the same lists.
impl PartialEq for ConformalCalibrator {
    fn eq(&self, other: &Self) -> bool {
        self.scorer == other.scorer
            && self.scorer_revision == other.scorer_revision
            && self.settings == other.settings
            && self.revision == other.revision
            && self.lists.len() == other.lists.len()
            && self.lists.iter().zip(&other.lists).all(|(own, theirs)| {
                own.bad == theirs.bad
                    && own.stratum == theirs.stratum
                    && own.scores.len() == theirs.scores.len()
                    && own
                        .scores
                        .iter()
                        .zip(&theirs.scores)
                        .all(|(a, b)| a.to_bits() == b.to_bits())
            })
    }
}
