//! Triage: every log of a set ranked for review, scored down, or abstained on
//! (requirements 6.4 to 6.6 and 6.9, 11.6, 11.7, 11.9, 11.10, 12.6, 12.9).
//!
//! # What triage does
//!
//! [`triage_with`] has every scorer score the logs ([`crate::scorer::Scorer`]) and
//! places each log in exactly one of three lists by the ratio of the **primary**
//! scorer:
//!
//! - **Without a calibration.** A log the primary scorer abstained on goes to the
//!   abstained list (`scorer_abstained`). Every other log is ranked by ratio, highest
//!   first. Without a review budget all of them are the review list; with a budget of
//!   `N` the first `N` are, and the rest are scored down (`budget_only`).
//! - **With a calibration** of the primary scorer, a log is placed by its label set at
//!   the chosen error rate (requirement 11.6): **bad** alone is ranked for review;
//!   **good** alone is scored down (`calibration`); **both** is abstained on
//!   (`uncertain`); **neither** is abstained on (`unlike_calibration`). A log the
//!   scorer abstained on gets no label set and is abstained on (`scorer_abstained`).
//!   The review budget then applies to the review ranking alone: logs ranked below it
//!   are scored down (`budget_only`), so every scored-down log says which applied
//!   (requirement 11.7).
//!
//! The review budget counts logs, which are rows of the logs frame (distinct texts),
//! not occurrences. A budget of 0 sends nothing to review.
//!
//! ## The tie rule
//!
//! The ranking is by ratio, descending; logs with equal ratios keep the order of the
//! logs frame, the earlier row first (the two zeros are one ratio). The same rule cuts
//! a tie at the review budget. The baseline's logs without features all have one
//! ratio, so they are ranked among themselves in the order of the logs frame; they are
//! placed like any other log and flagged in the evidence column `no_features`.
//!
//! ## What triage does not do
//!
//! Logs of an endpoint the calibration logs do not cover are placed by their label set
//! like any other log (owner decision of 2026-11-12); ratios are not normalised per
//! endpoint. The error rate holds only for logs that resemble the calibration logs,
//! so every result with a calibration carries that sentence
//! ([`CalibrationUse::note`], requirement 11.9) and says how many logs were judged on
//! their group's own list and how many on the pooled list, per label
//! ([`CalibrationUse::good`], [`CalibrationUse::bad`]).
//!
//! Triage reads the logs frame and writes nothing: it has no access to a store, takes
//! the logs by shared reference and returns new frames (requirement 6.9).
//!
//! # The triage frame
//!
//! The result is one Polars frame ([`TriageResult::frame`]) with one row per log, in
//! the order of the logs frame, and the list of each log in a column. One frame with a
//! list column, and not three frames, because then the postcondition "every log is in
//! exactly one list" is the shape of the data: a row has one value in `list`. The three
//! lists are views of it in reading order ([`TriageResult::review`],
//! [`TriageResult::scored_down`], [`TriageResult::abstained`]).
//!
//! | Column | Type | Null | Content |
//! |--------|------|------|---------|
//! | `text`, `label`, `group`, `first_position`, `occurrences` | as in the logs frame | | the logs frame's columns |
//! | `scorer` | String | no | the primary scorer's name (requirement 6.6) |
//! | `ratio` | Float32 | where it abstained | the primary scorer's ratio |
//! | `abstained` | Boolean | no | the primary scorer abstained |
//! | `list` | String | no | `review`, `scored_down` or `abstained` |
//! | `rank` | UInt32 | unless ranked | place in the review ranking from 1, before the budget cuts it |
//! | `scored_down_by` | String | unless scored down | `calibration` or `budget_only` |
//! | `abstain_reason` | String | unless abstained | `scorer_abstained`, `uncertain`, `unlike_calibration` |
//! | `label_set` | String | without a calibration, and where the scorer abstained | `good`, `bad`, `both`, `neither` |
//! | `p_good`, `p_bad` | Float32 | as `label_set` | the p-values the set was made from |
//! | `good_stratum`, `bad_stratum` | String | as `label_set` | `group` (the list of the row's own group) or `pooled` |
//! | `ratio_<kind>` | Float32 | where that scorer abstained | one column per scorer beside the primary |
//! | evidence | the scorer's | the scorer's | the primary scorer's evidence columns (`no_features`) |
//!
//! A ranked log is in review when its rank is within the budget and scored down by the
//! budget otherwise. The names of the first seven columns after the logs frame's are
//! those of the design's Scores and Predictions frames. A triage of no logs has no
//! evidence columns.
//!
//! Reading order of the lists: review by rank; scored down by rank for those the
//! budget scored down, then those calibration scored down by ratio, highest first,
//! with the tie rule; abstained in the order of the logs frame.
//!
//! # Batches and memory
//!
//! The logs are scored in batches planned under the caller's [`MemoryBudget`]
//! (requirement 12): the free memory is read before each batch, and the plan with its
//! changes is in the result ([`TriageResult::plan`]). The result does not depend on
//! the batch size (requirement 12.6): scoring and the label set are per log, and the
//! ranking is made once over all logs.
//!
//! Beside its batches triage holds, on top of what the caller's budget holds already
//! and for as long as it runs ([`TriageResult::held_bytes`]):
//!
//! - [`RESULT_ROW_BYTES`] per log for what it keeps per log and the triage frame it
//!   builds from that (the columns of the logs frame are shared with the caller's
//!   frame and cost nothing), [`OTHER_SCORER_ROW_BYTES`] per log and further scorer,
//!   and three times the primary scorer's [`ScoringCost::evidence_row_bytes`] per log;
//! - every scorer's [`ScoringCost::fixed_bytes`], and [`EVIDENCE_COLUMN_BYTES`] for each
//!   evidence column the primary scorer states;
//! - the calibration: [`ConformalCalibrator::held_bytes`] (requirement 12.9). The
//!   caller loads the calibration and does not count it itself.
//!
//! A batch is asked for at the largest [`ScoringCost::row_bytes`] of the scorers per
//! row. When the memory limit does not leave what triage holds, or the smallest batch,
//! the run is [`TriageError::Memory`] before a log is scored, stating the bytes needed
//! and left. The budget is given back holding exactly what it held, whatever the
//! outcome.
//!
//! ## Evidence
//!
//! Only the primary scorer's evidence columns are kept; a scorer beside it contributes
//! its ratio alone. Evidence columns are String, Boolean or numbers (another type is
//! [`TriageError::Scores`]), and no more of them than the scorer's cost states. They are
//! kept so that the memory does not depend on the batch size: flags and numbers in at
//! most 128 pieces that are merged as they accumulate; words copied out of each batch
//! into one text per column, from which the column is built once at the end. (A String
//! column of Polars is views into blocks of at least 8 KiB, and stacking or merging such
//! columns keeps the block of every batch alive: with batches of two rows that was
//! fourteen times what triage had asked for.) Words take up to three times their bytes
//! while the text grows and while the column is built, which is why the evidence is
//! counted three times.
//!
//! The String columns triage writes itself (`scorer`, `list`, the reasons, the label
//! set and the strata) are each built once, after the last batch, from one value per
//! log; none accumulates across batches. Only `scorer_abstained` and
//! `unlike_calibration` are longer than the 12 bytes a row holds in place; they are in
//! [`RESULT_ROW_BYTES`].
//! `tests/triage_memory/triage_heap.rs` measures the heap against these figures.

mod lists;
mod result;
mod run;
mod scoring;

use l2d_core::L2dError;

use crate::conformal::CalibrationError;

pub use lists::{AbstainReason, CalibrationUse, ListUse, ScoredDownBy, TriageCounts, TriageList};
pub use result::TriageResult;
pub use run::{TriageCalibration, TriageSettings, triage, triage_with};

use scoring::Evidence;

// Named by intra-doc links only.
#[cfg(doc)]
use crate::conformal::ConformalCalibrator;
#[cfg(doc)]
use crate::scorer::ScoringCost;
#[cfg(doc)]
use l2d_core::MemoryBudget;

/// Column of the triage frame: the primary scorer's name, String, never null.
pub const TRIAGE_SCORER: &str = "scorer";
/// Column of the triage frame: the primary scorer's ratio, Float32, null where it
/// abstained.
pub const TRIAGE_RATIO: &str = "ratio";
/// Column of the triage frame: the primary scorer abstained, Boolean, never null.
pub const TRIAGE_ABSTAINED: &str = "abstained";
/// Column of the triage frame: the list the log is in ([`TriageList`]), String, never
/// null.
pub const TRIAGE_LIST: &str = "list";
/// Column of the triage frame: the place in the review ranking, UInt32 from 1, null for
/// a log that is not ranked.
pub const TRIAGE_RANK: &str = "rank";
/// Column of the triage frame: what scored the log down ([`ScoredDownBy`]), String, null
/// unless the list is `scored_down`.
pub const TRIAGE_SCORED_DOWN_BY: &str = "scored_down_by";
/// Column of the triage frame: why the log is abstained on ([`AbstainReason`]), String,
/// null unless the list is `abstained`.
pub const TRIAGE_ABSTAIN_REASON: &str = "abstain_reason";
/// Column of the triage frame: the label set, String, null without a calibration and
/// where the scorer abstained.
pub const TRIAGE_LABEL_SET: &str = "label_set";
/// Column of the triage frame: the p-value for good, Float32, null like `label_set`.
pub const TRIAGE_P_GOOD: &str = "p_good";
/// Column of the triage frame: the p-value for bad, Float32, null like `label_set`.
pub const TRIAGE_P_BAD: &str = "p_bad";
/// Column of the triage frame: the list `p_good` was computed on, `group` (the list of
/// the row's own group) or `pooled`, String, null like `label_set`.
pub const TRIAGE_GOOD_STRATUM: &str = "good_stratum";
/// Column of the triage frame: the list `p_bad` was computed on, as `good_stratum`.
pub const TRIAGE_BAD_STRATUM: &str = "bad_stratum";
/// Prefix of the columns that hold the ratios of the scorers beside the primary one:
/// `ratio_<kind>`, Float32, null where that scorer abstained.
pub const TRIAGE_RATIO_PREFIX: &str = "ratio_";
/// Value of the stratum columns: the list of the row's own group.
pub const STRATUM_GROUP: &str = "group";
/// Value of the stratum columns: the pooled list of the label.
pub const STRATUM_POOLED: &str = "pooled";

/// The columns triage adds after those of the logs frame, in order.
const TRIAGE_COLUMNS: [&str; 12] = [
    TRIAGE_SCORER,
    TRIAGE_RATIO,
    TRIAGE_ABSTAINED,
    TRIAGE_LIST,
    TRIAGE_RANK,
    TRIAGE_SCORED_DOWN_BY,
    TRIAGE_ABSTAIN_REASON,
    TRIAGE_LABEL_SET,
    TRIAGE_P_GOOD,
    TRIAGE_P_BAD,
    TRIAGE_GOOD_STRATUM,
    TRIAGE_BAD_STRATUM,
];

/// Memory per log that triage holds for its result, in bytes: about 20 for what it
/// keeps per log while the batches run and 12 for the reading order of the lists; the
/// triage frame's own columns take about 150 (seven String columns at 16 bytes a row,
/// up to 18 more where a reason is longer than 12 bytes, and the numbers and flags);
/// and one String column at a time is built from a list of 16 bytes a row. Rounded up.
/// `tests/triage_memory/triage_heap.rs` holds the heap to it.
pub const RESULT_ROW_BYTES: u64 = 256;
/// Memory per log and scorer beside the primary one: its ratio while the batches run
/// (8 bytes) and its column of the triage frame (about 5).
pub const OTHER_SCORER_ROW_BYTES: u64 = 16;
/// Memory per evidence column of the primary scorer, whatever the number of logs: the
/// pieces a fixed-width column is kept in while the batches run (at most 128, a few
/// hundred bytes each), or the smallest block of a column of words (8 KiB), with room
/// for what Polars rounds up.
pub const EVIDENCE_COLUMN_BYTES: u64 = 48 * 1024;

/// Why a triage run was not made.
#[derive(Debug, Clone, PartialEq, thiserror::Error)]
pub enum TriageError {
    /// The scorers given cannot be used as asked.
    #[error("unusable scorers: {detail}")]
    InvalidScorers { detail: String },
    /// The calibration does not fit the primary scorer or the error rate.
    #[error("{0}")]
    Calibration(CalibrationError),
    /// The memory limit does not leave room (requirement 12).
    #[error("{0}")]
    Memory(L2dError),
    /// A scorer failed.
    #[error("{0}")]
    Scorer(L2dError),
    /// A scorer returned something that is not its scores frame.
    #[error("the {scorer} scorer returned an unusable scores frame: {detail}")]
    Scores {
        scorer: &'static str,
        detail: String,
    },
    /// Polars failed.
    #[error("triage failed: {detail}")]
    Internal { detail: String },
}

impl From<TriageError> for L2dError {
    fn from(error: TriageError) -> Self {
        match error {
            TriageError::Memory(inner) | TriageError::Scorer(inner) => inner,
            TriageError::Calibration(inner) => inner.into(),
            TriageError::InvalidScorers { .. } => L2dError::InvalidInput {
                detail: error.to_string(),
            },
            TriageError::Scores { .. } | TriageError::Internal { .. } => L2dError::Runtime {
                detail: error.to_string(),
            },
        }
    }
}

fn internal(doing: &str, error: impl std::fmt::Display) -> TriageError {
    TriageError::Internal {
        detail: format!("{doing}: {error}"),
    }
}

/// Where the primary scorer's ratio puts one log, before the ranking.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Verdict {
    /// Ranked: a ratio without a calibration, or the label set bad.
    Ranked,
    /// The label set good.
    Good,
    /// The label set both.
    Both,
    /// The label set neither.
    Neither,
    /// The scorer gave no ratio.
    ScorerAbstained,
}

/// The p-values of one log and whether each came from the group's own list.
#[derive(Debug, Clone, Copy)]
struct Judged {
    p_good: f32,
    p_bad: f32,
    good_own: bool,
    bad_own: bool,
}

/// What triage keeps per log while the batches run.
struct Kept {
    /// The primary scorer's ratio; 0 where it abstained.
    ratio: Vec<f32>,
    verdict: Vec<Verdict>,
    /// One entry per log, with a calibration only.
    judged: Vec<Option<Judged>>,
    /// The ratios of the scorers beside the primary one, in the order given.
    others: Vec<Vec<Option<f32>>>,
    /// The primary scorer's evidence columns.
    evidence: Evidence,
}
