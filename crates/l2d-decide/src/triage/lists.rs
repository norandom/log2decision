//! The three lists of a triage result and why a log is in the one it is in
//! (`TriageList`, `AbstainReason`, `ScoredDownBy`, with their names in the frame and in
//! JSON), how many logs each holds (`TriageCounts`), and what a result says about its
//! calibration (`CalibrationUse`, `ListUse`).

use serde::Serialize;

// Named by intra-doc links only.
#[cfg(doc)]
use crate::conformal::EXCHANGEABILITY_NOTE;

/// The three lists of a triage result.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum TriageList {
    /// Ranked for review, within the review budget.
    Review,
    /// Scored down, by calibration or by the review budget.
    ScoredDown,
    /// No decision: the scorer abstained, or the label set is both or neither.
    Abstained,
}

impl TriageList {
    /// The lower-case name used in the triage frame and in JSON.
    pub fn as_str(self) -> &'static str {
        match self {
            TriageList::Review => "review",
            TriageList::ScoredDown => "scored_down",
            TriageList::Abstained => "abstained",
        }
    }
}

/// Why a log is in the abstained list (requirement 11.6).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum AbstainReason {
    /// The scorer gave no ratio.
    ScorerAbstained,
    /// The label set is both: neither label can be ruled out.
    Uncertain,
    /// The label set is neither: the log is unlike the calibration logs.
    UnlikeCalibration,
}

impl AbstainReason {
    /// The lower-case name used in the triage frame and in JSON.
    pub fn as_str(self) -> &'static str {
        match self {
            AbstainReason::ScorerAbstained => "scorer_abstained",
            AbstainReason::Uncertain => "uncertain",
            AbstainReason::UnlikeCalibration => "unlike_calibration",
        }
    }
}

/// What scored a log down (requirement 11.7).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum ScoredDownBy {
    /// The label set is good alone, at the stated error rate.
    Calibration,
    /// Only the review budget: the log is ranked below it.
    BudgetOnly,
}

impl ScoredDownBy {
    /// The lower-case name used in the triage frame and in JSON.
    pub fn as_str(self) -> &'static str {
        match self {
            ScoredDownBy::Calibration => "calibration",
            ScoredDownBy::BudgetOnly => "budget_only",
        }
    }
}

/// How many logs are in each list, and why.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize)]
pub struct TriageCounts {
    /// The logs triaged: the rows of the logs frame.
    pub logs: u64,
    /// The review list.
    pub review: u64,
    /// Scored down because the label set is good alone.
    pub scored_down_by_calibration: u64,
    /// Scored down because ranked below the review budget.
    pub scored_down_by_budget: u64,
    /// Abstained on because the primary scorer gave no ratio.
    pub scorer_abstained: u64,
    /// Abstained on because the label set is both.
    pub uncertain: u64,
    /// Abstained on because the label set is neither.
    pub unlike_calibration: u64,
}

impl TriageCounts {
    /// The logs of the scored-down list.
    pub fn scored_down(&self) -> u64 {
        self.scored_down_by_calibration + self.scored_down_by_budget
    }

    /// The logs of the abstained list.
    pub fn abstained(&self) -> u64 {
        self.scorer_abstained + self.uncertain + self.unlike_calibration
    }
}

/// How many logs were judged on their group's own list and how many on the pooled
/// list, for one label.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize)]
pub struct ListUse {
    pub group: u64,
    pub pooled: u64,
}

/// What a triage result says about the calibration it used.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct CalibrationUse {
    /// The revision of the calibration.
    pub revision: String,
    /// The error rate the label sets were made for.
    pub error_rate: f32,
    /// Requirement 11.9: [`EXCHANGEABILITY_NOTE`], the sentence every output of these
    /// decisions states.
    pub note: &'static str,
    /// The memory the calibration keeps, which triage held for as long as it ran.
    pub held_bytes: u64,
    /// The lists the p-values for good were computed on, over the logs with a label
    /// set.
    pub good: ListUse,
    /// The lists the p-values for bad were computed on.
    pub bad: ListUse,
    /// The logs whose label set is good alone.
    pub set_good: u64,
    /// The logs whose label set is bad alone.
    pub set_bad: u64,
    /// The logs whose label set is both.
    pub set_both: u64,
    /// The logs whose label set is neither.
    pub set_neither: u64,
}
