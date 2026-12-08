//! The calibrated decision on one log: the label set, the list a p-value was computed
//! on and the decision (`Calibrated`); what a calibrator states about itself and its
//! lists, the checks of an error rate and of a scorer, and the decision made.

use std::collections::BTreeMap;
use std::fmt;

use l2d_core::Label;
use serde::{Deserialize, Serialize};

use crate::ScorerKind;

use super::p_value::usable_ratio;
use super::{
    CalibrationError, CalibrationSettings, ConformalCalibrator, GROUP_INDEX_ENTRY_BYTES, List,
};

/// The labels a log cannot be ruled out of at the chosen error rate (requirement 11.2).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LabelSet {
    /// Only good is left: the log can be scored down at the stated error rate.
    Good,
    /// Only bad is left: the log belongs in the review ranking.
    Bad,
    /// Neither label can be ruled out: the log is uncertain.
    Both,
    /// Both labels are ruled out: the log is unlike the calibration logs.
    Neither,
}

impl LabelSet {
    /// The lower-case name used in frames and in JSON.
    pub fn as_str(self) -> &'static str {
        match self {
            LabelSet::Good => "good",
            LabelSet::Bad => "bad",
            LabelSet::Both => "both",
            LabelSet::Neither => "neither",
        }
    }

    /// Whether `label` is in the set. [`Label::Unknown`] is in no set.
    pub fn contains(self, label: Label) -> bool {
        match label {
            Label::Good => matches!(self, LabelSet::Good | LabelSet::Both),
            Label::Bad => matches!(self, LabelSet::Bad | LabelSet::Both),
            Label::Unknown => false,
        }
    }

    fn of(good: bool, bad: bool) -> Self {
        match (good, bad) {
            (true, false) => LabelSet::Good,
            (false, true) => LabelSet::Bad,
            (true, true) => LabelSet::Both,
            (false, false) => LabelSet::Neither,
        }
    }
}

/// Which list of calibration logs a p-value was computed on (requirement 11.4).
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Stratum {
    /// All calibration logs of the label.
    Pooled,
    /// The calibration logs of the label in this group.
    Group(String),
}

impl fmt::Display for Stratum {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Stratum::Pooled => f.write_str("pooled"),
            Stratum::Group(group) => write!(f, "group {group}"),
        }
    }
}

/// A calibrated decision on one log.
///
/// `set` holds every label whose p-value is greater than `error_rate`, compared on the
/// values given here.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Calibrated {
    pub set: LabelSet,
    /// P-value of the log for the label good.
    pub p_good: f32,
    /// P-value of the log for the label bad.
    pub p_bad: f32,
    /// The list `p_good` was computed on.
    pub good_stratum: Stratum,
    /// The list `p_bad` was computed on.
    pub bad_stratum: Stratum,
    /// The error rate the set was made for.
    pub error_rate: f32,
}

/// One list of a calibration and how many calibration logs it holds.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StratumCount {
    pub label: Label,
    pub stratum: Stratum,
    pub logs: u64,
}

impl ConformalCalibrator {
    /// The kind of scorer the calibration was made for.
    pub fn scorer_kind(&self) -> ScorerKind {
        self.scorer
    }

    /// The revision of the scorer the calibration was made for.
    pub fn scorer_revision(&self) -> &str {
        &self.scorer_revision
    }

    /// The settings the calibration was made with.
    pub fn settings(&self) -> &CalibrationSettings {
        &self.settings
    }

    /// The revision: 40 hexadecimal characters, see the module documentation.
    pub fn revision(&self) -> &str {
        &self.revision
    }

    /// The number of good calibration logs.
    pub fn good(&self) -> u64 {
        self.lists[self.pooled[0]].logs()
    }

    /// The number of bad calibration logs.
    pub fn bad(&self) -> u64 {
        self.lists[self.pooled[1]].logs()
    }

    /// The lists in their fixed order with the number of calibration logs each holds.
    pub fn strata(&self) -> Vec<StratumCount> {
        self.lists
            .iter()
            .map(|list| StratumCount {
                label: list.label(),
                stratum: list.stratum.clone(),
                logs: list.logs(),
            })
            .collect()
    }

    /// The memory the calibration keeps for as long as it lives, fitted or loaded, in
    /// bytes (requirement 12.9): 8 bytes per value of every list (a log of a group with
    /// a list of its own is in two lists), and for each list its description and, for
    /// a group's list, the group's name twice (in the list and in the index of the
    /// groups) with [`GROUP_INDEX_ENTRY_BYTES`] for its index entry.
    ///
    /// An operation that uses a calibration holds this figure in its memory budget
    /// for as long as it runs; triage does ([`crate::triage`]).
    /// `tests/triage_memory/main.rs` measures it against the heap of a loaded calibration:
    /// the figure is never below what the heap shows and at most an eighth above (the
    /// most for a calibration of many small groups).
    pub fn held_bytes(&self) -> u64 {
        let lists: usize = self
            .lists
            .iter()
            .map(|list| {
                let name = match &list.stratum {
                    Stratum::Pooled => 0,
                    Stratum::Group(group) => group.len(),
                };
                list.scores.capacity() * size_of::<f64>() + name
            })
            .sum();
        let index: usize = self
            .groups
            .iter()
            .flat_map(BTreeMap::keys)
            .map(|group| group.len() + GROUP_INDEX_ENTRY_BYTES)
            .sum();
        (size_of::<Self>()
            + self.lists.capacity() * size_of::<List>()
            + lists
            + index
            + self.scorer_revision.len()
            + self.revision.len()) as u64
    }

    /// The smallest error rate the calibration supports: `1 / (n + 1)` of its shortest
    /// list.
    pub fn smallest_supported(&self) -> f32 {
        self.smallest_supported
    }

    /// Checks an error rate before it is used: [`CalibrationError::InvalidErrorRate`]
    /// unless it is above 0 and below 1, [`CalibrationError::TooFewLogs`] when it is
    /// below [`ConformalCalibrator::smallest_supported`] (requirement 11.5).
    pub fn require_error_rate(&self, error_rate: f32) -> Result<(), CalibrationError> {
        if !(error_rate > 0.0 && error_rate < 1.0) {
            return Err(CalibrationError::InvalidErrorRate { error_rate });
        }
        if error_rate < self.smallest_supported {
            return Err(CalibrationError::TooFewLogs {
                good: self.shortest[0],
                bad: self.shortest[1],
                smallest_supported: self.smallest_supported,
            });
        }
        Ok(())
    }

    /// Checks that ratios of the scorer of this kind and revision may be judged by this
    /// calibration: [`CalibrationError::OtherScorer`] when it was made for another.
    pub fn require_scorer(&self, kind: ScorerKind, revision: &str) -> Result<(), CalibrationError> {
        if kind == self.scorer && revision == self.scorer_revision {
            return Ok(());
        }
        Err(CalibrationError::OtherScorer {
            calibrated_kind: self.scorer.as_str(),
            calibrated_revision: self.scorer_revision.clone(),
            kind: kind.as_str(),
            revision: revision.to_owned(),
        })
    }

    /// The list of a label for a log of `group`: the group's where it has one.
    fn list(&self, bad: bool, group: Option<&str>) -> &List {
        let label = usize::from(bad);
        let index = group
            .and_then(|group| self.groups[label].get(group))
            .copied()
            .unwrap_or(self.pooled[label]);
        &self.lists[index]
    }

    /// The calibrated decision on a log with this ratio and group at `error_rate`: the
    /// p-value for each label, the list each was computed on, and the set of labels
    /// whose p-value is greater than the error rate.
    ///
    /// The same calibration, ratio, group and error rate always give the same decision
    /// (requirement 11.10). An error rate the calibration does not support is refused,
    /// see [`ConformalCalibrator::require_error_rate`]; a ratio that is not a number in
    /// `0.0..=1.0` is [`CalibrationError::InvalidRatio`]. A scorer's abstention has no
    /// ratio and is not passed here.
    pub fn predict(
        &self,
        ratio: f32,
        group: Option<&str>,
        error_rate: f32,
    ) -> Result<Calibrated, CalibrationError> {
        self.require_error_rate(error_rate)?;
        if !usable_ratio(ratio) {
            return Err(CalibrationError::InvalidRatio { ratio });
        }
        let (good, bad) = (self.list(false, group), self.list(true, group));
        let (p_good, p_bad) = (good.p_value(ratio), bad.p_value(ratio));
        Ok(Calibrated {
            set: LabelSet::of(p_good > error_rate, p_bad > error_rate),
            p_good,
            p_bad,
            good_stratum: good.stratum.clone(),
            bad_stratum: bad.stratum.clone(),
            error_rate,
        })
    }
}
