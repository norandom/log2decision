//! Labelled log selection and group counts.
//! The stored rows and group keys determine the evaluation's memory estimate.

use super::EvalLogs;
use l2d_core::{Label, LogRecord, LogsFrame};
use std::collections::{BTreeMap, BTreeSet};

/// Start of the group key of a log that came without one.
const NO_GROUP: &str = "\u{0}no group key\u{0}";

impl EvalLogs {
    /// The logs of `logs` labelled good or bad, in frame order. A log labelled unknown
    /// (a text that occurred with both labels) is left out and counted. A log without
    /// a group key is its own group.
    pub fn new(logs: &LogsFrame) -> Self {
        let mut found = Self {
            records: Vec::new(),
            groups: Vec::new(),
            bad: Vec::new(),
            unknown_left_out: 0,
            counts: BTreeMap::new(),
        };
        for record in logs.records() {
            let bad = match record.label {
                Label::Good => false,
                Label::Bad => true,
                Label::Unknown => {
                    found.unknown_left_out += 1;
                    continue;
                }
            };
            let group = record
                .group
                .clone()
                .unwrap_or_else(|| format!("{NO_GROUP}{}", record.text));
            let count = found.counts.entry(group.clone()).or_default();
            if bad {
                count.1 += 1;
            } else {
                count.0 += 1;
            }
            found.groups.push(group);
            found.bad.push(bad);
            found.records.push(record);
        }
        found
    }

    /// The number of logs.
    pub fn len(&self) -> usize {
        self.records.len()
    }

    pub fn is_empty(&self) -> bool {
        self.records.is_empty()
    }

    /// The logs, in order.
    pub fn records(&self) -> &[LogRecord] {
        &self.records
    }

    /// The group key of every log.
    pub fn groups(&self) -> &[String] {
        &self.groups
    }

    /// Whether each log is bad.
    pub fn bad(&self) -> &[bool] {
        &self.bad
    }

    /// Logs of the frame that were left out because they are labelled unknown.
    pub fn unknown_left_out(&self) -> u64 {
        self.unknown_left_out
    }

    /// Per group key: the number of good and of bad logs.
    pub fn group_counts(&self) -> &BTreeMap<String, (u64, u64)> {
        &self.counts
    }

    /// The group keys that hold both labels: the endpoints the cross-endpoint figures
    /// are computed on (requirement 9.8).
    pub fn mixed_groups(&self) -> BTreeSet<String> {
        self.counts
            .iter()
            .filter(|(_, (good, bad))| *good > 0 && *bad > 0)
            .map(|(group, _)| group.clone())
            .collect()
    }

    /// What these logs take in memory, in bytes (texts, group keys, 96 bytes per log).
    pub fn held_bytes(&self) -> u64 {
        rows_bytes(&self.records, &self.groups)
    }
}

pub(crate) fn rows_bytes(records: &[LogRecord], groups: &[String]) -> u64 {
    records
        .iter()
        .zip(groups)
        .map(|(record, group)| (record.text.len() + 2 * group.len() + 96) as u64)
        .sum()
}
