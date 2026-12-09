//! A score fitted from a mark set (requirements 16.6, 16.7, 16.8, 16.3, 16.12, 6.1,
//! 6.6; task 1.23).
//!
//! The analyst's marks are the labels: [`fit_from_marks`] fits the baseline scorer of
//! requirement 2 on the logs a mark set marks, against the other class, with the mark
//! set's redaction rules applied to every text before it is hashed. The scorer it returns
//! keeps the rules and applies them first to every text it scores, and keeps the mark
//! sets it was fitted from ([`MarkSetOrigin`]); both are saved with it and are part of its
//! revision (`scorer.rs`, "Revision"). Labelled datasets play no part here: a CSIC or AIT
//! label can stand in for an analyst's marks only when a score's agnosticism is measured.
//!
//! # Which logs are fitted
//!
//! The input (or store) is read again, in its order, and each log is put on one side:
//!
//! - **marked**: marked by the mark set and not de-selected; it gets the mark set's label;
//! - **other class**: with a mark set of the other label, the logs it marks and does not
//!   de-select; without one, every log of the same input or store the mark set does not
//!   mark (the owner's decision of 2026-11-15). It gets the other label. Which of the two
//!   was used is stated ([`OtherClass`]) and saved;
//! - **left out**: a log de-selected in either mark set (16.3: kept out of fitting, and
//!   not counted as the other class either; the redaction proposals count it apart the
//!   same way), a log both mark sets mark (it has no label, as a text that occurred with
//!   both labels in a labelled input has none), and, with a mark set of the other label,
//!   a log neither marks. Each is counted ([`MarkFitCounts`]).
//!
//! The rows of the fit are the texts as they were read, one row per distinct text, in
//! the input's order. Texts that become equal under the rules stay rows of their own:
//! nothing is merged, so no rule for occurrence counts or for opposite labels is needed,
//! and the logs frame of the fit keeps texts that are unique, as every logs frame does.
//! The hashes of the fitted texts are those of the texts as read. A store can hold one
//! text from two sources; such a text is one row, its occurrences added, and left out
//! when its logs are on both sides.
//!
//! Below the counts of requirement 2.3 (at least 10 logs, at least 5 of each label) the
//! fit is refused with the marked, de-selected and other-class counts (16.8).
//!
//! # Group keys
//!
//! Each fitted log carries a group key for the held-out-group report of 16.9 (`l2d-eval`,
//! `markscore`): one default per kind of input, named in the output and settable
//! ([`GroupKeyRule`]): the group key the adapter gave a file's logs (HTTP CSIC 2010: the
//! URL path), the host of an archive entry (AIT: `gather/<host>/...`), none for a store;
//! or the first group of a pattern over the text.
//!
//! # Memory (16.12, requirements 12 and 15)
//!
//! The mark sets, the rules and a group-key pattern are counted first; the input is read
//! in the batches of its reader with what the fit has taken so far held beside them (an
//! archive sizes its next batch with it, a store cuts its batches to it), and the read is
//! refused with the figures when that no longer fits. Building the logs frame of the fit
//! is checked with `require_whole` before it is built, and the fit checks its own estimate
//! with the frame held. The budget holds afterwards what it held before; the logs frame
//! that is returned is the caller's to count ([`MarkFit::held_bytes`]).

mod collector;
mod fit;
mod origin;

use std::collections::HashMap;
use std::fmt;

use l2d_core::marks::MarkSet;
use l2d_core::{ArchiveSummary, LogRecord, LogsFrame};
use regex::Regex;
use serde::{Deserialize, Serialize};

use crate::redact::RedactionInput;
use crate::scorer::{BaselineScorer, BaselineSettings};

pub use fit::fit_from_marks;
pub use origin::MarkSetOrigin;

use collector::Room;

// Named by intra-doc links only.
#[cfg(doc)]
use crate::redact::LogSink;

/// What a fitted log is counted as in memory beside its text and group key: its record
/// (72 bytes) twice over, for the growth of the list that holds the records, and the
/// slack of its strings.
const ROW_BYTES: u64 = 160;

/// What a stored log is counted as beside that: its entry in the table of texts met
/// (`by_text`), with the table's growth.
const STORE_ROW_BYTES: u64 = 48;

/// Of what a store charges a batch row for its text: twice the text
/// (`l2d_store`'s `Store::text_batches_with`, and the `MarkStore` contract).
const STORE_TEXT_FACTOR: f64 = 2.0;

/// The operation, as refusals name it.
const OPERATION: &str = "fitting a score from a mark set";

/// The operation, as the reader of an archive or store names it before the mark set.
const READING: &str = "fitting a score";

/// How the group key of a log is found (requirement 16.9: one default per kind of log,
/// named in the output, settable by the analyst).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum GroupKeyRule {
    /// The group key the input adapter gave the log; for HTTP CSIC 2010 the URL path.
    /// The default for a file.
    InputGroup,
    /// The host of the archive entry the log was first read from: the directory after a
    /// leading `gather/` (the layout of the AIT Log Data Set), or else the first
    /// directory of the entry path; none for an entry at the top of the archive. The
    /// default for an archive.
    ArchiveHost,
    /// The first group of the first match of a regular expression over the text, or the
    /// whole match when the pattern has no group; none when it does not match.
    Pattern { pattern: String },
    /// No group key. The default for a store, whose batches carry no group keys.
    None,
}

impl GroupKeyRule {
    /// The default for the kind of `input`.
    pub fn default_for(input: &RedactionInput<'_>) -> Self {
        match input {
            RedactionInput::File { .. } => GroupKeyRule::InputGroup,
            RedactionInput::Archive { .. } => GroupKeyRule::ArchiveHost,
            RedactionInput::Store(_) => GroupKeyRule::None,
        }
    }

    /// The rule as the output names it.
    pub fn name(&self) -> String {
        match self {
            GroupKeyRule::InputGroup => {
                "the group key of the input (HTTP CSIC 2010: the URL path)".into()
            }
            GroupKeyRule::ArchiveHost => {
                "the host of the archive entry (AIT: the directory after gather/)".into()
            }
            GroupKeyRule::Pattern { pattern } => {
                format!("the first group of the pattern `{pattern}`, or its whole match")
            }
            GroupKeyRule::None => "no group key".into(),
        }
    }
}

/// The host of an archive entry path ([`GroupKeyRule::ArchiveHost`]).
pub fn archive_host(entry: &str) -> Option<&str> {
    let rest = entry.strip_prefix("gather/").unwrap_or(entry);
    let (host, _) = rest.split_once('/')?;
    (!host.is_empty()).then_some(host)
}

/// The settings of [`fit_from_marks`].
#[derive(Debug, Clone, PartialEq, Default)]
pub struct MarkFitSettings {
    /// The baseline scorer's settings (requirement 2).
    pub baseline: BaselineSettings,
    /// The group key; `None` takes the default for the kind of input.
    pub group_key: Option<GroupKeyRule>,
}

/// What a score was fitted against (16.6), as the output states it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum OtherClass {
    /// The logs of the same input or store that the mark set does not mark.
    Unmarked,
    /// The analyst's mark set of the other label.
    MarkSet { name: String },
}

impl fmt::Display for OtherClass {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            OtherClass::Unmarked => f.write_str("the unmarked logs of the same input or store"),
            OtherClass::MarkSet { name } => write!(f, "the mark set `{name}`"),
        }
    }
}

/// What a fit from a mark set took of the logs it read.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct MarkFitCounts {
    /// The logs read (distinct texts of the input, or stored logs).
    pub read: u64,
    /// Fitted with the mark set's label.
    pub marked: u64,
    /// Fitted with the other label.
    pub other: u64,
    /// Left out: de-selected in a mark set (16.3).
    pub deselected: u64,
    /// Left out: on both sides (marked by both mark sets, or a stored text whose logs
    /// are on both sides).
    pub conflicting: u64,
    /// Left out: marked by neither of two mark sets.
    pub not_marked: u64,
}

/// A score fitted from a mark set, with what it was fitted on.
#[derive(Debug, Clone)]
pub struct MarkFit {
    /// The score: a baseline scorer with the mark set's rules and its origin.
    pub scorer: BaselineScorer,
    /// The fitted logs as they were read, labelled by the marks (the mark set's label or
    /// the other), with their group keys; in the input's order. The held-out-group report
    /// works on it.
    pub logs: LogsFrame,
    pub counts: MarkFitCounts,
    pub other_class: OtherClass,
    /// The group key the logs carry.
    pub group_key: GroupKeyRule,
    /// For an archive, the summary of the read (with its entry reports).
    pub archive: Option<ArchiveSummary>,
    /// For an archive, the accounting of every batch handed out: what the fit held
    /// after copying it against what it had told the reader it held when the reader sized
    /// that batch. Empty for a file and a store.
    pub archive_batches: Vec<BatchRoom>,
}

/// The accounting of one batch of an archive (review round 2 of task 1.23).
///
/// The reader sizes batch `j` with what the fit told it after batch `j - 2` (after none
/// for the first two): `ZipBatches::hold_beside` takes effect for the batch after the
/// next. The fit refuses, with these figures, when its copies after batch `j` exceed
/// `reserved`; a completed fit has `held_after <= reserved` for every batch.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BatchRoom {
    /// 1 for the first batch handed out.
    pub batch: u64,
    /// The logs of the batch the fit took a copy of.
    pub rows: u64,
    /// What the fit held beside the archive when the reader sized the batch (mark
    /// sets, rules, pattern, copies so far, and the room it kept).
    pub reserved: u64,
    /// What the fit held after copying the batch.
    pub held_after: u64,
}

impl MarkFit {
    /// What [`MarkFit::logs`] takes in memory, for the caller to hold while it keeps it.
    pub fn held_bytes(&self) -> u64 {
        self.logs
            .records()
            .map(|record| {
                record.text.len() as u64
                    + record.group.as_ref().map_or(0, |group| group.len() as u64)
                    + ROW_BYTES
            })
            .sum()
    }
}

/// Collects the fitted logs as the reader hands them out.
struct Collector<'m> {
    marks: &'m MarkSet,
    other: Option<&'m MarkSet>,
    rule: &'m GroupKeyRule,
    pattern: Option<&'m Regex>,
    /// What is held beside the collected logs (mark sets, rules, pattern).
    fixed: u64,
    rows: Vec<LogRecord>,
    rows_bytes: u64,
    /// What the budget left when the fit started: the ground the room for the copies of
    /// the next batches is taken from ([`Collector::beside`]).
    base: u64,
    /// How the room for the copies is kept ([`Room`]).
    room_rule: Room,
    /// What a store is asked to charge per row for the collector's copy of it.
    per_row: u64,
    counts: MarkFitCounts,
    marked_seen: u64,
    other_seen: u64,
    /// For a store: the row of each text, by its hash (a text can be stored twice).
    by_text: Option<HashMap<[u8; 16], usize>>,
    /// For a file, whose frame the caller holds and which is not read in batches: what
    /// the limit leaves for the collected logs. An archive and a store check them
    /// between their batches.
    room: Option<u64>,
    /// For an archive: the figures given to the reader so far (one before the first
    /// batch, one after each), the copies of the batch being read, and the accounting
    /// of the batches done ([`BatchRoom`]).
    archive: bool,
    besides: Vec<u64>,
    batch_rows: u64,
    batches: Vec<BatchRoom>,
}
