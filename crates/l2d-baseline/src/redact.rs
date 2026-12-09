//! Redaction: fragments proposed from a mark set, and the rules the analyst confirms
//! (requirements 16.4, 16.5 and 16.12; task 1.22).
//!
//! A score must find the same kind of log elsewhere, not the hosts and endpoints it was
//! fitted on (design.md, "MarkSet, Redaction and the mark-set score"). Redaction takes
//! what is specific to them out of the text before the features are hashed: the tool
//! proposes fragments ([`propose_redactions`]), the analyst confirms, edits, rejects or
//! adds ([`RedactionRules`]), and the confirmed rules are kept with the mark set.
//!
//! # Candidate fragments
//!
//! A text is cut into *words* at the separators: ASCII white space and control bytes,
//! and the punctuation `" ' ( ) , ; < = > ? [ \ ] ` { | } &`. Every other byte
//! belongs to a word, the bytes of a multi-byte character among them. A word is cut
//! further at `/` into *tokens*. The candidates of a text ([`candidate_fragments`]) are:
//!
//! - every token ([`FragmentKind::Token`]): a host with its port (`localhost:8080`), an
//!   address, a parameter name or value, a file name;
//! - every *path* ([`FragmentKind::Path`]): the run of tokens from a `/` to the end of
//!   its word, where that `/` neither follows nor precedes another `/`. In
//!   `http://localhost:8080/tienda1/publico/anadir.jsp` these are
//!   `/tienda1/publico/anadir.jsp`, `/publico/anadir.jsp` and `/anadir.jsp`; the `//`
//!   after the scheme starts none.
//!
//! A candidate needs a letter, a digit or a non-ASCII byte, and at most
//! [`RedactionSettings::max_fragment_bytes`] bytes. Of a log only the first
//! [`RedactionSettings::max_fragments_per_log`] candidates in text order are taken, and a
//! candidate that repeats in a log counts once for it.
//!
//! # Proposals
//!
//! A log is a distinct text of the input (or a stored log). The marked logs are those of
//! the mark set that are not de-selected; the unmarked logs are the logs of the same
//! input or store that the mark set does not mark. A de-selected log is on neither side:
//! the analyst took it out (requirement 16.3), and a score fitted from the mark set
//! keeps it out of fitting, neither marked nor of the other class (task 1.23); the
//! proposals count it apart ([`RedactionProposals::deselected_logs`]). A candidate is
//! proposed when it occurs in at least
//! `max(MIN_LOGS, ceil(min_marked_share x marked logs))` marked logs **and** in at least
//! `max(MIN_LOGS, ceil(min_unmarked_share x unmarked logs))` unmarked logs: it recurs
//! across the marked logs and is frequent in the others too, so it does not tell the
//! marked kind of log apart (host names, addresses, URL paths, fixed parameter names and
//! values). A token of the payload of an attack, frequent among the marked logs only, is
//! not proposed. Each proposal names the number of marked and of unmarked logs it occurs
//! in. Proposals are ordered by marked logs, then unmarked logs (both descending), then
//! by length (longest first) and bytes.
//!
//! # Counting: bounded counters, two reads
//!
//! The input is read twice, in the batches of its reader, and never held as a whole.
//!
//! 1. The candidates of the marked logs are counted in a bounded counter of
//!    [`RedactionSettings::counter_slots`] slots (the Misra-Gries summary): when it
//!    holds twice as many fragments as it has slots, the count of the slot-plus-first
//!    largest is taken off every count and the fragments left at zero are dropped. The
//!    total taken off, `dropped`, bounds what any fragment lost. When it is not below
//!    the marked logs a proposal needs, a fragment that qualifies may have been lost,
//!    and the proposals are refused with the figures; otherwise every fragment that
//!    qualifies is still counted, and every fragment whose count plus `dropped` reaches
//!    the threshold is a candidate.
//! 2. The candidates are counted exactly in the marked and in the unmarked logs, and
//!    those that reach both thresholds are proposed.
//!
//! The proposals are therefore those of an exact count, whatever the counter size that
//! was not refused, the batch size and the entries of an archive read at once: the
//! stream of logs is in the input's order of first occurrence either way.
//!
//! # Memory (requirements 12, 15 and 16.12)
//!
//! The counters are bounded, so what they can take is known before anything is read
//! ([`RedactionSettings::counters_bytes`]): both hash tables at twice the slots, as many
//! fragments of the largest length, the scratch of the selection and the candidates
//! moved between the reads, and the candidates of one log. That, and what the mark set
//! holds of its positions (8 bytes each) or ids (`MARKED_ID_BYTES` each), is held beside
//! the batches for the whole operation, and the operation is refused with the figures
//! before anything is counted when it does not fit what the budget leaves. A file's
//! logs frame is the caller's and counted as held already; an archive is read batch by
//! batch with that beside it; a store hands out batches cut to fit beside it.
//!
//! # Rules
//!
//! [`RedactionRules`] are ordered replacements by a placeholder token
//! ([`RedactionRule`] of `l2d-core`, kept with the mark set). Each rule applies to the
//! text the rules before it left:
//!
//! - a [`RedactionKind::Literal`] rule replaces every occurrence of its fragment, left to
//!   right, that does not continue a token on either side (a byte before a fragment
//!   that starts with a token byte, and a byte after one that ends with a token byte,
//!   must be a separator or `/`): `tienda1` is replaced in `/tienda1/` and not in
//!   `/tienda10/`;
//! - a [`RedactionKind::Pattern`] rule replaces every match of its regular expression
//!   (the syntax of the `regex` crate, with the size limits of mark sets); the
//!   placeholder is taken as it is, with no `$` expansion.
//!
//! Confirmed proposals become literal rules with [`DEFAULT_PLACEHOLDER`], the longest
//! first, so that a fragment inside another is replaced after it. The placeholder is the
//! ASCII control character SUB (substitute, `0x1A`): one byte, a separator, and not
//! found in log text. An empty placeholder deletes.
//!
//! The rules apply to the text before feature hashing ([`CharHasher::row_redacted`]),
//! before the routing option of requirement 2.6 splits it, and the same at fitting and
//! at scoring: a scorer fitted with rules (`BaselineScorer::fit_redacted_with`, task
//! 1.23) keeps them and hashes every text through [`CharHasher::row_redacted`], at
//! fitting and at scoring alike. The logs frame it is fitted on keeps the texts as they
//! were read, one row per distinct text: texts that are equal after redaction stay rows
//! of their own (nothing is merged, so no rule for occurrences or for opposite labels is
//! needed), and the hashes of the fitted texts are those of the texts as read. No logs
//! frame with redacted texts is ever built, so the uniqueness of the texts of a logs
//! frame holds. The routing option `strip` is itself a
//! rule ([`RedactionRules::routing`]): the plain feature rule after it gives the rows of
//! [`RoutingMode::Strip`](crate::RoutingMode::Strip) bit for bit. `isolate` hashes the
//! two parts into separate index ranges and has no rule of text.
//!
//! [`RedactionRules::content_sha256`] names the rules: their order, kinds, fragments and
//! placeholders. It is meant to be part of the revision of a score fitted from a mark
//! set (task 1.23).
//!
//! # Untrusted data
//!
//! Log text can hold attack payloads. It is cut and compared as bytes only, never
//! executed or used to build paths or commands; the patterns are the analyst's.

mod candidates;
mod counting;
mod read;
mod rules;

use std::path::Path;

use l2d_core::marks::MarkStore;
use l2d_core::{ArchiveSummary, InputSummary, L2dError, LogsFrame, ZipInputSettings};

pub use candidates::candidate_fragments;
pub use counting::propose_redactions;
pub(crate) use read::{LogSink, LogView, MarkSide, marks_bytes, read_logs};
pub use rules::RedactionRules;

use counting::Counts;

// Named by intra-doc links only.
#[cfg(doc)]
use crate::hashing::CharHasher;
#[cfg(doc)]
use l2d_core::{RedactionKind, RedactionRule};

/// The placeholder of confirmed proposals: the ASCII control character SUB.
pub const DEFAULT_PLACEHOLDER: &str = "\u{1a}";

/// A proposal occurs in at least this share of the marked logs, by default.
pub const DEFAULT_MIN_MARKED_SHARE: f64 = 0.05;

/// A proposal occurs in at least this share of the unmarked logs, by default.
pub const DEFAULT_MIN_UNMARKED_SHARE: f64 = 0.01;

/// A proposal occurs in at least this many marked and this many unmarked logs, whatever
/// the shares: it recurs.
pub const MIN_LOGS: u64 = 2;

/// The slots of the bounded counter, by default.
pub const DEFAULT_COUNTER_SLOTS: usize = 32_768;

/// The most slots of the bounded counter.
pub const MAX_COUNTER_SLOTS: usize = 1 << 24;

/// The longest candidate fragment, in bytes, by default.
pub const DEFAULT_MAX_FRAGMENT_BYTES: usize = 128;

/// The longest candidate fragment that can be asked for, in bytes.
pub const MAX_FRAGMENT_BYTES: usize = 4096;

/// The candidates taken of one log, by default.
pub const DEFAULT_MAX_FRAGMENTS_PER_LOG: usize = 1024;

/// The most candidates of one log that can be asked for.
pub const MAX_FRAGMENTS_PER_LOG: usize = 1 << 20;

/// The rule of the routing option `strip` (requirement 2.6): everything up to and with
/// the first `?` or line feed, or the whole text when it has neither.
pub const ROUTING_PATTERN: &str = r"\A[^?\n]*(?:[?\n]|\z)";

/// What a fragment held in a counter is counted as beyond its bytes: the allocation's
/// rounding.
const FRAGMENT_OVERHEAD_BYTES: u64 = 16;

/// What one hash-table bucket takes beyond its entry: the control byte.
const BUCKET_CONTROL_BYTES: u64 = 1;

/// The settings of the proposals. All are the analyst's; the defaults are stated above.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RedactionSettings {
    /// A proposal occurs in at least this share of the marked logs (above 0, at most 1).
    pub min_marked_share: f64,
    /// A proposal occurs in at least this share of the unmarked logs (above 0, at most 1).
    pub min_unmarked_share: f64,
    /// The slots of the bounded counter, 1 to [`MAX_COUNTER_SLOTS`].
    pub counter_slots: usize,
    /// The longest candidate fragment in bytes, 1 to [`MAX_FRAGMENT_BYTES`].
    pub max_fragment_bytes: usize,
    /// The candidates taken of one log, 1 to [`MAX_FRAGMENTS_PER_LOG`].
    pub max_fragments_per_log: usize,
}

impl Default for RedactionSettings {
    fn default() -> Self {
        Self {
            min_marked_share: DEFAULT_MIN_MARKED_SHARE,
            min_unmarked_share: DEFAULT_MIN_UNMARKED_SHARE,
            counter_slots: DEFAULT_COUNTER_SLOTS,
            max_fragment_bytes: DEFAULT_MAX_FRAGMENT_BYTES,
            max_fragments_per_log: DEFAULT_MAX_FRAGMENTS_PER_LOG,
        }
    }
}

impl RedactionSettings {
    /// [`L2dError::InvalidInput`] naming the first setting out of range.
    pub fn validate(&self) -> Result<(), L2dError> {
        let invalid = |detail: String| Err(L2dError::InvalidInput { detail });
        for (name, share) in [
            ("marked", self.min_marked_share),
            ("unmarked", self.min_unmarked_share),
        ] {
            if !(share > 0.0 && share <= 1.0) {
                return invalid(format!(
                    "the share of {name} logs a proposal needs must be above 0 and at most 1, \
                     not {share}"
                ));
            }
        }
        if !(1..=MAX_COUNTER_SLOTS).contains(&self.counter_slots) {
            return invalid(format!(
                "the counter slots must be 1 to {MAX_COUNTER_SLOTS}, not {}",
                self.counter_slots
            ));
        }
        if !(1..=MAX_FRAGMENT_BYTES).contains(&self.max_fragment_bytes) {
            return invalid(format!(
                "the longest fragment must be 1 to {MAX_FRAGMENT_BYTES} bytes, not {}",
                self.max_fragment_bytes
            ));
        }
        if !(1..=MAX_FRAGMENTS_PER_LOG).contains(&self.max_fragments_per_log) {
            return invalid(format!(
                "the fragments taken of one log must be 1 to {MAX_FRAGMENTS_PER_LOG}, not {}",
                self.max_fragments_per_log
            ));
        }
        Ok(())
    }

    /// What the counters can take at most, in bytes (module documentation, "Memory").
    pub fn counters_bytes(&self) -> u64 {
        let entries = 2 * self.counter_slots as u64;
        let first = table_bytes(entries, size_of::<(Box<str>, u64)>());
        let second = table_bytes(entries, size_of::<(Box<str>, Counts)>());
        let fragments = entries * (self.max_fragment_bytes as u64 + FRAGMENT_OVERHEAD_BYTES);
        let scratch = entries * size_of::<u64>() as u64;
        let moved = entries * size_of::<Box<str>>() as u64;
        let one_log = self.max_fragments_per_log as u64 * size_of::<(usize, usize)>() as u64;
        first + second + fragments + scratch + moved + one_log
    }

    /// The fewest marked and unmarked logs a proposal occurs in, for `marked` and
    /// `unmarked` logs.
    fn thresholds(&self, marked: u64, unmarked: u64) -> (u64, u64) {
        let at_least = |share: f64, logs: u64| MIN_LOGS.max((share * logs as f64).ceil() as u64);
        (
            at_least(self.min_marked_share, marked),
            at_least(self.min_unmarked_share, unmarked),
        )
    }
}

/// What a hash table of `entries` entries of `entry` bytes allocates.
fn table_bytes(entries: u64, entry: usize) -> u64 {
    let buckets = (entries * 8).div_ceil(7).next_power_of_two().max(4);
    buckets * (entry as u64 + BUCKET_CONTROL_BYTES) + 16
}

/// What kind of candidate a fragment is (module documentation).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum FragmentKind {
    /// A token: no `/` in it.
    Token,
    /// A path: from a `/` to the end of its word.
    Path,
}

impl FragmentKind {
    /// The kind of a candidate fragment: a path starts with `/`, a token never does.
    pub fn of(fragment: &str) -> Self {
        if fragment.starts_with('/') {
            Self::Path
        } else {
            Self::Token
        }
    }
}

/// One proposed redaction (16.4): the fragment and the number of marked and unmarked
/// logs it occurs in.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RedactionProposal {
    pub fragment: String,
    pub kind: FragmentKind,
    pub marked: u64,
    pub unmarked: u64,
}

/// The proposals for a mark set, with what they were counted from.
#[derive(Debug, Clone)]
pub struct RedactionProposals {
    /// In order (module documentation, "Proposals").
    pub proposals: Vec<RedactionProposal>,
    /// The marked logs counted (the mark set's, less the de-selected ones).
    pub marked_logs: u64,
    /// The other logs of the input or store, less the de-selected ones.
    pub unmarked_logs: u64,
    /// The de-selected logs of the mark set: counted on neither side (16.3), as they are
    /// kept out of fitting (task 1.23).
    pub deselected_logs: u64,
    /// The fewest marked logs a proposal occurs in.
    pub min_marked: u64,
    /// The fewest unmarked logs a proposal occurs in.
    pub min_unmarked: u64,
    /// The settings used.
    pub settings: RedactionSettings,
    /// What the counters were counted as in the memory budget.
    pub counters_bytes: u64,
    /// What the bounded counter took off every count (0: it never overflowed).
    pub dropped: u64,
    /// The candidates counted exactly in the second read.
    pub candidates: u64,
    /// For an archive, the summary of its last read (with its entry reports, damaged
    /// entries among them, for the caller to report).
    pub archive: Option<ArchiveSummary>,
}

impl RedactionProposals {
    /// The proposal of `fragment`, if it is proposed.
    pub fn get(&self, fragment: &str) -> Option<&RedactionProposal> {
        self.proposals
            .iter()
            .find(|proposal| proposal.fragment == fragment)
    }
}

/// The logs a mark set is applied to: the input or store it was made on.
pub enum RedactionInput<'a> {
    /// A file its adapter has read: the logs frame (counted as held by the caller) and
    /// the summary.
    File {
        logs: &'a LogsFrame,
        summary: &'a InputSummary,
    },
    /// An archive, read in batches, with the settings (entry patterns among them) it was
    /// marked with.
    Archive {
        path: &'a Path,
        settings: &'a ZipInputSettings,
    },
    /// A store, read in batches.
    Store(&'a dyn MarkStore),
}
