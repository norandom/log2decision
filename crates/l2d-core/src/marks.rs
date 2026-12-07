//! Mark sets: the logs an analyst marks on their own input or store (requirements
//! 16.1, 16.3 and 16.12; task 1.21).
//!
//! A mark set is a named selection of logs of one input or one store, with a label the
//! analyst gives it (bad or good). It is the first step of the analyst's flow: mark,
//! group and de-select, redact, fit (design.md, "MarkSet, Redaction and the mark-set
//! score"). The marks come from the analyst's own query on their own logs, never from
//! the labels of a dataset.
//!
//! # Logs, positions and ids
//!
//! A mark set records the kind of source it was made on ([`MarkedSource`]) and names
//! its logs as that source does:
//!
//! - **An input** (a file or an archive): a log is a distinct text, named by its
//!   `first_position`, the position of the first occurrence of its text in the encoding
//!   the input already uses (the 1-based line or data-row index of a file,
//!   [`crate::input`]; the packed entry and line of an archive,
//!   [`crate::zip_input::ArchivePosition`]). The source's content hash is the input's
//!   ([`InputSummary::content_sha256`]); [`MarkSet::require_input`] refuses any other.
//! - **A store** (owner decision of 2026-11-16): a log is named by its id, the SHA-256
//!   of source and text the store gives every log (`l2d_store::log_id`). The store's
//!   content hash is the SHA-256 over the ids of all its logs in sorted order, so the
//!   same set of logs gives the same hash whatever order they were stored in;
//!   [`MarkSet::require_store`] refuses a store whose logs changed. The hash and the
//!   marks are read in two transactions, so marking takes the hash again afterwards and
//!   refuses a store that changed in between.
//!
//! For an archive the entry patterns it was read with are recorded as well, and
//! [`MarkSet::require_input`] refuses the same archive read with other patterns.
//!
//! A mark set of one kind is refused where the other is asked for, with a plain
//! message.
//!
//! # Queries
//!
//! - [`MarkQuery::Phrase`]: the logs whose text contains the phrase, byte for byte. A
//!   phrase is text: no character in it has a special meaning, and case is not
//!   ignored (a regular expression with `(?i)` does that). In a store the phrase goes
//!   through the store's text index ([`MarkStore::phrase_ids`]).
//! - [`MarkQuery::Regex`]: the logs whose text the regular expression matches anywhere
//!   (the syntax of the `regex` crate; no look-around, no back-references, so the time
//!   of a match grows with the text and not beyond). A store is read in batches for it
//!   ([`MarkStore::text_batches`]).
//! - [`MarkQuery::Positions`]: the logs at the positions given, of an input only. A
//!   position that names no log (a repeat of an earlier text, a skipped record, a
//!   position beyond the input) is refused, with the positions named.
//!
//! An input is marked in the batches it is read in: [`MarkSet::mark`] takes the logs
//! frame of a file the caller has read, [`MarkSet::mark_archive`] reads an archive
//! batch by batch ([`ZipInput::batches`]) and never holds it as a whole.
//! [`MarkSet::mark_store`] marks a store through [`MarkStore`], which `l2d-store`
//! implements (this crate cannot depend on it).
//!
//! # De-selection
//!
//! [`MarkSet::deselect`] (positions) and [`MarkSet::deselect_ids`] (ids) record single
//! logs the analyst takes out again (requirement 16.3). They stay in the mark set and in
//! its count, which is the count of the logs marked; [`MarkSet::selected`],
//! [`MarkSet::selected_ids`] and [`MarkSet::marked_in`] leave them out. Groups are
//! de-selected with task 2.8.
//!
//! # The file
//!
//! A mark set is saved as `<project>/marks/<name>.json` ([`ProjectPaths::mark_set_path`])
//! with the query, the label, the source (its kind, path or name, content hash, and the
//! entry patterns of an archive), the count, the marked positions or ids and the
//! de-selected ones. It is written to a temporary file beside it and renamed, so a file
//! is whole or absent. Saving over a file of the same name is allowed only for the same
//! marks (to record a de-selection or redaction rules); other marks under that name are
//! refused.
//!
//! The confirmed redaction rules ([`RedactionRule`], task 1.22) are kept in the same
//! file, in order. A file with rules has format [`FORMAT_WITH_REDACTIONS`]; one without
//! is format [`FORMAT`] and unchanged from task 1.21. What the rules do is
//! `l2d_baseline::redact`'s; this module keeps them and checks their shape.
//!
//! # Memory (requirements 12 and 15)
//!
//! What marking holds is counted against the memory budget, and the query's share is
//! asked for before anything is built:
//!
//! - the query: the phrase twice, the compiled regular expression
//!   ([`REGEX_HELD_BYTES`], with its size limits set below it), or the positions asked
//!   for ([`WANTED_POSITION_BYTES`] each);
//! - the marked positions, collected in chunks of [`CHUNK_POSITIONS`] so that no list
//!   is copied as it grows, and at the end copied once into the sorted list of the mark
//!   set (8 bytes each, beside the chunks);
//! - the in-memory run of marked store ids, [`MARKED_ID_BYTES`] each, and bounded
//!   merge/read buffers when IDs spill to sorted temporary files;
//! - saving: the file is written as a stream ([`SAVE_BUFFER_BYTES`]), and a file of the
//!   same name is read for the comparison only when [`LOAD_FACTOR`] times its size fits.
//!
//! For a file, the logs frame is the caller's and already counted as held; marking
//! takes what is left. For an archive the archive is opened first and the query's share
//! put beside what it then holds; the query is built only when that, with the fixed
//! memory of a batch, fits. The marked positions are held beside it
//! ([`ZipInput::hold_beside`], then [`ZipBatches::hold_beside`] after every batch) with
//! room for the positions of one more batch of the largest size, so the batches shrink
//! as they grow and the read is refused, with the figures, when they no longer fit. For
//! a store, the query's share is held in the budget while the store works; a phrase
//! search counts its matches first and asks for their ids before it hands out one; the
//! batches of a regular expression are cut so that each, with an id for each of its
//! rows, fits beside the ids marked so far.

mod marking;
mod matcher;
mod members;
mod read;
mod redaction;
mod require;
mod source;

// Declared last: rustdoc lists the blocks of `impl MarkSet` in declaration order, and
// the block of `file` came last when they were one.
mod file;

use std::io;
use std::path::Path;
use std::sync::atomic::AtomicU64;

use serde::{Deserialize, Serialize};

use crate::error::L2dError;
use crate::mark_ids::Ids;
use crate::types::Label;

pub use redaction::{RedactionKind, RedactionRule, check_redactions};
pub use source::{InputInterpretation, MarkStore, MarkedInput, MarkedSource, MarkedStore};

// Named by intra-doc links only.
#[cfg(doc)]
use crate::paths::ProjectPaths;
#[cfg(doc)]
use crate::types::InputSummary;
#[cfg(doc)]
use crate::zip_input::{ZipBatches, ZipInput};

/// The format number of a mark-set file without redaction rules.
pub const FORMAT: u32 = 1;

/// The format number of a mark-set file that holds redaction rules (task 1.22). A
/// reader that knows only [`FORMAT`] refuses such a file instead of passing over its
/// rules; a mark set without rules is still written as format 1, byte for byte as
/// before.
pub const FORMAT_WITH_REDACTIONS: u32 = 2;
/// Explicit reviewed-selection exports; legacy formats remain unchanged.
pub const FORMAT_REVIEWED_SELECTION: u32 = 3;

/// The most redaction rules a mark set keeps.
pub const MAX_REDACTIONS: usize = 1024;

/// The longest placeholder of a redaction rule, in bytes.
pub const MAX_PLACEHOLDER_BYTES: usize = 64;

/// The kind a mark-set file names.
pub const KIND: &str = "mark-set";

/// The longest mark-set name, in bytes.
pub const MAX_NAME_BYTES: usize = 64;

/// The longest regular expression, in bytes.
pub const MAX_PATTERN_BYTES: usize = 64 * 1024;

/// The size limit of a compiled regular expression (`RegexBuilder::size_limit`).
pub const REGEX_SIZE_LIMIT: usize = 1024 * 1024;

/// The size limit of the lazy DFA's cache (`RegexBuilder::dfa_size_limit`).
pub const REGEX_DFA_SIZE_LIMIT: usize = 1024 * 1024;

/// What a compiled regular expression is counted as: its program and the caches of its
/// engines, each kept below the two limits above, several times over.
pub const REGEX_HELD_BYTES: u64 = 8 * 1024 * 1024;

/// What each position asked for by [`MarkQuery::Positions`] is counted as: the list in
/// the query, its sorted copy, and whether it was found.
pub const WANTED_POSITION_BYTES: u64 = 24;

/// How many marked positions one chunk holds.
pub const CHUNK_POSITIONS: usize = 4096;

const CHUNK_BYTES: u64 = 8 * CHUNK_POSITIONS as u64;

/// The length of a store's log id: 64 hexadecimal characters.
pub const ID_CHARS: usize = 64;

/// What each marked id of a store is counted as: its 64 characters, and its string in
/// the list three times over (the list doubles as it grows, and holds the old and the
/// new room for a moment).
pub const MARKED_ID_BYTES: u64 = ID_CHARS as u64 + 3 * size_of::<String>() as u64;

/// What loading a mark-set file is counted as, per byte of the file: the file, and the
/// lists parsed from it (a position takes at least two bytes in the file and eight in
/// memory, three times over while its list grows; an id 66 bytes in the file and 88 in
/// memory).
pub const LOAD_FACTOR: u64 = 16;

/// The buffer a mark set is written through, in bytes.
const SAVE_WRITE_BYTES: usize = 8 * 1024;

/// What saving a mark set is counted as, whatever its size: the write buffer and the
/// serialiser's own small state, twice over.
pub const SAVE_BUFFER_BYTES: u64 = 2 * SAVE_WRITE_BYTES as u64;

/// How many positions or ids a refusal names at most.
const NAMED_POSITIONS: usize = 10;

/// How much of a pattern or of its error a message shows, in bytes.
const SHOWN_BYTES: usize = 300;

/// Temporary files of saves in flight get distinct names.
static SAVES: AtomicU64 = AtomicU64::new(0);

/// How the analyst chose the logs.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum MarkQuery {
    /// Exact reviewed members, not a replayable search. Revision references point
    /// to the persisted SelectionSet and its explicit review receipt.
    ReviewedSelection {
        selection_revision: String,
        review_revision: String,
    },
    /// The logs whose text contains the phrase, byte for byte.
    Phrase { phrase: String },
    /// The logs whose text the regular expression matches anywhere.
    Regex { pattern: String },
    /// The logs at these positions (first positions, in the input's encoding).
    Positions { positions: Vec<u64> },
}

/// A named set of marked logs of one input or one store (see the module description).
#[derive(Debug, Clone)]
pub struct MarkSet {
    name: String,
    label: Label,
    query: MarkQuery,
    source: MarkedSource,
    /// The marked positions of an input, ascending; empty for a store.
    positions: Vec<u64>,
    deselected: Vec<u64>,
    /// The marked ids of a store, ascending; empty for an input.
    ids: Ids,
    deselected_ids: Ids,
    /// The confirmed redaction rules, in order (task 1.22); empty until the analyst
    /// confirms some.
    redactions: Vec<RedactionRule>,
}

/// The file as it is written.
#[derive(Serialize)]
struct FileOut<'a> {
    format: u32,
    kind: &'static str,
    name: &'a str,
    label: Label,
    query: &'a MarkQuery,
    source: &'a MarkedSource,
    count: u64,
    positions: &'a [u64],
    deselected: &'a [u64],
    ids: &'a Ids,
    deselected_ids: &'a Ids,
    #[serde(skip_serializing_if = "<[RedactionRule]>::is_empty")]
    redactions: &'a [RedactionRule],
}

/// The file as it is read.
#[derive(Deserialize)]
struct FileIn {
    format: u32,
    kind: String,
    name: String,
    label: Label,
    query: MarkQuery,
    source: MarkedSource,
    count: u64,
    positions: Vec<u64>,
    deselected: Vec<u64>,
    ids: Ids,
    deselected_ids: Ids,
    #[serde(default)]
    redactions: Vec<RedactionRule>,
}

// --- Checks, messages and files --------------------------------------------------------

/// Checks a mark-set name: 1 to [`MAX_NAME_BYTES`] letters, digits, `.`, `_` and `-`,
/// not starting with a dot (the rule of the other saved things of the tool).
fn check_name(name: &str) -> Result<(), L2dError> {
    let usable = !name.is_empty()
        && name.len() <= MAX_NAME_BYTES
        && !name.starts_with('.')
        && name
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'.' | b'_' | b'-'));
    if usable {
        return Ok(());
    }
    Err(L2dError::InvalidInput {
        detail: format!(
            "a mark-set name must be 1 to {MAX_NAME_BYTES} letters, digits, '.', '_' or '-' \
             and must not start with a dot; got a name of {} bytes that is not",
            name.len()
        ),
    })
}

fn check_label(label: Label) -> Result<(), L2dError> {
    match label {
        Label::Bad | Label::Good => Ok(()),
        Label::Unknown => Err(L2dError::InvalidInput {
            detail: "the label of a mark set is bad or good, not unknown".into(),
        }),
    }
}

/// `text` up to [`SHOWN_BYTES`] bytes in a message, and how long it is when it is
/// longer.
fn shortened(text: &str) -> String {
    if text.len() <= SHOWN_BYTES {
        return text.to_string();
    }
    let mut end = SHOWN_BYTES;
    while !text.is_char_boundary(end) {
        end -= 1;
    }
    format!("{}... ({} bytes in all)", &text[..end], text.len())
}

/// Up to [`NAMED_POSITIONS`] items, and how many more there are.
fn named<T: ToString>(items: &[T]) -> String {
    let mut text = items
        .iter()
        .take(NAMED_POSITIONS)
        .map(T::to_string)
        .collect::<Vec<_>>()
        .join(", ");
    if items.len() > NAMED_POSITIONS {
        text.push_str(&format!(" and {} more", items.len() - NAMED_POSITIONS));
    }
    text
}

fn not_marked<T: ToString>(name: &str, what: &str, items: &[T]) -> L2dError {
    L2dError::InvalidInput {
        detail: format!(
            "{} {what}{} not marked in the mark set `{name}`: {}; nothing was de-selected",
            items.len(),
            if items.len() == 1 { " is" } else { "s are" },
            named(items)
        ),
    }
}

fn io_failure(doing: &str, path: &Path, error: &io::Error) -> L2dError {
    L2dError::Runtime {
        detail: format!("{doing} {} failed: {error}", path.display()),
    }
}

fn not_a_mark_set(path: &Path, detail: impl std::fmt::Display) -> L2dError {
    L2dError::Refused {
        reason: format!(
            "{} is not a mark set this tool can use: {detail}",
            path.display()
        ),
    }
}
