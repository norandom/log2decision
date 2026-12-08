//! Searching a store by text, label and source, and reading its rows back
//! (requirements 5.2 and 5.5; task 1.9). The search by vector is in [`crate::vector`].
//!
//! # What can be asked
//!
//! A [`Filter`] names the logs: a label, a source, phrases the text must contain, the
//! exact text. Everything given must hold. An empty filter names every log.
//!
//! - **Phrases** ([`Filter::contains`]): the text must contain every phrase, ignoring
//!   case (defined below) unless [`Filter::case_exact`] is set, in which case byte for
//!   byte.
//! - **The exact text** ([`Filter::equals`]) is compared byte for byte, whatever
//!   [`Filter::case_exact`] says.
//! - **Label and source** are compared whole and restrict the rows in SQL, through the
//!   indexes `logs_label` and `logs_source` (requirement 5.5). When the text index is
//!   used as well it leads, and label and source are checked on the rows it yields;
//!   the two SQL indexes are then not used.
//!
//! # Who decides a match
//!
//! The comparison in this module decides, for every phrase and for the exact text:
//! each log that is left is read and compared here. The text index (FTS5 with the
//! `trigram` tokenizer) never decides; it only narrows the logs that are read. It is
//! given short pieces of the phrases, [`INDEX_PIECE_CHARS`] characters each and at most
//! [`MAX_INDEX_PIECES`] in one search: of a phrase its first characters, then its last,
//! then its middle ones, the first piece of every phrase before the second of any,
//! and no piece twice (two pieces with the same lower-case form count as one).
//! Every log that contains the phrase contains its pieces, so the index can only leave
//! too many logs, never too few. Short pieces spread over a phrase were measured to
//! leave nearly as few logs as the whole phrase (see [`INDEX_PIECE_CHARS`]), and what
//! the index takes in memory grows with every character it is given.
//!
//! A phrase of one or two characters has no piece: it is answered by reading every log
//! that the rest of the filter leaves (a scan). [`Store::explain`] names the pieces and
//! the phrases that are scanned.
//!
//! # Ignoring case
//!
//! There is one definition, applied to every phrase whatever its length and whether
//! or not the index narrowed the logs. Every character of the text and of the phrase
//! is replaced by its lower-case form, and the text must then contain the phrase,
//! character for character. The lower-case form of a character is its Unicode
//! lower-case mapping (`char::to_lowercase` of the Rust standard library) when that
//! mapping is a single character, and the character itself otherwise. So:
//!
//! - `Ä` matches `ä`, `Σ` matches `σ`, the Kelvin sign matches `k`, `ǅ` matches `ǆ`
//!   and `Ǆ`, Cherokee `Ꭰ` matches `ꭰ`;
//! - nothing is expanded or normalised: `ß` does not match `SS` (it does match `ẞ`),
//!   `ſ` does not match `s`, final `ς` does not match `σ`, a letter does not match the
//!   same letter with a combining mark;
//! - `İ` (U+0130), the one character whose lower-case mapping is two characters, stays
//!   as it is and matches only itself.
//!
//! The text index folds case by a table of its own, which differs: it folds `ς` to
//! `σ` and maps U+FFFE and U+FFFF to U+FFFD (it leaves more logs, which the comparison
//! here then drops), and it does not know the case pairs of newer scripts, Cherokee
//! among them (it would leave too few). A piece of a phrase that ignores case is
//! therefore taken only from characters for which the index is known to agree with
//! the definition above ([`index_folds_alike`]: characters without case, and the
//! letters of basic Latin, Greek and Cyrillic; a test compares the index with the
//! definition for every character of Unicode that has a case partner, so a change of
//! either table fails it). A phrase without three such characters in a row is
//! scanned. Case-exact
//! phrases and the exact text may give the index any characters: a text that contains
//! the phrase byte for byte contains the piece under any folding.
//!
//! # A phrase is text, never syntax
//!
//! Nothing a caller passes becomes part of an SQL statement: label, source and the
//! query of the text index are bound parameters. Within the query of the text index a
//! piece is written as an FTS5 string, in double quotes with every double quote of the
//! piece doubled, which is the only character that means anything inside such a
//! string; so `AND`, `OR`, `NOT`, `NEAR`, `*`, `^`, `:` and parentheses are searched for
//! as characters. No `LIKE` or `GLOB` is used, so `%` and `_` mean nothing either.
//! The comparisons done here are plain substring and equality tests.
//!
//! An empty phrase is [`StoreError::InvalidQuery`]. A phrase with a NUL character, or
//! one longer than [`crate::MAX_TEXT_BYTES`], matches no log: no stored text holds a
//! NUL or is that long. Phrases may otherwise be of any length and number.
//!
//! # Rows
//!
//! Rows come back as a Polars frame, the stored rows frame ([`stored_schema`]): the
//! columns of the rows frame that [`Store::add`] takes, with the `id` in front, in the
//! order the logs were stored. The encoder revision of every row is that of the store
//! ([`Store::identity`]) and is not repeated per row.
//!
//! # Memory (requirement 12)
//!
//! A search holds its own share of the caller's budget for as long as it runs, on top
//! of what the caller holds, and is refused before it reads anything, with the figures,
//! when that is not left ([`Explain::held_bytes`] says what it is for a filter):
//!
//! - [`SEARCH_FIXED_BYTES`] for SQLite itself;
//! - what the open store still retains above its idle level
//!   ([`Store::retained_bytes`]; only after a reopening that failed);
//! - for a search with a phrase or an exact text, [`TEXT_READ_FACTOR`] times the bytes
//!   of the longest stored text ([`Store::longest_text_bytes`]), because the texts are
//!   read one at a time to be compared, and the bytes of the phrases that ignore case,
//!   of which the search keeps a lower-case copy;
//! - for the pieces given to the text index, [`PHRASE_BYTE_BYTES`] for each of their
//!   bytes, and [`INDEX_TEXT_FACTOR`] times the bytes of the longest stored text for
//!   each of their characters: the index reads, for the log it is at, the list of all
//!   places where each trigram of a piece occurs in that log, and in a text that
//!   repeats itself that list is as long as the text.
//!
//! At the limit of [`crate::MAX_TEXT_BYTES`] (1 MiB) for the longest text, a search
//! with one phrase of twelve characters or more holds 16 MiB + 3 MiB + 1.5 MiB + 24 MiB
//! = 44.5 MiB, and the most any search holds for SQLite and the texts is 59 MiB (four
//! pieces of four characters of four bytes each). In a store whose longest text has
//! 4 KiB the same searches hold 17.6 and 24.1 MiB.
//!
//! A search ends by releasing SQLite's page cache, so an open store keeps no more
//! after a search than [`Store::retained_bytes`] says.
//!
//! Reading rows back needs all of them in memory at once, since they are returned as
//! one frame. [`Store::text_search_with`] and [`Store::vectors_with`] therefore go over
//! the matching rows twice within one read transaction: first they only count them and
//! add up what the frame will take ([`Matching::read_bytes`]: [`READ_FIXED_BYTES`]
//! once, [`READ_ROW_BYTES`] and the vector for each row, twice the bytes of its text,
//! source and group, and twice the longest text for SQLite's own copy of the text
//! being read), ask the budget for that ([`MemoryBudget::require_whole`]) and are
//! refused with the estimate and the limit when it does not fit; only then are the
//! rows read, into columns of exactly that many rows. The frame returned is the
//! caller's to count from then on.

mod compiled;
mod rows;
mod search;

use l2d_core::Label;
use l2d_core::polars::prelude::{DataType, Field, Schema, SchemaExt};

use crate::VECTOR;

pub use compiled::{fold, fold_char, index_folds_alike};

pub(crate) use compiled::Share;
pub(crate) use rows::{RowsBuilder, decode, row_bytes, row_columns};

// Named by intra-doc links only.
#[cfg(doc)]
use crate::{Store, StoreError};
#[cfg(doc)]
use l2d_core::MemoryBudget;

/// Column of the stored rows frame and of the hits frame: the identity of the log
/// ([`crate::log_id`]).
pub const ID: &str = "id";
/// Column of the hits frame: the squared L2 distance between the query vector and the
/// stored vector.
pub const DISTANCE: &str = "distance";
/// Column of the hits frame: which of the query vectors the hit belongs to, from 0.
pub const QUERY: &str = "query";

/// What a search holds of the memory limit for SQLite itself for as long as it runs:
/// the page cache of the connection ([`crate::CACHE_BYTES`]) and the statements.
///
/// Measured on the reference host in release mode (`csic_searches_measured` in
/// `tests/store_csic/csic_searches.rs`): over the 25,608 logs of HTTP CSIC 2010 with 128-dimension
/// vectors, SQLite's heap (`sqlite3_memory_highwater`) peaked at 8.4 MiB in the
/// searches without a phrase, which is the filled page cache. What the text index and
/// the reading of texts take is held on top ([`PHRASE_BYTE_BYTES`],
/// [`INDEX_TEXT_FACTOR`], [`TEXT_READ_FACTOR`]).
pub const SEARCH_FIXED_BYTES: u64 = 16 * 1024 * 1024;

/// What a search holds of the memory limit for every byte of the pieces it gives the
/// text index, whatever the stored texts are.
///
/// The index opens a reader for every trigram of a piece in every segment it consists
/// of, and each reader keeps pages of the index in memory. Measured on the reference
/// host in release mode, before the index was given pieces only: the peak of SQLite's
/// heap for one whole phrase, the start of the longest log of HTTP CSIC 2010, searched
/// in a store of its 25,608 logs (the same whether the store was filled by 1, 16 or 256
/// adds):
///
/// | Phrase, bytes | 3 | 8 | 16 | 32 | 64 | 128 | 256 | 512 | 891 |
/// |---------------|---|---|----|----|----|-----|-----|-----|-----|
/// | heap, MiB | 8.4 | 8.8 | 9.4 | 10.5 | 12.6 | 12.1 | 17.4 | 27.5 | 44.3 |
///
/// That is 40 to 70 KiB per byte on top of the page cache (8.4 MiB at most); the
/// factor is about twice the highest rate. A search now gives the index at most
/// [`MAX_INDEX_PIECES`] pieces of [`INDEX_PIECE_CHARS`] characters, 64 bytes at the
/// very most. It was measured on that one store: an index of many more segments (a
/// much larger store) was not measured.
pub const PHRASE_BYTE_BYTES: u64 = 128 * 1024;

/// How many characters of a phrase one piece for the text index has (a phrase of
/// three characters is its own piece).
///
/// Measured on the reference host (`index_piece_selectivity_measured` in
/// `tests/store_csic/text_index.rs`): 182 phrases of 24 characters cut from the logs of HTTP CSIC
/// 2010 (from the start, the middle and the end of a log), and how many of the 25,608
/// logs the index leaves to be read, by what it is given:
///
/// | Given to the index | characters | median | mean | index, ms |
/// |--------------------|------------|--------|------|-----------|
/// | the whole phrase | 24 | 346 | 4,530 | 11 |
/// | its first 4 | 4 | 4,431 | 6,861 | 0.9 |
/// | its last 4 | 4 | 14,456 | 12,812 | 1.5 |
/// | its first 8 | 8 | 609 | 5,362 | 3.6 |
/// | its last 8 | 8 | 4,609 | 11,024 | 4.1 |
/// | its first 16 | 16 | 435 | 4,676 | 7.7 |
/// | first and last 3 | 6 | 1,556 | 5,384 | 0.7 |
/// | first and last 4 | 8 | 622 | 5,163 | 1.5 |
/// | first, middle and last 3 | 9 | 495 | 4,886 | 0.9 |
/// | first, middle and last 4 | 12 | 473 | 4,751 | 1.9 |
/// | first and last 6 | 12 | 449 | 4,916 | 2.4 |
/// | first, middle and last 6 | 18 | 435 | 4,646 | 3.6 |
/// | first, middle and last 8 | 24 | 346 | 4,531 | 7.0 |
///
/// Where a piece is taken matters more than how long it is, and no single place is
/// good for every phrase; three pieces of four characters leave about as few logs as
/// sixteen characters in a row, for less memory ([`INDEX_TEXT_FACTOR`]) and less time
/// in the index.
pub const INDEX_PIECE_CHARS: usize = 4;

/// The most pieces the text index is given in one search. With several phrases every
/// phrase gets its first piece before any gets a second.
pub const MAX_INDEX_PIECES: usize = 4;

/// What a search holds of the memory limit for every character of the pieces it gives
/// the text index, per byte of the longest stored text.
///
/// For the log it is at, the index reads the list of all the places where each
/// trigram of a piece occurs in that log. In a text that repeats itself (a run of one
/// character, as an overflow payload or padding has it) a trigram occurs at every
/// place, so each list is as long as the text, and the buffer it is read into doubles
/// as it grows: a text just above a power of two takes twice its length per list.
/// Measured on the reference host in release mode (`index_piece_memory_measured` in
/// `tests/store_csic/text_index.rs`): the peak of SQLite's heap, in MiB, for pieces that occur in
/// one long text stored among 200 short ones, by the kind and length of that text and
/// by the characters given to the index:
///
/// | Long text | one piece of 3 | of 4 | of 6 | of 8 | of 16 | two of 4 | three of 4 | four of 4 |
/// |-----------|----------------|------|------|------|-------|----------|------------|-----------|
/// | one character, 64 KiB | 0.4 | 0.7 | 0.9 | 1.2 | 2.2 | 1.1 | 1.5 | 1.9 |
/// | one character, 1 MiB less 16 bytes | 2.3 | 4.3 | 6.3 | 8.3 | 16.4 | 7.3 | 10.3 | 13.3 |
/// | one character, 1 MiB | 3.3 | 7.3 | 11.3 | 15.3 | 30.4 | 13.3 | 19.3 | 25.3 |
/// | cycle of 2 characters, 1 MiB | 1.7 | 4.3 | 6.3 | 8.3 | 16.4 | 7.3 | 10.3 | 13.3 |
/// | cycle of 3 characters, 1 MiB | 1.1 | 2.4 | 3.8 | 4.8 | 8.9 | 3.9 | 5.5 | 7.0 |
/// | cycle of 16 characters, 1 MiB | 0.4 | 0.7 | 1.1 | 1.5 | 3.1 | 1.1 | 1.5 | 1.9 |
/// | one two-byte character, 1 MiB | 1.7 | 3.7 | 5.8 | 7.8 | 15.3 | 6.8 | 9.8 | 12.8 |
/// | log-like, 1 MiB | 0.3 | 0.3 | 0.4 | 0.4 | 0.8 | 0.4 | 0.5 | 0.5 |
/// | random ASCII, 1 MiB | 0.2 | 0.2 | 0.2 | 0.3 | 0.3 | 0.2 | 0.2 | 0.2 |
///
/// The worst case is a run of one single-byte character of exactly the longest length
/// a store takes (sixteen bytes less halve it): about 2 MiB for each trigram and 3 MiB
/// more for each piece, that is 7.3 MiB for one piece of four characters, 19.3 MiB
/// for three (what one long phrase is given) and 25.3 MiB for four (the most). Twice
/// the longest text for every character given covers that (8, 24 and 32 MiB: 0.91,
/// 0.80 and 0.79 used); the fixed share and [`PHRASE_BYTE_BYTES`] are held beside it,
/// and the test asserts for every search that SQLite stays within what was held.
/// A piece longer than four characters is never given; the columns for 6, 8 and 16
/// show what it would cost. Longer texts were measured before the limit of 1 MiB,
/// with the same rates up to 8 MiB (58 MiB for one piece of 8 characters).
pub const INDEX_TEXT_FACTOR: u64 = 2;

/// What a search holds of the memory limit, per byte of the longest stored text, when
/// it reads texts to compare them: once for SQLite's copy of the text being read, and
/// twice for the lower-case copy made of it for phrases that ignore case, which is
/// the most that copy can have ([`fold`]).
pub const TEXT_READ_FACTOR: u64 = 3;

/// What the budget is asked for once for a frame of rows read back, whatever its rows:
/// the first buffers of its string columns (8 KiB each) and its validity maps.
pub const READ_FIXED_BYTES: u64 = 64 * 1024;

/// The fixed part of what the budget is asked for per row that is read back: the views
/// of the five string columns (16 bytes each), the 64 characters of the id, and the
/// fixed-width values. The other part is the vector and twice the bytes of text,
/// source and group.
pub const READ_ROW_BYTES: u64 = 256;

/// Which logs a search or an export is about. Everything that is given must hold; the
/// default names every log.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Filter {
    /// Only logs with this label.
    pub label: Option<Label>,
    /// Only logs from this source, compared whole and byte for byte.
    pub source: Option<String>,
    /// Phrases the text must contain, all of them. Case is ignored (see the module
    /// description) unless `case_exact` is set. A phrase is text: no character in it
    /// has a special meaning.
    pub contains: Vec<String>,
    /// Whether the phrases of `contains` must be contained byte for byte.
    pub case_exact: bool,
    /// The whole text, byte for byte.
    pub equals: Option<String>,
}

/// How a search finds its logs ([`Store::explain`]).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Explain {
    /// Whether the text index narrows the logs.
    pub text_index: bool,
    /// The pieces of the phrases (and of the exact text) that the text index is given.
    pub index_pieces: Vec<String>,
    /// The phrases (and the exact text) of which the text index is given no piece:
    /// they are answered by reading every log the rest of the filter leaves.
    pub scanned_phrases: Vec<String>,
    /// The bytes of the longest stored text, which the share below is sized by; 0 when
    /// the search reads no text.
    pub longest_text_bytes: u64,
    /// What a search with this filter holds of the budget for SQLite and for reading
    /// texts for as long as it runs (see the module description).
    pub held_bytes: u64,
    /// SQLite's own description of how it reads the rows (`EXPLAIN QUERY PLAN`), one
    /// step per entry.
    pub steps: Vec<String>,
}

/// The logs a filter names, counted without reading them back
/// ([`Store::matching_with`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Matching {
    /// How many logs match (at most the limit given).
    pub rows: u64,
    /// What reading them back asks of the budget, beside what the search holds
    /// ([`Explain::held_bytes`]).
    pub read_bytes: u64,
}

/// The column names and types of the stored rows frame, in order: `id`, then the
/// columns of the rows frame ([`crate::rows_schema`]).
///
/// Unlike in the rows frame that is added, `text_longer_than_input` and `empty` can be
/// absent here: a store of format 1 never recorded them, and an absent value means
/// unknown, not false.
pub fn stored_schema() -> Schema {
    let mut fields = vec![Field::new(ID.into(), DataType::String)];
    fields.extend(crate::rows_schema().iter_fields());
    Schema::from_iter(fields)
}

/// The column names and types of the hits frame of [`Store::nearest`], in order:
/// `query`, `distance`, then the columns of the stored rows frame without the vector.
pub fn hits_schema() -> Schema {
    let mut fields = vec![
        Field::new(QUERY.into(), DataType::UInt32),
        Field::new(DISTANCE.into(), DataType::Float32),
    ];
    fields.extend(
        stored_schema()
            .iter_fields()
            .filter(|field| field.name().as_str() != VECTOR),
    );
    Schema::from_iter(fields)
}

/// A filter in the form the search uses.
#[derive(Debug)]
pub(crate) struct Compiled<'a> {
    /// A phrase that no stored text can hold: nothing matches.
    pub nothing: bool,
    /// The query of the text index, if it narrows the logs.
    match_query: Option<String>,
    /// The pieces in `match_query`.
    pieces: Vec<String>,
    label: Option<&'static str>,
    source: Option<String>,
    /// Phrases the text must contain byte for byte.
    exact: Vec<&'a str>,
    /// Lower-cased phrases the lower-cased text must contain: the search's own copies.
    folded: Vec<String>,
    equals: Option<&'a str>,
    /// The phrases of which the index has no piece.
    scanned: Vec<&'a str>,
}
