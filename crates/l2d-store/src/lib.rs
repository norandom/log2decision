//! The local store: logs with their labels and vectors in one SQLite database file,
//! `stores/<name>.db`, and its searches (requirements 5.1 to 5.7; tasks 1.8 and 1.9).
//!
//! A store holds the vectors of exactly one encoder identity, written to its `meta`
//! table when it is created. [`Store::add`] takes the identity of the encoder that
//! produced the vectors it is given and refuses another one, naming both
//! ([`StoreError::IdentityMismatch`]).
//!
//! Beside the identity a store records the release of the AMD runtime its vectors were
//! made under (task 2.7): the provider compiles the model per release and the vectors
//! differ between releases. Whoever hands vectors to a store, to add or to compare, says
//! where they are from ([`VectorOrigin`]: the identity, and the release if they were made
//! by the AMD runtime); vectors of another release are refused, naming both
//! ([`StoreError::ReleaseMismatch`]), and encoding the logs again under one release is
//! the way out. Vectors without a release (made elsewhere) and vectors with one are kept
//! apart in both directions. An origin is always stated: [`VectorOrigin::made_under`] or
//! [`VectorOrigin::without_release`], nothing converts into one silently. The store
//! asks for it wherever vectors go in or come out to be compared: [`Store::add`],
//! [`Store::begin_fill`], [`Store::nearest`] and [`Store::vectors`].
//!
//! Everything is synchronous and in this process: SQLite is compiled in, there is no
//! background service and no asynchronous runtime. At rest a store is its one file.
//!
//! # Rows
//!
//! Logs are handed to the store as a Polars frame, the store rows frame
//! ([`rows_schema`], built from a logs frame by [`rows_frame`]):
//!
//! | Column | Type | Null | Content |
//! |--------|------|------|---------|
//! | `text` | String | no | the log text |
//! | `source` | String | no | where the log came from |
//! | `occurrences` | UInt32 | no | how often the text occurred, at least 1 |
//! | `label` | String | no | `good`, `bad` or `unknown` |
//! | `group` | String | yes | the group key |
//! | `truncated` | Boolean | no | the part of the text the encoder reads was cut |
//! | `text_longer_than_input` | Boolean | no | the whole text is longer than the encoder's input |
//! | `empty` | Boolean | no | no byte other than padding reached the model |
//! | `vector` | List(Float32) | no | the vector, exactly `dimension` finite values |
//!
//! The three flags are what the encoder says about its input for the log
//! ([`LogFlags`]; requirement 1.5 for the first two). They are stored per log and come
//! back with every stored row and every hit. A store of format 1 (see [`sqlite`]) has
//! the first only: the two others come back as absent values there, which means
//! unknown, not false.
//!
//! The store derives the identity of a log itself: [`log_id`], the SHA-256 of source
//! and text. Adding a log whose id is stored already adds its occurrences to the stored
//! row and leaves text, label, group, flags and vector of that row as they are. The
//! encoder revision of a row is that of the store.
//!
//! An add is all or nothing: it is one database transaction, and a row that cannot be
//! stored, a refusal or a failure part-way leaves the store as it was. Several adds
//! that belong together (the batches of one encoding run) go into one transaction
//! through a [`Fill`] ([`Store::begin_fill`]): it is committed as a whole, and dropped
//! without a commit, or after an add that failed, it leaves the store as it was before
//! the first of its adds.
//!
//! The schema of the database file is described in [`sqlite`].
//!
//! # Memory (requirement 12)
//!
//! [`Store::add_with`] walks the frame in batches sized by the caller's
//! [`MemoryBudget`] and reads the free memory again before each one. The Rust side
//! keeps nothing per row: a row is bound to the insert statement straight from the
//! frame's buffers. SQLite's side needs two things beside the caller's frame, and the
//! add holds both of the budget for as long as it runs (its own share,
//! [`AddReport::held_bytes`]):
//!
//! - the memory of the database connection, whatever the rows are
//!   ([`ADD_FIXED_BYTES`]);
//! - the memory the text index takes to index one text, which grows with the length of
//!   that text: [`ADD_TEXT_FACTOR`] bytes for every byte of the longest text of the
//!   frame. It is taken from the longest text of the whole frame, not of each batch,
//!   so that an add that cannot fit is refused before anything is written. A text
//!   longer than [`MAX_TEXT_BYTES`] is not stored at all.
//!
//! While a [`Fill`] is open, SQLite keeps between its adds what the adds took (the
//! pages of the open transaction up to [`CACHE_BYTES`], and the table of the text
//! index): the caller of a fill keeps [`Store::add_share_bytes`] for the longest text
//! of the whole fill held between the adds, and each add of the fill asks for its own
//! share on top of what the caller holds while it runs, as an add on its own does.
//! What a long transaction writes goes to the file as the page cache fills, so the
//! heap does not grow with the number of rows of a fill.
//!
//! An add on its own and a fill end, whatever their outcome, by giving SQLite's memory
//! back, so that an open store keeps no more than [`IDLE_BYTES`] between them
//! ([`Store::retained_bytes`]):
//! the page cache is released, and when a text longer than [`RELEASE_TEXT_BYTES`] was
//! indexed the connection is closed and opened again, because the text index keeps a
//! table sized for the longest text it has indexed for as long as its connection
//! lives. Up to that length the table stays, and later adds on the same open store
//! count that earlier text in their own share.
//!
//! For each batch the budget is also asked for one further copy of its rows
//! ([`ADD_ROW_BYTES`] more per row), which is above what was measured. The frame itself
//! is the caller's and is not counted here: a caller that holds a frame passes the
//! budget it holds it under ([`Store::add`] does not see it), and a caller with more
//! logs than its budget allows in one frame adds them frame by frame.
//!
//! # Searching and reading rows back
//!
//! [`query`] holds the search by text, label and source and the reading of rows
//! ([`Store::text_search`], [`Store::vectors`], [`Filter`]); [`vector`] holds the exact
//! search by vector ([`Store::nearest`]), which refuses a query vector of another
//! encoder identity as [`Store::add`] does. Rows come back as Polars frames too
//! ([`stored_schema`], [`hits_schema`]). Searches change nothing in the store, hold
//! their own share of the caller's memory budget while they run, and leave an open
//! store at the level [`Store::retained_bytes`] reports.

pub mod marks;
pub mod query;
pub mod sqlite;
pub mod vector;

// The blocks of `impl Store` that were this file's own are in `open`, `state`,
// `transaction` and `write`, in that order. rustdoc lists the blocks of a type in
// the order of the `mod` lines, these after those of the modules above, so these
// names sort in the order of the blocks. They stay a group of their own: sorted
// among the `pub mod` lines by rustfmt, `open` would come before `query`.
mod error;
mod open;
mod rows;
mod state;
mod transaction;
mod write;

use std::path::{Path, PathBuf};

use l2d_core::{EncoderIdentity, LogsFrame};
use rusqlite::Connection;

pub use error::StoreError;
pub use marks::{CONTENT_HASH_SQL, SEQ, TEXT_BATCH_SQL};
pub use query::{
    DISTANCE, Explain, Filter, ID, INDEX_PIECE_CHARS, INDEX_TEXT_FACTOR, MAX_INDEX_PIECES,
    Matching, PHRASE_BYTE_BYTES, QUERY, READ_FIXED_BYTES, READ_ROW_BYTES, SEARCH_FIXED_BYTES,
    TEXT_READ_FACTOR, fold, fold_char, hits_schema, index_folds_alike, stored_schema,
};
pub use rows::{LogFlags, log_id, rows_frame, rows_schema};
pub use sqlite::{
    APPLICATION_ID, CACHE_BYTES, MAX_RELEASE_BYTES, OLDEST_SCHEMA_VERSION, SCHEMA_VERSION,
};
pub use transaction::{AddReport, Fill};
pub use vector::{NEAREST_ROW_BYTES, Nearest};

// Named by intra-doc links only.
#[cfg(doc)]
use l2d_core::MemoryBudget;

/// The longest store name, in bytes.
pub const MAX_NAME_BYTES: usize = 64;

/// Column of the rows frame: the log text.
pub const TEXT: &str = LogsFrame::TEXT;
/// Column of the rows frame: where the log came from.
pub const SOURCE: &str = "source";
/// Column of the rows frame: how often the text occurred.
pub const OCCURRENCES: &str = LogsFrame::OCCURRENCES;
/// Column of the rows frame: `good`, `bad` or `unknown`.
pub const LABEL: &str = LogsFrame::LABEL;
/// Column of the rows frame: the group key.
pub const GROUP: &str = LogsFrame::GROUP;
/// Column of the rows frame: the part of the text the encoder reads was cut
/// ([`LogFlags::truncated`]).
pub const TRUNCATED: &str = "truncated";
/// Column of the rows frame: the whole text is longer than the encoder's input
/// ([`LogFlags::text_longer_than_input`]).
pub const TEXT_LONGER_THAN_INPUT: &str = "text_longer_than_input";
/// Column of the rows frame: no byte other than padding reached the model
/// ([`LogFlags::empty`]).
pub const EMPTY: &str = "empty";
/// Column of the rows frame: the vector.
pub const VECTOR: &str = "vector";

/// What an add holds of the memory limit for as long as it runs, beside the caller's
/// frame and whatever its texts are: the page cache of the connection
/// ([`CACHE_BYTES`]) and what SQLite needs on top while a transaction is written.
///
/// Measured on the reference host (`tests/store_csic/add.rs`): adding the 25,608 distinct
/// logs of HTTP CSIC 2010 (the longest text has 891 bytes) with 128-dimension
/// vectors in one transaction, which writes a file of 45.7 MiB, SQLite's own heap
/// (`sqlite3_memory_highwater`) peaked at 8.5 MiB. It does not grow with the number of
/// rows, because SQLite writes changed pages to the file once the cache is full. It
/// does grow with the length of the longest text: see [`ADD_TEXT_FACTOR`].
pub const ADD_FIXED_BYTES: u64 = 16 * 1024 * 1024;

/// What an add holds of the memory limit, on top of [`ADD_FIXED_BYTES`], for every byte
/// of the longest text of the frame.
///
/// The text index (FTS5 with the `trigram` tokenizer) builds the entry of one text
/// whole in memory before it writes it, and that takes memory for every trigram of
/// the text that it has not met in that text before, on top of SQLite's copies of the
/// text. What one text took is given back before the next, so the longest text
/// decides, not the sum and not the average. The worst case is a text of single-byte
/// characters in which no trigram repeats; a log line, which repeats most of its
/// trigrams, takes a twentieth of that. The factor is set for the worst case, because
/// the store does not know which kind a text is: for long ordinary texts it asks for
/// far more than is used.
///
/// Measured on the reference host in release mode (`long_texts_measured` in
/// `tests/store_csic/text_heap.rs`): the peak of SQLite's heap (`sqlite3_memory_highwater`) when
/// one long text is added among 200 short ones, in bytes per byte of the long text.
///
/// | Text | 64 KiB | 256 KiB | 1 MiB | 8 MiB |
/// |------|--------|---------|-------|-------|
/// | request lines, as in a log | 15 | 8 | 7 | 6 |
/// | random printable ASCII (90 symbols) | 151 | 107 | 42 | 12 |
/// | random two-byte characters | 93 | 88 | 80 | 76 |
/// | ASCII counting upwards, few trigrams repeat below 1 MiB | 170 | 157 | 114 | 22 |
///
/// These round lengths are not the worst case. The index doubles its table of slots
/// when the distinct trigrams of a text pass a power of two, so the heap steps up
/// just above one. Texts in which no trigram repeats at all (single-byte characters,
/// from a De Bruijn sequence), just below and just above such a step:
///
/// | Trigrams | 2^16 - 64 | 2^16 + 64 | 2^18 - 64 | 2^18 + 64 | 2^19 + 64 | 1,030,301 | 2^20 + 64 |
/// |----------|-----------|-----------|-----------|-----------|-----------|-----------|-----------|
/// | heap, bytes per byte of text | 171 | 186 | 168 | 184 | 181 | 153 | 177 |
/// | heap as a part of the share held | 0.38 | 0.42 | 0.66 | 0.72 | 0.81 | 0.73 | 0.85 |
///
/// So the worst case is about 186 bytes of heap per byte of text, which the factor
/// exceeds by 3 %; the rest of the margin is in [`ADD_FIXED_BYTES`], of which a filled
/// page cache leaves 7.5 MiB. The most that was measured of a share held is 0.85 (a
/// text of 1,066,985 bytes with 2^20 + 64 trigrams, in a small database); with a
/// filled page cache that would be about 0.89. There are 1,030,301 trigrams of
/// single-byte characters that differ after case folding, so a longer text cannot
/// stay at this rate: random ASCII levels off once its 729,000 possible trigrams are
/// used up, and text of multi-byte characters, which does not level off, has one
/// trigram for two bytes or more (607 MiB for 8 MiB of text). Sixteen texts of 1 MiB
/// take what one takes and at most 7 MiB more; eight texts without a repeat of
/// 2^18 + 64 trigrams each use 0.77 of the share against 0.72 for one. That test
/// asserts, for every length up to [`MAX_TEXT_BYTES`] of the four kinds above and for
/// the texts without a repeat, that the add's own share covers SQLite's heap. The
/// columns for 8 MiB and for 2^20 + 64 trigrams (a text of 1,066,985 bytes) were
/// measured before the limit came down to 1 MiB; such texts are refused now.
pub const ADD_TEXT_FACTOR: u64 = 192;

/// The longest text a store takes, in bytes. A longer one is refused
/// ([`StoreError::InvalidRows`], naming the row and this limit) before anything is
/// written.
///
/// The limit is 1 MiB (owner decision of 2026-11-12; it was 8 MiB before). What a store
/// holds of the memory limit grows with its longest text, in adds and in searches, and
/// at 8 MiB that was out of proportion: an add held `ADD_TEXT_FACTOR * 8 MiB` = 1.5 GiB,
/// and a search for a phrase had to hold tens of mebibytes per character it gave the
/// text index (see [`query`]). At 1 MiB an add holds at most 16 MiB + 192 MiB = 208
/// MiB. 1 MiB is also the default longest record of the input layer.
///
/// Up to this length the memory of the text index is measured for every kind of text
/// in the table at [`ADD_TEXT_FACTOR`], and checked again by every run of that test.
/// The figures given there and elsewhere for longer texts were measured while such
/// texts were still stored.
pub const MAX_TEXT_BYTES: u64 = 1024 * 1024;

/// The most of SQLite's memory an open store keeps between adds, as long as every add
/// could give back what it took (see [`Store::retained_bytes`]).
///
/// Three things are in it, measured on the reference host in release mode
/// (`retained_memory_measured` in `tests/store_csic/text_heap.rs`): the connection itself with
/// its schema and the statements of the text index, 0.09 to 0.13 MiB; no page cache,
/// which is released at the end of every add; and the table of the text index for the
/// longest text indexed since the connection was opened, which is at most 32 bytes per
/// byte of that text and so at most 0.5 MiB for a text of [`RELEASE_TEXT_BYTES`].
pub const IDLE_BYTES: u64 = 1024 * 1024;

/// The longest text after which a store keeps its connection. When an add has indexed
/// a longer one, the connection is closed and opened again at the end of the add.
///
/// The text index (FTS5) keeps a hash table in memory for the text it is indexing. Its
/// entries are freed when the text is written, but its table of slots is not: it has
/// grown to two to four slots of 8 bytes for every distinct trigram of the longest text
/// so far, and SQLite keeps it at that size until the connection is closed. Nothing
/// else gives it back (measured: `PRAGMA shrink_memory` releases the page cache only,
/// and releasing prepared statements releases nothing). After one text of 8 MiB of
/// two-byte characters (stored before the limit of 1 MiB) that table was 64 MiB; after
/// a text of 1 MiB in which no trigram
/// repeats, 32 MiB. Opening the connection again takes 2 to 3 ms.
pub const RELEASE_TEXT_BYTES: u64 = 16 * 1024;

/// What the table of the text index can keep per byte of the longest text indexed on a
/// connection: four slots of 8 bytes for each trigram, one trigram per byte at most.
pub const RETAINED_TEXT_FACTOR: u64 = 32;

/// The fixed part of the memory the budget is asked for per row of a batch; the other
/// part is the size of the row in the frame.
pub const ADD_ROW_BYTES: u64 = 256;

/// Where vectors are from: the encoder that produced them and, for vectors made by the
/// AMD runtime through this tool, the release of that runtime.
///
/// Every caller states which of the two it is, with one of the two constructors:
/// nothing converts into an origin, so that "no release" is never meant by default.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VectorOrigin<'a> {
    pub identity: &'a EncoderIdentity,
    pub runtime_release: Option<&'a str>,
}

impl<'a> VectorOrigin<'a> {
    /// Vectors of the encoder `identity`, made under the AMD runtime release `release`
    /// (`SessionInfo::runtime_release` of the encoder session).
    pub fn made_under(identity: &'a EncoderIdentity, release: &'a str) -> Self {
        Self {
            identity,
            runtime_release: Some(release),
        }
    }

    /// Vectors of the encoder `identity` that were not made by the AMD runtime through
    /// this tool, so that no release is known for them: the synthetic vectors of tests,
    /// vectors brought in from another tool, the vectors of a store of format 1. They
    /// and vectors of a release are kept apart in both directions.
    pub fn without_release(identity: &'a EncoderIdentity) -> Self {
        Self {
            identity,
            runtime_release: None,
        }
    }
}

fn failed(what: &str, path: &Path, detail: impl std::fmt::Display) -> StoreError {
    StoreError::Failed {
        detail: format!("{what} {}: {detail}", path.display()),
    }
}

/// One store: an open database file.
#[derive(Debug)]
pub struct Store {
    connection: Connection,
    name: String,
    path: PathBuf,
    meta: sqlite::Meta,
    /// The format of the file when it was created or opened.
    format: u32,
    /// The longest text indexed on this connection since it was opened: the text index
    /// keeps a table of that size (see [`RELEASE_TEXT_BYTES`]).
    indexed_text_bytes: u64,
}
