//! One bounded local investigation: an immutable scope over a file, selected archive
//! entries or a store, and the relation between its distinct originals and their
//! occurrences (triager requirements 1.1, 1.2, 1.3 and 6.2).
//!
//! A scope is opened by reading its source once with the existing readers, under the
//! existing host lease and memory budget. What it binds is in [`ScopeBinding`]: the
//! source identity and revision, the entry filter, the reader interpretation, the path
//! that policy query IDs are derived from, and a digest of the relation itself. The
//! handle is the SHA-256 of that binding, so another revision, filter or
//! interpretation is another scope.
//!
//! Every accepted distinct original is one row of the relation (`index.rs`): its first
//! native position, its native identity and its exact occurrence count. Existing
//! selection, score and policy keys are resolved to those rows in `join.rs`, after
//! the artifact's own source was compared with the binding.
//!
//! A scope-local record ID ([`OriginalId`]) is the first native position of the
//! original: the record number of a file, the packed entry and line of an archive, the
//! `seq` of a stored log. It does not depend on batch sizes, on how many entries are
//! read at once, or on whether deduplication or the relation went to disk.
//!
//! The existing readers keep the first position and the total of an original, not the
//! position of each repeat. A scope therefore locates an original by its first
//! occurrence and states its exact count; listing every repeat takes another admitted
//! pass over the source (design.md, "What the foundation already supplies").

mod index;
mod join;
mod manifest;
mod open;
mod source;

// Declared last: rustdoc lists the blocks of `impl Scope` in declaration order, and the
// methods of `lookup` came after those of `open` when they were one block.
mod lookup;

use std::path::PathBuf;

use l2d_core::{L2dError, MarkedSource};
use serde::Serialize;

use index::{ID_BYTES, Index, KEY_BYTES};
pub(crate) use index::{read_at, write_at};
use l2d_core::zip_input::{DiskDedup, SelectedBytes};

pub use join::{JOIN_FIXED_BYTES, JoinError, JoinReport, NativeKey};
pub use manifest::{ManifestScorer, ScoreManifest};

use source::{completeness, finish, hash_file, refused, spool_logs, spool_stored};

pub use source::{archive_summary_bytes, input_summary_bytes};

/// What opening a scope holds beside its reader: the two write buffers of the
/// relation, the rows its tables are built from at a time, the buffer the archive is
/// hashed with again, and the identities and reasons in flight.
pub const SCOPE_FIXED_BYTES: u64 = 1024 * 1024;

const BINDING_VERSION: u32 = 1;
/// The most distinct reasons for skipped records a scope keeps apart.
const MAX_REASONS: usize = 16;
const OTHER_REASONS: &str = "other reasons";

/// Where the relation of a scope is kept once its source is read.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum IndexPlacement {
    /// In memory when the budget admits all of it, on disk otherwise.
    #[default]
    MemoryWhenAdmitted,
    /// In the work directory.
    Disk,
}

/// How a scope is opened.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ScopeSettings {
    /// The directory the scope writes into: absent or empty, and removed with the
    /// scope as far as the scope made it.
    pub work_dir: PathBuf,
    pub index: IndexPlacement,
    /// For an archive: the most distinct texts deduplication keeps in memory before it
    /// goes on on disk; `None` leaves that to the memory limit.
    pub dedup_set_texts: Option<u64>,
    /// The free disk space to compare with in place of the operating system's figure.
    pub free_disk_bytes: Option<u64>,
}

impl ScopeSettings {
    pub fn new(work_dir: impl Into<PathBuf>) -> Self {
        Self {
            work_dir: work_dir.into(),
            index: IndexPlacement::default(),
            dedup_set_texts: None,
            free_disk_bytes: None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SourceKind {
    File,
    Archive,
    Store,
}

impl SourceKind {
    pub fn as_str(self) -> &'static str {
        match self {
            SourceKind::File => "file",
            SourceKind::Archive => "archive",
            SourceKind::Store => "store",
        }
    }
}

/// What [`Scope::from_retained`] hands its feed: takes one retained original, its
/// record ID, its native identity and its occurrences.
pub(crate) type RetainedPush<'a> =
    &'a mut dyn FnMut(u64, &[u8; ID_BYTES], u32) -> Result<(), L2dError>;

/// The scope-local record ID of a distinct original: its first native position.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct OriginalId(pub u64);

/// Where an original was first read, in its source's own terms.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Locator {
    /// The logical record of a file as its adapter numbers it; not a physical line.
    FileRecord { position: u64 },
    /// The index of the entry in the archive's directory and the 1-based line in it.
    ArchiveLine { entry: u32, line: u64 },
    /// The row of a stored log.
    StoreRow { seq: i64 },
}

/// The native identity of an original: `l2d_store::log_id` of the source and the
/// text. For a file or an archive that is the ID a policy gives the query; for a store
/// it is the stored log's ID.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub struct NativeId(pub(crate) [u8; ID_BYTES]);

impl NativeId {
    /// The 64 lower-case hexadecimal characters the producers write.
    pub fn to_hex(&self) -> String {
        const HEX: &[u8; 16] = b"0123456789abcdef";
        let mut text = String::with_capacity(2 * ID_BYTES);
        for byte in self.0 {
            text.push(char::from(HEX[usize::from(byte >> 4)]));
            text.push(char::from(HEX[usize::from(byte & 0x0f)]));
        }
        text
    }

    /// `None` unless `text` is 64 lower-case hexadecimal characters.
    pub(crate) fn from_hex(text: &str) -> Option<Self> {
        let text = text.as_bytes();
        if text.len() != 2 * ID_BYTES {
            return None;
        }
        let digit = |byte: u8| match byte {
            b'0'..=b'9' => Some(byte - b'0'),
            b'a'..=b'f' => Some(byte - b'a' + 10),
            _ => None,
        };
        let mut id = [0u8; ID_BYTES];
        for (byte, [high, low]) in id.iter_mut().zip(text.as_chunks::<2>().0) {
            *byte = digit(*high)? << 4 | digit(*low)?;
        }
        Some(Self(id))
    }
}

impl std::fmt::Debug for NativeId {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.to_hex())
    }
}

/// One distinct original of a scope with what locates and counts it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Original {
    pub id: OriginalId,
    /// The first occurrence.
    pub first: Locator,
    /// How often the text occurred in the scope, the first occurrence included.
    pub occurrences: u64,
    pub native_id: NativeId,
}

/// What a count of [`ScopeCompleteness`] counts.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Unit {
    Records,
    Entries,
}

/// How many records or entries were left out for one reason.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct CountReason {
    pub unit: Unit,
    pub count: u64,
    pub reason: String,
}

/// What a scope covers of its source. A record or entry that was left out has no
/// original and so no record ID; it is counted here.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct ScopeCompleteness {
    /// Nothing selected was skipped, unsupported or left unread.
    pub complete: bool,
    /// Records read from the source, the skipped ones included.
    pub records_scanned: u64,
    /// Records accepted: the occurrences of the originals.
    pub occurrences: u64,
    /// Distinct originals.
    pub originals: u64,
    /// Records that could not be read.
    pub skipped_records: u64,
    /// Archive entries read to their end.
    pub entries_read: u64,
    /// Archive entries that are damaged or were not reached.
    pub entries_incomplete: u64,
    /// Archive entries the reader cannot read: not text, encrypted, another
    /// compression method, a nested archive, a link.
    pub entries_unsupported: u64,
    /// Archive entries outside the entry filter, and directories.
    pub entries_excluded: u64,
    /// The counts of what was left out, by unit and reason. At most 16 reasons for
    /// records are kept apart; the rest are counted together.
    pub reasons: Vec<CountReason>,
}

/// What a scope handle binds.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct ScopeBinding {
    pub version: u32,
    /// The source identity, its revision, the entry filter and the reader
    /// interpretation, as the existing artifacts record them.
    pub source: MarkedSource,
    /// The path spelling policy query IDs are derived from; `None` for a store.
    pub policy_id_source: Option<String>,
    /// A digest over every original's position, identity and count.
    pub relation: String,
    pub originals: u64,
    pub occurrences: u64,
}

/// An immutable scope: see the module description.
pub struct Scope {
    handle: String,
    binding: ScopeBinding,
    kind: SourceKind,
    completeness: ScopeCompleteness,
    dedup: Option<DiskDedup>,
    archive_readers: Option<usize>,
    selected: Option<SelectedBytes>,
    retained: u64,
    index: Index,
}

/// A run of rows of a scope's relation, read at once: the positions and occurrence
/// counts of up to [`RowBlock::ROWS`] originals in the order of their record IDs.
pub(crate) struct RowBlock {
    keys: Vec<u8>,
    counts: Vec<u8>,
    first: u64,
    rows: usize,
}

impl RowBlock {
    pub(crate) const ROWS: u64 = 1_024;
    /// What a block takes in memory.
    pub(crate) const BYTES: u64 = Self::ROWS * (KEY_BYTES + 4);

    pub(crate) fn new() -> Self {
        Self {
            keys: vec![0u8; (Self::ROWS * KEY_BYTES) as usize],
            counts: vec![0u8; (Self::ROWS * 4) as usize],
            first: 0,
            rows: 0,
        }
    }

    /// The record ID of `row`, which the block holds with its positions.
    pub(crate) fn position(&self, row: u64) -> u64 {
        let at = (row - self.first) as usize * KEY_BYTES as usize;
        debug_assert!(row - self.first < self.rows as u64);
        u64::from_le_bytes(self.keys[at..at + 8].try_into().expect("8 bytes"))
    }

    /// The occurrences of `row`, which the block holds.
    pub(crate) fn occurrences(&self, row: u64) -> u64 {
        let at = (row - self.first) as usize * 4;
        debug_assert!(row - self.first < self.rows as u64);
        u64::from(u32::from_le_bytes(
            self.counts[at..at + 4].try_into().expect("4 bytes"),
        ))
    }
}

impl std::fmt::Debug for Scope {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Scope")
            .field("handle", &self.handle)
            .field("binding", &self.binding)
            .field("completeness", &self.completeness)
            .field("index_on_disk", &self.index.on_disk())
            .finish()
    }
}
