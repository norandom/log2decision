//! Zip archives as input (requirement 13): the log records in the entries of an
//! archive, read without unpacking it, in batches within the memory limit.
//!
//! # How an archive is read
//!
//! [`ZipInput::open`] hashes the archive file (SHA-256, one pass) and reads its
//! directory. [`ZipInput::batches`] then walks the entries in directory order, which
//! is the record order, so the result does not depend on timing. An entry is read as a
//! stream: the file, the inflater, for a gzip entry a second inflater, then lines.
//! One entry is open at a time, or several are read at once by reader threads
//! ([`ZipInputSettings::entries_at_once`], task 1.19): they inflate, split and judge
//! the lines, and the calling thread takes those lines entry by entry in directory
//! order and does everything else as with one entry at a time, so the batches, rows,
//! counts and summary are the same (`zip_input/parallel.rs` has how and what the
//! readers hold). Nothing is written anywhere unless a directory for
//! deduplication on disk is named, and then only there, under names the tool makes up;
//! an entry name is only ever a name in a report: it is never used as a path.
//!
//! An entry is read when it is a file, matches an entry pattern (when patterns are
//! given), is stored or deflated, is not encrypted, and its first 8 KiB are text: no
//! NUL byte and valid UTF-8. A gzip entry (by its first bytes, not by its name) is
//! read through and judged by its content. Every other entry is skipped with a reason
//! ([`EntrySkip`]); every entry is in the report ([`EntryReport`]).
//!
//! Lines are split and judged as the lines adapter does: `\n` or `\r\n` ends a line, a
//! byte-order mark at the start of an entry is dropped, a blank line and a line that is
//! not valid UTF-8 are skipped records. A line longer than the maximum record length is
//! a skipped record too, reported with its length; it is passed over without being
//! held. The accepted lines of a batch are parsed by Polars and checked against the
//! validation pass like those of every adapter ([`crate::input`]).
//!
//! # Batches and what they hold
//!
//! The batches are cut by the [`Batcher`]. A batch is handed out as a [`LogsFrame`] of
//! the texts that were **first seen in that batch**, in order of first occurrence; a
//! batch without a new text is not handed out. The rows of all batches, one after the
//! other, are the distinct texts of the archive in order of first occurrence, whatever
//! the batch size. `occurrences` in a batch counts the batch only; the count over the
//! whole archive is [`ZipInput::occurrences`] once the last batch is out.
//!
//! # Positions
//!
//! A position names the entry and the line: [`ArchivePosition`], packed into the `u64`
//! of `first_position` and of [`SkippedRecord::position`] as the entry's index in the
//! directory (upper 24 bits) and the 1-based line in the entry (lower 40 bits).
//! [`ArchiveSummary::locate`] gives the entry's path and the line. Positions grow in
//! record order. The first entry has index 0, so its positions are its line numbers.
//!
//! # U+FEFF
//!
//! At the very start of an entry (of the content of a gzip entry) U+FEFF is a
//! byte-order mark and is dropped, once. Anywhere else it is text: at the start of a
//! later line, inside a line, and as a second one at the start of the entry. The same
//! holds for a plain file read by the lines adapter.
//!
//! # Where this reader and other zip readers can differ
//!
//! The directory is authoritative. An entry's own header is used only to find where
//! its data starts; what it says about method, sizes and checksum is not compared with
//! the directory, and a difference shows as damage of the entry (wrong size or
//! checksum) when it is read. The end record is the last one whose comment ends at the
//! end of the file, so bytes in an archive comment that look like an end record and
//! reach the end of the file are taken for it. Entries in the directory beyond the
//! count of the end record are ignored, and so is data no directory entry points to.
//! Entries whose data overlaps are each read. A reader that trusts entry headers, or
//! picks another end record, can therefore see other content in a crafted archive.
//!
//! # Failures of the file
//!
//! A read of the archive file that fails (the disk, not the data) ends the read with
//! [`L2dError::Runtime`]; it is not reported as a damaged entry.
//!
//! # Memory
//!
//! Held for the whole read and counted against the [`MemoryBudget`]: the directory
//! (one small record and the name per entry), the readers of one entry (or of each
//! entry read at once, with the pieces of lines they hand on), the deduplication set,
//! and the skipped records. The deduplication set holds, per
//! distinct text, 128 bits of the text's SHA-256 and the occurrence count: 21 bytes per
//! slot, 24 to 48 bytes per distinct text, and while it grows the old and the new
//! table. The room for the next growth is taken off what a batch may use before the
//! batch is read. When the set, the skipped records or the directory no longer fit, the
//! read is refused with the memory needed and available (requirement 13.12, refusal
//! branch).
//!
//! # Deduplication on disk
//!
//! With a directory for it ([`ZipInput::spill_into`]) a set that can no longer grow
//! does not end the read (requirement 13.12, the branch that continues): the set is
//! frozen, the rows whose text it does not hold are written to disk, partitioned by
//! their key, and deduplicated there after the last entry (`zip_spill.rs` has the
//! method). The set is frozen when its next growth, the fixed memory of a batch and
//! the smallest batch no longer fit together. The rows handed out are the same as
//! without it, in the same order: the texts of the set during the read, the texts on
//! disk after it, each group in order of first occurrence, and every text of the set
//! was first seen before any text on disk. A frame from disk carries the occurrence
//! counts over the archive; for every row, [`ZipInput::occurrence_counts`] gives them
//! afterwards. What the caller holds beside the archive ([`ZipInput::hold_beside`])
//! counts as held from the first batch on. Still refused, with the figures: skipped
//! records or a directory that do not fit, a frozen set that leaves no room for the
//! smallest batch, and a partition on disk whose distinct keys do not fit (while the
//! archive is read, checked between batches: task 1.20). What deduplication on disk
//! is estimated to write is [`SelectedBytes::dedup_disk_bytes`]; with
//! [`ZipInput::check_disk_at_freeze`] the free disk is compared with it at the freeze.
//!
//! A read can also name its work directory without having it made
//! ([`ZipInput::spill_when_needed`]; task 1.20, remediation): until the set is frozen
//! it is the read without a directory (nothing made, no disk looked at, nothing more
//! held); at the freeze, between batches, the directory is made, the disk checked and
//! the buffers held. While a batch is held the freeze waits for its end as long as the
//! set can still grow; when it cannot, the buffers must fit the room the batch kept for
//! the set's growth, or the growth is refused as without a directory. Such a read keeps
//! no occurrence counts.
//!
//! # What a hostile archive can and cannot do
//!
//! - Sizes the directory declares are checked against the file before they are used.
//!   An entry that inflates to more than it declares is cut off at the declared size
//!   and reported as damaged; one that holds less, or fails its CRC-32, is reported as
//!   damaged when its end is reached. The records read from it until then are kept.
//! - A high compression ratio costs time, not memory: an entry is never held, only the
//!   line being read, and that only up to the maximum record length. There is no limit
//!   on the time an archive may take. A gzip entry declares no size that could be
//!   checked while it is read.
//! - Many entries, long names: the directory is charged to the budget before and while
//!   it is read, and refused when it does not fit.
//! - Directories and symbolic links are not read. Nested archives other than gzip are
//!   not read.

// These names sort in the order the blocks of `impl ZipInput` and of
// `impl ZipBatches` had when they were one, which is the declaration order
// rustdoc lists them in.
mod archive;
mod counts;
mod held;
mod parallel;
mod read;
mod report;
mod set;
mod settings;
mod stream;
mod take;

use std::cell::RefCell;
use std::collections::HashMap;
use std::fs::File;
use std::path::PathBuf;
use std::rc::Rc;
use std::sync::Arc;

use sha2::{Digest, Sha256};

use crate::error::L2dError;
use crate::input::{Accepted, PARSE_EXPANSION};
use crate::memory::{BatchPlan, Batcher, MemoryBudget};
use crate::types::SkippedRecord;
use crate::zip_directory::DirectoryEntry;
use crate::zip_spill::{Merge, Spill};

pub use crate::zip_spill::DiskDedup;

use parallel::{Piece, Readers};
use stream::{EntryLines, Judged, entry_lines, judge};

pub use crate::zip_directory::MAX_ENTRIES;
pub use counts::OccurrenceCounts;
pub use report::{
    ArchivePosition, ArchiveSummary, EntryReport, EntrySkip, FreezeDisk, SelectedBytes,
};
pub use settings::{FreezeDiskCheck, ZipInputSettings};

// Named by intra-doc links only.
#[cfg(doc)]
use crate::types::LogsFrame;

/// The maximum record length when the analyst sets none (owner decision of 2026-11-12).
pub const DEFAULT_MAX_RECORD_BYTES: u64 = 64 * 1024;
/// The largest maximum record length that can be set: what the store accepts as a text.
pub const MAX_RECORD_BYTES: u64 = 1024 * 1024;
/// The most lines of one entry: a position names the line in 40 bits.
pub const MAX_ENTRY_LINES: u64 = (1 << 40) - 1;
/// How many entries are read at once when the analyst sets nothing and the memory
/// limit has room for their readers (task 1.19).
pub const DEFAULT_ENTRIES_AT_ONCE: usize = 2;
/// The most entries that can be read at once: a bound for a busy machine (task 1.19).
pub const MAX_ENTRIES_AT_ONCE: usize = 8;

/// How many of the first bytes of an entry decide whether it is text.
const TEXT_CHECK_BYTES: usize = 8 * 1024;
/// How many bytes of the archive are hashed at a time.
const HASH_READ_BYTES: usize = 256 * 1024;
/// What the readers of one open entry are counted as, beside the record being read:
/// the buffer in front of the file and the line buffer (64 KiB each), two inflaters
/// with their 32 KiB windows, the buffer between them, and the two heads of 8 KiB.
///
/// Measured (counting allocator, `tests/zip_memory.rs`): reading an archive whose one
/// entry is a deflated gzip file with a line of 64 MiB between two short ones grows
/// the heap by 0.3 to 0.5 MiB at its peak, the 256 KiB hashing buffer of
/// [`ZipInput::open`] and the batch of two rows included; that read is counted as
/// 1.0 MiB with the default maximum record length.
const STREAM_BYTES: u64 = 512 * 1024;
/// How many times the maximum record length is held for the record being read: the
/// line buffer, which doubles as it grows, and one record in the batch beyond what the
/// batch was sized for (a batch ends with the record that fills it).
const RECORD_FACTOR: u64 = 2 + PARSE_EXPANSION as u64;
/// The bytes of one slot of the deduplication set: 16 of the key, 4 of the count, 1 of
/// the table's control byte.
const SLOT_BYTES: u64 = 21;
/// The longest reason kept for a damaged entry, in bytes.
const REASON_BYTES: usize = 300;

const BYTE_ORDER_MARK: &[u8] = b"\xef\xbb\xbf";
const GZIP_MAGIC: &[u8] = &[0x1f, 0x8b];

/// The entry being read.
struct OpenEntry {
    index: usize,
    lines: EntryLines,
    /// The lines read so far.
    line: u64,
    /// Set when a read of the archive file itself failed under the entry's readers.
    failure: FileFailure,
}

/// The message of a failed read of the archive file, shared between the reader at the
/// bottom of an entry's readers and whoever reads the entry.
type FileFailure = Rc<RefCell<Option<String>>>;

/// A reason of at most [`REASON_BYTES`] bytes.
fn short_reason(mut reason: String) -> String {
    if reason.len() > REASON_BYTES {
        let mut end = REASON_BYTES;
        while !reason.is_char_boundary(end) {
            end -= 1;
        }
        reason.truncate(end);
    }
    reason.shrink_to_fit();
    reason
}

// --- The deduplication set -----------------------------------------------------------------

/// The key of a text in the deduplication set: the first 128 bits of its SHA-256.
///
/// Two texts with the same key are taken for one text: the second is counted as an
/// occurrence of the first and is not handed out, without any notice. With a
/// cryptographic hash cut to 128 bits, finding two such texts on purpose takes about
/// 2^64 hash computations (a birthday search), and writing a text that collides with a
/// given one about 2^128; by accident the chance is negligible (about n^2 / 2^129 for
/// n texts). A fast, non-cryptographic hash would let a log line be written to collide
/// at once, which is why it is not used.
fn text_key(text: &str) -> [u8; 16] {
    let digest = Sha256::digest(text.as_bytes());
    let mut key = [0u8; 16];
    key.copy_from_slice(&digest[..16]);
    key
}

/// The most bytes the key file of deduplication on disk can take under a memory limit
/// of `limit_bytes` (a read that keeps occurrence counts, [`ZipInput::spill_into`]).
/// A key (16 bytes) is written for every text the set in memory takes, and none after
/// the set is frozen; every text takes a slot of [`SLOT_BYTES`], and the set never
/// holds more than the memory limit. A bound, not an estimate (task 1.20, review round 2).
pub fn most_key_file_bytes(limit_bytes: u64) -> u64 {
    (limit_bytes / SLOT_BYTES).saturating_mul(16)
}

/// The bytes of a hash table that holds `capacity` keys: its slots are a power of two
/// and at most seven eighths full.
pub(crate) fn table_bytes(capacity: usize) -> u64 {
    let slots: u64 = match capacity as u64 {
        0 => return 0,
        1..4 => 4,
        4..8 => 8,
        capacity => (capacity * 8 / 7).next_power_of_two(),
    };
    slots * SLOT_BYTES + 32
}

// --- The archive ---------------------------------------------------------------------------

/// A zip archive opened for reading its log records in batches.
///
/// - [`ZipInput::open`] checks the settings, hashes the file and reads the directory.
/// - [`ZipInput::batches`] reads the entries; iterate it to its end.
/// - [`ZipInput::finish`] gives the summary and the entry reports.
pub struct ZipInput {
    path: PathBuf,
    file: File,
    file_bytes: u64,
    content_sha256: String,
    patterns: Vec<glob::Pattern>,
    max_record_bytes: u64,
    /// Shared with the reader threads when entries are read at once.
    directory: Arc<Vec<DirectoryEntry>>,
    reports: Vec<EntryReport>,
    /// What directory and reports are counted as.
    directory_held: u64,
    /// The index of the next entry to open.
    next_entry: usize,
    /// Per distinct text: its key and its occurrences so far.
    counts: HashMap<[u8; 16], u32>,
    skipped: Vec<SkippedRecord>,
    /// What the skipped records and the reasons of damaged entries are counted as.
    skipped_held: u64,
    records: u64,
    plan: Option<BatchPlan>,
    /// The line buffer of the entry read last, for the next one.
    spare: Vec<u8>,
    /// Deduplication on disk, when a directory was named for it, or was made at the
    /// freeze.
    spill: Option<Spill>,
    /// The work directory to make at the freeze and the most texts the set may take,
    /// for a read that uses the disk only when it needs it
    /// ([`ZipInput::spill_when_needed`]); `None` once it is made.
    pending: Option<(PathBuf, Option<u64>)>,
    /// The free-disk check to take at the freeze, and the one that was taken.
    disk_check: Option<FreezeDiskCheck>,
    freeze_disk: Option<FreezeDisk>,
    /// What the batch being read was planned to leave held for the archive: the room
    /// for the set's growth by the batch included.
    reserved_held: u64,
    /// What the caller holds beside the archive for the whole read.
    beside: u64,
    /// How many entries the analyst asked to be read at once; `None` for the default.
    wanted_at_once: Option<usize>,
    /// How many entries are read at once: decided when the batches begin, 1 before.
    at_once: usize,
    /// How many entries the batches will open, from where they begin.
    opened_entries: u64,
}

// --- The batches ---------------------------------------------------------------------------

/// What [`ZipBatches::observe`] calls with the packed position and the text of every
/// accepted record.
pub type Observer<'a> = dyn FnMut(u64, &str) -> Result<(), L2dError> + 'a;

/// The batches of an archive: see [`ZipInput::batches`].
pub struct ZipBatches<'a> {
    input: &'a mut ZipInput,
    /// `None` once the read has ended and the plan is with the archive.
    batcher: Option<Batcher<'a>>,
    accepted: Accepted,
    current: Option<OpenEntry>,
    /// The line being read; reused.
    line: Vec<u8>,
    started: bool,
    ended: bool,
    /// The budget, back from the batcher, while the rows on disk are handed out.
    budget: Option<&'a mut MemoryBudget>,
    /// The rows on disk, merged by position, once the last entry was read.
    merge: Option<Merge>,
    /// The reader threads, while entries are read at once (task 1.19).
    readers: Option<Readers>,
    /// The entry whose lines are being taken from a reader thread.
    reading: Option<Reading>,
    /// Called with every accepted record before it is deduplicated ([`ZipBatches::observe`]).
    observer: Option<&'a mut Observer<'a>>,
}

/// The entry whose lines are being taken from a reader thread, and how far.
struct Reading {
    index: usize,
    /// The reader thread that reads it.
    reader: usize,
    piece: Piece,
    /// The next line of the piece, and where its text starts.
    at: usize,
    text_at: usize,
    /// The lines of the entry taken so far.
    line: u64,
}

#[cfg(test)]
mod tests;
