//! What a read reports: why an entry was not read, or not to its end (`EntrySkip`), the
//! report of each entry, the summary of the archive with the entry and line a position
//! names, the position of a record in an archive, the free-disk check taken at the
//! freeze, and what the entries to be opened declare (`SelectedBytes`).

use std::fmt;
use std::path::PathBuf;

use serde::{Deserialize, Serialize};

use crate::types::InputSummary;
use crate::zip_spill::estimated_disk_bytes;

use super::MAX_ENTRY_LINES;

// Named by intra-doc links only.
#[cfg(doc)]
use super::{MAX_ENTRIES, ZipInput};
#[cfg(doc)]
use crate::types::SkippedRecord;

/// Why an entry was not read, or not to its end.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EntrySkip {
    /// Its first 8 KiB hold a NUL byte or are not valid UTF-8.
    NotText,
    Encrypted,
    /// Compressed with a method other than deflate; the method's number.
    UnsupportedMethod(u16),
    /// An archive or compressed file other than gzip, or a gzip file that holds one.
    NestedArchive,
    /// Patterns were given and none matches its path.
    NoPatternMatch,
    /// Its header, its data or its checksum is wrong; reading stopped where that was
    /// found. [`EntryReport::records`] says how many records were read until then;
    /// they are kept.
    Damaged(String),
    Directory,
    /// A symbolic link.
    Link,
    /// The read ended before the end of this entry (a refusal, or the caller stopped).
    NotReached,
}

impl fmt::Display for EntrySkip {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            EntrySkip::NotText => f.write_str("not text"),
            EntrySkip::Encrypted => f.write_str("encrypted"),
            EntrySkip::UnsupportedMethod(method) => {
                write!(f, "compression method {method} is not supported")
            }
            EntrySkip::NestedArchive => f.write_str("nested archive"),
            EntrySkip::NoPatternMatch => f.write_str("matches no entry pattern"),
            EntrySkip::Damaged(reason) => write!(f, "damaged: {reason}"),
            EntrySkip::Directory => f.write_str("directory"),
            EntrySkip::Link => f.write_str("symbolic link"),
            EntrySkip::NotReached => f.write_str("not reached"),
        }
    }
}

/// One entry of the archive: its path, the records read from it (skipped records
/// included), and why it was not read, or `None` when it was read to its end.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EntryReport {
    /// The entry's name in the archive, with replacement characters where it is not
    /// UTF-8. Data, never a path that is opened.
    pub path: String,
    pub records: u64,
    pub skipped: Option<EntrySkip>,
}

/// What was read from an archive (requirements 13.3 and 13.13).
///
/// `input` is the summary of the archive as one input: its path, the SHA-256 of the
/// archive file, the records of all entries, the distinct texts, and the skipped
/// records with packed positions ([`ArchivePosition`]). `entries` has one report per
/// directory entry, in directory order; the records of the entries add up to
/// `input.records`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ArchiveSummary {
    pub input: InputSummary,
    pub entries: Vec<EntryReport>,
}

impl ArchiveSummary {
    /// The entry path and the 1-based line a position names; `None` when the position
    /// names no entry of this archive.
    pub fn locate(&self, position: u64) -> Option<(&str, u64)> {
        let position = ArchivePosition::unpack(position);
        self.entries
            .get(position.entry as usize)
            .map(|entry| (entry.path.as_str(), position.line))
    }

    /// The entries that were read to their end.
    pub fn read(&self) -> impl Iterator<Item = &EntryReport> {
        self.entries.iter().filter(|entry| entry.skipped.is_none())
    }

    /// The damaged entries (requirement 13.6: a command reports them and exits with a
    /// non-zero status).
    pub fn damaged(&self) -> impl Iterator<Item = &EntryReport> {
        self.entries
            .iter()
            .filter(|entry| matches!(entry.skipped, Some(EntrySkip::Damaged(_))))
    }
}

/// The position of a record in an archive: the index of its entry in the directory and
/// the 1-based line in the entry.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub struct ArchivePosition {
    /// Below [`MAX_ENTRIES`].
    pub entry: u32,
    /// At most [`MAX_ENTRY_LINES`].
    pub line: u64,
}

impl ArchivePosition {
    const LINE_BITS: u32 = 40;

    /// The position as the `u64` of `first_position` and [`SkippedRecord::position`].
    pub fn pack(self) -> u64 {
        u64::from(self.entry) << Self::LINE_BITS | (self.line & MAX_ENTRY_LINES)
    }

    pub fn unpack(position: u64) -> Self {
        Self {
            entry: (position >> Self::LINE_BITS) as u32,
            line: position & MAX_ENTRY_LINES,
        }
    }
}

/// The free-disk check that was taken at the freeze.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FreezeDisk {
    /// The work directory whose volume was looked at.
    pub directory: PathBuf,
    /// The free space of that volume at the freeze.
    pub free_bytes: u64,
    /// What the run was estimated to need there: deduplication on disk, and what was
    /// named beside it.
    pub estimated_bytes: u64,
}

/// What the entries that will be opened declare: see [`ZipInput::selected_bytes`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SelectedBytes {
    pub entries: u64,
    /// Their bytes in the archive.
    pub packed: u64,
    /// Their bytes unpacked, as the directory declares them.
    pub unpacked: u64,
}

impl SelectedBytes {
    /// What deduplication on disk is estimated to write for these entries, in bytes:
    /// their unpacked bytes, and the 32 bytes a row on disk takes beside its text for
    /// as many rows as records of 6 bytes would make of them.
    ///
    /// It is an estimate, not a bound: the rows of an archive are not known before it
    /// is read (records shorter than 6 bytes on average take more), a gzip entry
    /// declares its compressed size only, and a text is written once per batch it
    /// occurs in. For logs it is high: a text that the set in memory holds is not
    /// written at all.
    pub fn dedup_disk_bytes(&self) -> u64 {
        estimated_disk_bytes(self.unpacked)
    }
}
