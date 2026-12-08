//! The directory of a zip archive: the end record, the zip64 end record, the central
//! directory entries, and where the data of an entry starts.
//!
//! This is the tool's own reader, not the `zip` crate's (deviation from the task text,
//! see the task notes). The crate reads the whole directory into memory before the
//! caller sees an entry, sizes that allocation from the entry count the archive
//! declares, and falls back to earlier end records when the last one does not parse;
//! none of that can be held to a memory limit from outside. Here every figure an
//! archive declares is checked against the file before it is used, nothing is allocated
//! from a declared figure before it is charged to the [`MemoryBudget`], and the
//! directory is refused when it does not fit.
//!
//! What is read: single-part archives, with or without zip64 records, whose directory
//! is where the end record says. Archives with data in front that shifts all offsets
//! (self-extracting archives) are not read: their entries are reported as damaged.
//!
//! Everything in an archive is data. Entry names are never used as paths.

mod read;

use std::io::{Read, Seek, SeekFrom};
use std::path::Path;

use crate::error::L2dError;

pub(crate) use read::read_directory;

// Named by intra-doc links only.
#[cfg(doc)]
use crate::memory::MemoryBudget;

const END_SIGNATURE: &[u8] = b"PK\x05\x06";
const END64_LOCATOR_SIGNATURE: &[u8] = b"PK\x06\x07";
const END64_SIGNATURE: &[u8] = b"PK\x06\x06";
const CENTRAL_SIGNATURE: &[u8] = b"PK\x01\x02";
const LOCAL_SIGNATURE: &[u8] = b"PK\x03\x04";

const END_BYTES: usize = 22;
const END64_LOCATOR_BYTES: usize = 20;
const END64_BYTES: usize = 56;
const CENTRAL_BYTES: usize = 46;
const LOCAL_BYTES: usize = 30;
/// The longest comment an end record can carry.
const MAX_COMMENT_BYTES: usize = u16::MAX as usize;

/// The most entries of an archive the tool reads: a position names the entry in 24 bits
/// ([`crate::zip_input::ArchivePosition`]).
pub const MAX_ENTRIES: u64 = 1 << 24;

/// What kind of thing an entry is.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum EntryKind {
    File,
    Directory,
    /// A symbolic link: its content is the path it points to, not log text.
    Link,
}

/// One entry as the directory describes it. Its name is kept beside it, by index.
#[derive(Debug, Clone)]
pub(crate) struct DirectoryEntry {
    pub method: u16,
    pub flags: u16,
    pub crc32: u32,
    pub compressed_size: u64,
    pub size: u64,
    /// Where the entry's own header starts in the file.
    pub header_at: u64,
    pub kind: EntryKind,
}

impl DirectoryEntry {
    /// Whether the content is encrypted (traditional, strong, or AES).
    pub fn encrypted(&self) -> bool {
        self.flags & 0x0041 != 0 || self.method == 99
    }
}

fn le16(bytes: &[u8], at: usize) -> u16 {
    u16::from_le_bytes([bytes[at], bytes[at + 1]])
}

fn le32(bytes: &[u8], at: usize) -> u32 {
    u32::from_le_bytes([bytes[at], bytes[at + 1], bytes[at + 2], bytes[at + 3]])
}

fn le64(bytes: &[u8], at: usize) -> u64 {
    u64::from(le32(bytes, at)) | u64::from(le32(bytes, at + 4)) << 32
}

fn not_an_archive(path: &Path, what: impl std::fmt::Display) -> L2dError {
    L2dError::InvalidInput {
        detail: format!(
            "{} is not a zip archive the tool can read: {what}",
            path.display()
        ),
    }
}

/// The error for a failed read of the archive file itself.
pub(crate) fn unreadable(path: &Path, error: &std::io::Error) -> L2dError {
    let item = if error.kind() == std::io::ErrorKind::NotFound {
        "input file".to_string()
    } else {
        format!("readable input file ({error})")
    };
    L2dError::Missing {
        item,
        expected_at: path.to_path_buf(),
    }
}

/// Reads exactly `out.len()` bytes at offset `at`.
fn read_at(file: &mut (impl Read + Seek), at: u64, out: &mut [u8]) -> std::io::Result<()> {
    file.seek(SeekFrom::Start(at))?;
    file.read_exact(out)
}

/// Why the data of an entry could not be located.
#[derive(Debug)]
pub(crate) enum DataFault {
    /// The entry is damaged: its header or its data is not where the directory says,
    /// or lies beyond the end of the archive. The reason.
    Damaged(String),
    /// The archive file could not be read where the header is known to lie within it.
    Io(std::io::Error),
}

/// Where the data of `entry` starts, by its own header in the file.
///
/// Only the two lengths of the entry's header are used, to step over its name and its
/// extra fields. Method, flags, sizes and checksum are those of the directory; what the
/// entry's own header says about them is not read.
pub(crate) fn locate_data(
    file: &mut (impl Read + Seek),
    entry: &DirectoryEntry,
    file_bytes: u64,
) -> Result<u64, DataFault> {
    let damaged = |reason: String| Err(DataFault::Damaged(reason));
    let at = entry.header_at;
    if at
        .checked_add(LOCAL_BYTES as u64)
        .is_none_or(|after| after > file_bytes)
    {
        return damaged(format!(
            "its header is said to start at byte {at}, beyond the {file_bytes} bytes of the \
             archive"
        ));
    }
    let mut header = [0u8; LOCAL_BYTES];
    read_at(file, at, &mut header).map_err(DataFault::Io)?;
    if !header.starts_with(LOCAL_SIGNATURE) {
        return damaged(format!("no entry header starts at byte {at}"));
    }
    let data_at =
        at + LOCAL_BYTES as u64 + u64::from(le16(&header, 26)) + u64::from(le16(&header, 28));
    if data_at
        .checked_add(entry.compressed_size)
        .is_none_or(|after| after > file_bytes)
    {
        return damaged(format!(
            "its data is said to take {} bytes from byte {data_at}, beyond the {file_bytes} \
             bytes of the archive",
            entry.compressed_size
        ));
    }
    Ok(data_at)
}
