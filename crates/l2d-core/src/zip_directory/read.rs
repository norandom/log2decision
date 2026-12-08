//! Reading the directory: the end record found and checked (with the zip64 end record),
//! the zip64 field of a directory entry, and the central directory read into one entry
//! and one name per entry within the memory budget.

use std::fs::File;
use std::io::{BufReader, Read, Seek, SeekFrom};
use std::path::Path;

use crate::error::L2dError;
use crate::input::READ_BYTES;
use crate::memory::{MemoryBudget, exact};

use super::{
    CENTRAL_BYTES, CENTRAL_SIGNATURE, DirectoryEntry, END_BYTES, END_SIGNATURE, END64_BYTES,
    END64_LOCATOR_BYTES, END64_LOCATOR_SIGNATURE, END64_SIGNATURE, EntryKind, MAX_COMMENT_BYTES,
    MAX_ENTRIES, le16, le32, le64, not_an_archive, read_at, unreadable,
};

/// Where the directory is and how many entries it holds, by the end record.
struct End {
    entries: u64,
    directory_bytes: u64,
    directory_at: u64,
}

/// Finds and checks the end record (and the zip64 end record when there is one).
fn find_end(file: &mut File, file_bytes: u64, path: &Path) -> Result<End, L2dError> {
    let failed = |error: std::io::Error| unreadable(path, &error);
    let tail_bytes =
        file_bytes.min((END_BYTES + MAX_COMMENT_BYTES + END64_LOCATOR_BYTES) as u64) as usize;
    if tail_bytes < END_BYTES {
        return Err(not_an_archive(
            path,
            format!("its {file_bytes} bytes are fewer than an end record takes"),
        ));
    }
    let tail_at = file_bytes - tail_bytes as u64;
    let mut tail = vec![0u8; tail_bytes];
    read_at(file, tail_at, &mut tail).map_err(failed)?;

    // The end record is the last thing in the file: its comment ends where the file
    // ends. The search goes backwards, so the record with the shortest comment wins.
    let start = (0..=tail_bytes - END_BYTES)
        .rev()
        .find(|start| {
            tail[*start..].starts_with(END_SIGNATURE)
                && start + END_BYTES + le16(&tail, start + 20) as usize == tail_bytes
        })
        .ok_or_else(|| {
            not_an_archive(
                path,
                "it has no end record (it is another kind of file, or it is cut off)",
            )
        })?;
    let end = &tail[start..start + END_BYTES];
    let end_at = tail_at + start as u64;
    let in_parts = || not_an_archive(path, "it is one part of an archive in several parts");

    let locator = start
        .checked_sub(END64_LOCATOR_BYTES)
        .map(|at| &tail[at..start])
        .filter(|locator| locator.starts_with(END64_LOCATOR_SIGNATURE));
    let (found, directory_ends_by) = match locator {
        Some(locator) => {
            if le32(locator, 4) != 0 || le32(locator, 16) > 1 {
                return Err(in_parts());
            }
            let end64_at = le64(locator, 8);
            let fits = end64_at
                .checked_add(END64_BYTES as u64)
                .is_some_and(|after| after <= end_at - END64_LOCATOR_BYTES as u64);
            if !fits {
                return Err(not_an_archive(
                    path,
                    format!(
                        "its zip64 end record is said to start at byte {end64_at}, which \
                         leaves no room for it"
                    ),
                ));
            }
            let mut end64 = [0u8; END64_BYTES];
            read_at(file, end64_at, &mut end64).map_err(failed)?;
            if !end64.starts_with(END64_SIGNATURE) {
                return Err(not_an_archive(
                    path,
                    format!("there is no zip64 end record at byte {end64_at}"),
                ));
            }
            if le32(&end64, 16) != 0
                || le32(&end64, 20) != 0
                || le64(&end64, 24) != le64(&end64, 32)
            {
                return Err(in_parts());
            }
            let found = End {
                entries: le64(&end64, 32),
                directory_bytes: le64(&end64, 40),
                directory_at: le64(&end64, 48),
            };
            (found, end64_at)
        }
        None => {
            let (entries, directory_bytes, directory_at) =
                (le16(end, 10), le32(end, 12), le32(end, 16));
            if le16(end, 4) != 0 || le16(end, 6) != 0 || le16(end, 8) != entries {
                return Err(in_parts());
            }
            if entries == u16::MAX || directory_bytes == u32::MAX || directory_at == u32::MAX {
                return Err(not_an_archive(
                    path,
                    "its end record refers to a zip64 end record that is not there",
                ));
            }
            let found = End {
                entries: u64::from(entries),
                directory_bytes: u64::from(directory_bytes),
                directory_at: u64::from(directory_at),
            };
            (found, end_at)
        }
    };

    let ends_in_time = found
        .directory_at
        .checked_add(found.directory_bytes)
        .is_some_and(|after| after <= directory_ends_by);
    if !ends_in_time {
        return Err(not_an_archive(
            path,
            format!(
                "its directory is said to take {} bytes from byte {}, but it must end by \
                 byte {directory_ends_by}",
                found.directory_bytes, found.directory_at
            ),
        ));
    }
    if found.entries > found.directory_bytes / CENTRAL_BYTES as u64 {
        return Err(not_an_archive(
            path,
            format!(
                "its end record counts {} entries, more than a directory of {} bytes can hold",
                found.entries, found.directory_bytes
            ),
        ));
    }
    Ok(found)
}

/// The data of the zip64 field in the extra fields of a directory entry.
fn zip64_field(extra: &[u8]) -> Option<&[u8]> {
    let mut at = 0;
    while at + 4 <= extra.len() {
        let bytes = le16(extra, at + 2) as usize;
        let data = extra.get(at + 4..at + 4 + bytes)?;
        if le16(extra, at) == 1 {
            return Some(data);
        }
        at += 4 + bytes;
    }
    None
}

/// Reads the directory of the archive: one [`DirectoryEntry`] and one name per entry,
/// in directory order, and the memory the two lists are counted as.
///
/// `entry_bytes` is what the caller keeps per entry beside its name. The lists are not
/// allocated before the entry count has been checked against the directory's size and
/// charged to `budget`; the names are charged as they are read.
///
/// - [`L2dError::InvalidInput`] when the file is not a zip archive or its directory is
///   damaged or contradicts itself.
/// - [`L2dError::Refused`] when the directory does not fit what `budget` leaves, or
///   holds more than [`MAX_ENTRIES`] entries.
/// - [`L2dError::Missing`] when the file cannot be read.
pub(crate) fn read_directory(
    file: &mut File,
    file_bytes: u64,
    path: &Path,
    entry_bytes: u64,
    budget: &MemoryBudget,
) -> Result<(Vec<DirectoryEntry>, Vec<String>, u64), L2dError> {
    let end = find_end(file, file_bytes, path)?;
    if end.entries > MAX_ENTRIES {
        return Err(L2dError::Refused {
            reason: format!(
                "{} holds {} entries; the tool reads archives of at most {MAX_ENTRIES} entries",
                path.display(),
                end.entries
            ),
        });
    }
    let left = budget.left_bytes();
    let refused = |needed: u64, read: u64| L2dError::Refused {
        reason: format!(
            "the directory of {} lists {} entries; holding it needs more than {}, but {} is \
             left of the memory limit of {} ({} is held); stopped after {read} entries of the \
             directory, nothing was read from the entries",
            path.display(),
            end.entries,
            exact(needed),
            exact(left),
            exact(budget.limit_bytes()),
            exact(budget.held_bytes()),
        ),
    };
    let fixed = end.entries * entry_bytes;
    if fixed > left {
        return Err(refused(fixed, 0));
    }

    let damaged = |index: u64, what: String| {
        not_an_archive(
            path,
            format!(
                "its directory is damaged at entry {} of {}: {what}",
                index + 1,
                end.entries
            ),
        )
    };
    let mut entries = Vec::with_capacity(end.entries as usize);
    let mut names = Vec::with_capacity(end.entries as usize);
    let mut name_bytes = 0u64;
    file.seek(SeekFrom::Start(end.directory_at))
        .map_err(|error| unreadable(path, &error))?;
    let mut reader = BufReader::with_capacity(READ_BYTES, file.take(end.directory_bytes));
    let mut header = [0u8; CENTRAL_BYTES];
    let mut variable = Vec::new();
    for index in 0..end.entries {
        let cut_off = |error: std::io::Error| match error.kind() {
            std::io::ErrorKind::UnexpectedEof => damaged(index, "the directory ends here".into()),
            _ => unreadable(path, &error),
        };
        reader.read_exact(&mut header).map_err(cut_off)?;
        if !header.starts_with(CENTRAL_SIGNATURE) {
            return Err(damaged(index, "no directory entry starts here".into()));
        }
        let (name_len, extra_len, comment_len) = (
            le16(&header, 28) as usize,
            le16(&header, 30) as usize,
            le16(&header, 32) as usize,
        );
        variable.resize(name_len + extra_len + comment_len, 0);
        reader.read_exact(&mut variable).map_err(cut_off)?;
        let (name, rest) = variable.split_at(name_len);
        let extra = &rest[..extra_len];

        // Sizes and offset are in the zip64 field when their 32 bits are all set, in
        // this order.
        let mut wide = zip64_field(extra)
            .unwrap_or_default()
            .as_chunks::<8>()
            .0
            .iter();
        let mut field = |narrow: u32| match narrow {
            u32::MAX => wide.next().map(|bytes| u64::from_le_bytes(*bytes)),
            narrow => Some(u64::from(narrow)),
        };
        let (size, compressed_size, header_at) = match (
            field(le32(&header, 24)),
            field(le32(&header, 20)),
            field(le32(&header, 42)),
        ) {
            (Some(size), Some(compressed_size), Some(header_at)) => {
                (size, compressed_size, header_at)
            }
            _ => {
                return Err(damaged(
                    index,
                    "it refers to zip64 fields that are not there".into(),
                ));
            }
        };

        let mut name = String::from_utf8_lossy(name).into_owned();
        name.shrink_to_fit();
        name_bytes += name.capacity() as u64;
        if fixed + name_bytes > left {
            return Err(refused(fixed + name_bytes, index));
        }
        // The file type of a Unix writer, in the upper half of the external attributes.
        let unix_type = match le16(&header, 4) >> 8 {
            3 => (le32(&header, 38) >> 16) & 0o170_000,
            _ => 0,
        };
        let kind = if name.ends_with('/') || unix_type == 0o040_000 {
            EntryKind::Directory
        } else if unix_type == 0o120_000 {
            EntryKind::Link
        } else {
            EntryKind::File
        };
        entries.push(DirectoryEntry {
            method: le16(&header, 10),
            flags: le16(&header, 8),
            crc32: le32(&header, 16),
            compressed_size,
            size,
            header_at,
            kind,
        });
        names.push(name);
    }
    Ok((entries, names, fixed + name_bytes))
}
