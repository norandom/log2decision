//! Deduplication on disk for a zip archive whose set of distinct texts outgrows the
//! memory limit (requirement 13.12, the branch that continues).
//!
//! # How it works
//!
//! While the set of text keys fits the memory, an archive is deduplicated in memory
//! ([`crate::zip_input`]). When the set can no longer grow it is **frozen**: it keeps
//! counting the texts it holds, and takes no new one. From then on every row of a
//! batch whose text is not in the set is written to one of [`PARTITIONS`] files, chosen
//! by the first bits of its key: key, position, occurrences in its batch, text. Such a
//! row may be new, or a repetition of a row written before; that is decided after the
//! read.
//!
//! After the last batch each partition is deduplicated on its own: one pass counts the
//! occurrences per key in a set that holds this partition's keys only, a second pass
//! writes the first record of every key with its count. The partitions were written in
//! record order, so each result is in order of first occurrence. The results are then
//! merged by position and handed out as frames.
//!
//! All texts the frozen set holds were first seen before any text on disk, so the rows
//! handed out during the read followed by the merged rows are the distinct texts of the
//! archive in order of first occurrence: the rows of the read in memory alone.
//!
//! # Occurrence counts
//!
//! A row handed out during the read carries the count of its batch; the count over the
//! archive is in the set at the end. For every such row its key is appended to a file,
//! so that the counts can be read out in row order afterwards. The rows from disk
//! carry their count over the archive; it is appended to a second file, for the same
//! reading.
//!
//! A read whose directory is made only when the set is frozen ([`Spill::create_in`],
//! for `l2d ingest`) keeps no occurrence counts: it has no key file, and the rows
//! handed out before the freeze have no key on disk.
//!
//! # Files
//!
//! All files are in one directory the caller names, which must be empty or absent, and
//! have names made up here (`keys.bin`, `partition-NN.bin`, `distinct-NN.bin`,
//! `counts.bin`). They are removed, and the directory with them, when the read is
//! finished or dropped; so is the work directory made at the freeze, as far as it is
//! empty.
//!
//! # Memory
//!
//! Counted from the moment the directory is there ([`SPILL_HELD`]): one buffer per
//! partition and one for each of the two other files, and the chunks the occurrence
//! counts are read out in; for a read that keeps no occurrence counts, the buffers
//! alone, from the freeze on, sized at the freeze to what is left beside the smallest
//! batch: 32 KiB each down to 4 KiB ([`buffer_for`]). A partition's set must fit what the memory limit leaves
//! beside what is held for the archive (the room). What a partition's set needs is
//! decided by its distinct keys, not by its rows: a text that is not in the frozen set
//! is written once per batch it occurs in, so the rows of a partition grow as the
//! batches get smaller, its distinct keys do not (task 1.20, remediation).
//!
//! While the archive is read, the distinct keys of a partition are bounded from above:
//! the distinct keys counted at its last count plus the rows written since. A bound
//! above what the room holds sends the partition to be counted again
//! ([`Spill::check_partitions`], between batches, when a batch's memory is free): its
//! file is read with a set that takes at most what the room holds, and the partition
//! is refused when its keys do not fit that set. A partition is counted again only
//! when its rows have at least doubled since its last count, so that all counts of a
//! partition read at most twice its last file. A partition that does not fit is
//! therefore refused while the archive is read, at the latest when its rows have
//! doubled after its keys outgrew the room; the refusal depends on the distinct keys,
//! which do not depend on the batch size. The set of a count lives in the room, and its
//! file is read through a buffer nothing uses while the archive is read: one of the two
//! the occurrence counts are read with after the read, or, for a read that keeps no
//! occurrence counts, the one of the key file it does not have. With [`PARTITIONS`]
//! partitions a read can go on to that many times the texts one set can hold.
//!
//! # Disk
//!
//! A row on disk takes [`SPILLED_ROW_BYTES`] beside its text. How many rows an archive
//! has is not known before it is read, so [`estimated_disk_bytes`] takes a record to be
//! [`ESTIMATED_RECORD_BYTES`] long: an estimate, not a bound.

// These names sort in the order the blocks of `impl Spill` had when they were one,
// which is the declaration order rustdoc lists them in.
mod files;
mod partitions;
mod read;

use std::collections::HashSet;
use std::fs::File;
use std::io::{BufReader, BufWriter, Read};
use std::path::{Path, PathBuf};

use crate::error::L2dError;
use crate::memory::exact;
use crate::parts::WorkDir;
use crate::zip_input::table_bytes;

pub(crate) use read::{CountFile, Merge};

/// The number of partition files.
pub(crate) const PARTITIONS: usize = 64;
/// The buffer of one file being written or read.
const BUFFER_BYTES: usize = 32 * 1024;
/// What deduplication on disk holds in memory: the buffers of the partitions (written
/// during the read, read during the merge), of the key file and of the count file.
pub(crate) const WRITERS_HELD: u64 = ((PARTITIONS + 2) * BUFFER_BYTES) as u64;
/// Keys or counts read at once when the occurrence counts are read out.
const COUNT_CHUNK_ROWS: usize = 65_536;
/// What reading the occurrence counts out holds: a chunk of keys (16 bytes each) with
/// the chunk of counts made from it (4 bytes each), and the buffers of the two files
/// being read.
const COUNTS_HELD: u64 = (COUNT_CHUNK_ROWS * (16 + 4) + 2 * BUFFER_BYTES) as u64;
/// Everything deduplication on disk holds in memory, from the moment its directory is
/// named to the end of the read.
pub(crate) const SPILL_HELD: u64 = WRITERS_HELD + COUNTS_HELD;
/// The smallest buffer a read that keeps no occurrence counts takes when less is left
/// at its freeze.
const MIN_BUFFER_BYTES: usize = 4 * 1024;
/// The least a read that keeps no occurrence counts ([`Spill::create_in`]) holds from
/// the freeze to the end of the read: the buffers of the files only, at their
/// smallest. It has no key file and no count file, so two of the buffers are free for
/// reading a partition while the archive is read and for writing its deduplicated copy
/// after it. At most it holds [`WRITERS_HELD`] ([`buffer_for`]).
pub(crate) const SPILL_HELD_WITHOUT_COUNTS_LEAST: u64 =
    ((PARTITIONS + 2) * MIN_BUFFER_BYTES) as u64;

/// The buffer of every file of a read that keeps no occurrence counts, when `room`
/// bytes are left for the buffers at its freeze: the largest of 32, 16, 8 and 4 KiB
/// whose buffers fit, and 4 KiB when none does. The set grew into the memory until it
/// could no longer, so what is left at the freeze can be less than the buffers of a
/// read that holds them from the start; smaller buffers cost more writes, not memory.
pub(crate) fn buffer_for(room: u64) -> usize {
    let mut buffer = BUFFER_BYTES;
    while buffer > MIN_BUFFER_BYTES && ((PARTITIONS + 2) * buffer) as u64 > room {
        buffer /= 2;
    }
    buffer
}

/// Key, position, occurrences, text length.
const RECORD_HEADER: usize = 16 + 8 + 4 + 4;
/// What a row on disk takes beside its text.
pub(crate) const SPILLED_ROW_BYTES: u64 = RECORD_HEADER as u64;
/// The length a record is taken to have, line end included, where the rows of an
/// archive are estimated from its unpacked bytes: shorter than a line of any log, so
/// that the estimate is high. The archive of the review of task 1.17 that the estimate
/// was too low for has records of 6.9 bytes on average.
pub(crate) const ESTIMATED_RECORD_BYTES: u64 = 6;

/// What deduplication on disk is estimated to write for entries of `unpacked` bytes:
/// every text once (a text that is not in the set in memory is written once per batch
/// it occurs in, never more often than it occurs), and [`SPILLED_ROW_BYTES`] for every
/// row, with the rows estimated from [`ESTIMATED_RECORD_BYTES`].
pub(crate) fn estimated_disk_bytes(unpacked: u64) -> u64 {
    let rows = unpacked / ESTIMATED_RECORD_BYTES;
    unpacked.saturating_add(rows.saturating_mul(SPILLED_ROW_BYTES))
}

/// The most keys a set may hold within `room` bytes: the largest number whose
/// [`table_bytes`] is not above it.
pub(crate) fn keys_fitting(room: u64) -> u64 {
    // `table_bytes(n)` is above `n` for every `n` from 1 on, and grows with `n`.
    let (mut fits, mut above) = (0u64, room);
    while above - fits > 1 {
        let middle = fits + (above - fits) / 2;
        if table_bytes(middle as usize) <= room {
            fits = middle;
        } else {
            above = middle;
        }
    }
    fits
}

/// The refusal of a partition whose distinct keys do not fit the room: it holds more
/// than `most` of them, in `rows` rows on disk.
fn partition_refused(index: usize, most: u64, rows: u64, room: u64) -> L2dError {
    L2dError::Refused {
        reason: format!(
            "deduplication on disk: partition {index} of {PARTITIONS} holds more than {most} \
             distinct keys (in {rows} rows on disk), and the set of their keys needs {}, but {} \
             is left of the memory limit beside what is held for the archive",
            exact(table_bytes(most as usize + 1)),
            exact(room),
        ),
    }
}

/// The distinct keys of the first `rows` rows of the partition file at `path`, when
/// they are at most `most`; `None` when there are more. The set never holds more than
/// `most` keys, so it takes at most [`table_bytes`] of `most`.
fn distinct_keys(
    path: &Path,
    rows: u64,
    most: u64,
    buffer: usize,
) -> Result<Option<u64>, L2dError> {
    let read_failed = |error: std::io::Error| failed("reading", path, &error);
    let mut keys: HashSet<[u8; 16]> = HashSet::new();
    keys.try_reserve(rows.min(most) as usize)
        .map_err(|error| failed("counting the keys of", path, &error))?;
    let file = File::open(path).map_err(read_failed)?;
    let mut reader = BufReader::with_capacity(buffer, file);
    let mut header = [0u8; RECORD_HEADER];
    for _ in 0..rows {
        reader.read_exact(&mut header).map_err(read_failed)?;
        let (key, _, _, length) = record_header(&header);
        reader
            .seek_relative(i64::from(length))
            .map_err(read_failed)?;
        if !keys.contains(&key) {
            if keys.len() as u64 == most {
                return Ok(None);
            }
            keys.insert(key);
        }
    }
    Ok(Some(keys.len() as u64))
}
/// Position, occurrences, text length.
const DISTINCT_HEADER: usize = 8 + 4 + 4;

fn failed(doing: &str, path: &Path, error: &dyn std::fmt::Display) -> L2dError {
    L2dError::Runtime {
        detail: format!(
            "deduplication on disk: {doing} {} failed: {error}",
            path.display()
        ),
    }
}

/// What deduplication on disk did, once the set in memory was frozen.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DiskDedup {
    /// Distinct texts the set in memory holds.
    pub set_texts: u64,
    /// Rows written to the partitions: texts not in the set, once per batch they
    /// occurred in.
    pub spilled_records: u64,
    /// The bytes of the partitions.
    pub spilled_bytes: u64,
    /// Distinct texts among the rows on disk; 0 until the partitions are deduplicated.
    pub spilled_distinct: u64,
    /// The number of partitions.
    pub partitions: u32,
}

struct Partition {
    path: PathBuf,
    writer: Option<BufWriter<File>>,
    records: u64,
    /// The rows when the distinct keys were last counted, and their number then.
    counted_records: u64,
    counted_distinct: u64,
}

/// The state of deduplication on disk for one archive.
pub(crate) struct Spill {
    dir: PathBuf,
    /// The most texts the set in memory may hold; `None`: what the memory allows.
    pub(crate) max_set_texts: Option<u64>,
    /// Whether the occurrence counts of all rows are kept (the key file and the count
    /// file).
    keeps_counts: bool,
    /// The work directory made at the freeze, removed again as far as it is empty.
    made: Option<WorkDir>,
    /// The buffer of every file written or read.
    buffer: usize,
    /// Every file created, for their removal.
    files: Vec<PathBuf>,
    keys_path: PathBuf,
    keys: Option<BufWriter<File>>,
    counts_path: PathBuf,
    counts: Option<BufWriter<File>>,
    /// `Some` once the set is frozen.
    partitions: Option<Vec<Partition>>,
    report: DiskDedup,
}

fn record_header(header: &[u8; RECORD_HEADER]) -> ([u8; 16], u64, u32, u32) {
    let mut key = [0u8; 16];
    key.copy_from_slice(&header[..16]);
    let word = |at: usize| {
        u32::from_le_bytes([header[at], header[at + 1], header[at + 2], header[at + 3]])
    };
    let mut position = [0u8; 8];
    position.copy_from_slice(&header[16..24]);
    (key, u64::from_le_bytes(position), word(24), word(28))
}

/// The rows of one frame of merged rows: texts, positions, occurrence counts.
pub(crate) type MergedRows = (Vec<String>, Vec<u64>, Vec<u32>);

#[cfg(test)]
mod tests {
    use super::*;

    /// A key of partition 0 (its first byte is 0) for `index`.
    fn key(index: u64) -> [u8; 16] {
        let mut key = [0u8; 16];
        key[8..].copy_from_slice(&index.to_le_bytes());
        key
    }

    fn scratch(name: &str) -> PathBuf {
        let dir =
            std::env::temp_dir().join(format!("l2d-core-spill-{}-{name}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        dir
    }

    /// Writes the rows of one batch, the keys `keys`, to disk, and checks the
    /// partitions after it, as the read does.
    fn write_batch(
        spill: &mut Spill,
        keys: &[u64],
        position: &mut u64,
        room: u64,
    ) -> Result<(), L2dError> {
        for index in keys {
            *position += 1;
            spill.spill(&key(*index), *position, 1, "a text")?;
        }
        spill.check_partitions(room)
    }

    #[test]
    fn the_buffers_taken_at_the_freeze_fit_what_is_left() {
        let kib = 1024u64;
        assert_eq!(buffer_for(u64::MAX), 32 * 1024);
        assert_eq!(buffer_for(66 * 32 * kib), 32 * 1024);
        assert_eq!(buffer_for(66 * 32 * kib - 1), 16 * 1024);
        assert_eq!(buffer_for(66 * 8 * kib), 8 * 1024);
        assert_eq!(buffer_for(66 * 4 * kib), 4 * 1024);
        // Less than the smallest buffers: the smallest, and the read is refused
        // by the check of what is held.
        assert_eq!(buffer_for(0), 4 * 1024);
        assert_eq!(SPILL_HELD_WITHOUT_COUNTS_LEAST, 66 * 4 * kib);
    }

    #[test]
    fn the_keys_that_fit_a_room_are_those_of_the_largest_table_within_it() {
        assert_eq!(keys_fitting(0), 0);
        assert_eq!(keys_fitting(table_bytes(1) - 1), 0);
        assert_eq!(keys_fitting(table_bytes(1)), 3);
        assert_eq!(keys_fitting(table_bytes(1_000)), 1_792);
        assert_eq!(keys_fitting(table_bytes(1_793) - 1), 1_792);
        assert_eq!(keys_fitting(table_bytes(1_793)), 3_584);
    }

    /// Remediation of task 1.20, item 3: ten keys written once per batch, as often as
    /// small batches write them, do not outgrow a room that holds a thousand keys,
    /// however the rows are cut into batches.
    #[test]
    fn a_partition_is_given_room_by_its_distinct_keys_not_by_its_rows() {
        let room = table_bytes(1_000);
        for batch in [1usize, 10, 64] {
            let dir = scratch(&format!("ten-{batch}"));
            let mut spill = Spill::create(&dir, None).unwrap();
            spill.freeze(0);
            let mut position = 0;
            // 30,000 rows of ten keys.
            let keys: Vec<u64> = (0..30_000).map(|row| row % 10).collect();
            for rows in keys.chunks(batch) {
                write_batch(&mut spill, rows, &mut position, room)
                    .unwrap_or_else(|error| panic!("batches of {batch}: {error}"));
            }
            spill.deduplicate(room).unwrap();
            assert_eq!(spill.spilled_distinct(), 10, "batches of {batch}");
            drop(spill);
            assert!(!dir.exists());
        }
    }

    /// Item 3: a partition whose distinct keys outgrow the room is still refused while
    /// the rows are written, long before the last of them.
    #[test]
    fn a_partition_whose_distinct_keys_outgrow_the_room_is_refused_early() {
        let room = table_bytes(1_000);
        let dir = scratch("distinct");
        let mut spill = Spill::create(&dir, None).unwrap();
        spill.freeze(0);
        let mut position = 0;
        let keys: Vec<u64> = (0..100_000).collect();
        let mut written = 0;
        let error = keys
            .chunks(64)
            .find_map(|rows| {
                written += rows.len();
                write_batch(&mut spill, rows, &mut position, room).err()
            })
            .expect("the partition is refused");
        let text = error.to_string();
        assert!(matches!(error, L2dError::Refused { .. }), "{text}");
        assert!(text.contains("partition 0 of 64"), "{text}");
        assert!(written <= 2_000, "refused after {written} rows: {text}");
        drop(spill);
        assert!(!dir.exists());
    }
}
