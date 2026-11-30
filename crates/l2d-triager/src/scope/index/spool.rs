//! The rows of a scan on their way to disk, put in the order of their positions, and
//! the lookup tables built from them.

use std::fs::{self, File, OpenOptions};
use std::io::{BufWriter, Read, Write};
use std::path::Path;

use l2d_core::{L2dError, MemoryBudget};

use super::super::IndexPlacement;
use super::{
    BUFFER_BYTES, BY_ID, BY_POSITION, Bytes, CHUNK_ROWS, COUNT_BYTES, COUNTS, ID_BYTES, Index,
    KEY_BYTES, KEYS, ORDERED, ROW_BYTES, SLOT_BYTES, UNORDERED, Work, corrupt, failed,
};
use crate::extsort::{sort_file, sort_memory};

/// What putting the rows in order holds beside the memory of the sort: the rows it
/// joins and splits at a time and the buffer it writes them through.
const ORDER_BUFFER_BYTES: u64 = CHUNK_ROWS * ROW_BYTES * 2 + BUFFER_BYTES as u64 * 2;

/// Puts the rows of the work directory in the order of their positions: the keys and
/// the counts are joined, sorted by position within the memory `budget` admits, and
/// split again.
fn order_rows(work: &Work, rows: u64, budget: &MemoryBudget) -> Result<(), L2dError> {
    let memory = sort_memory(
        rows,
        ROW_BYTES as usize,
        budget.left_bytes().saturating_sub(ORDER_BUFFER_BYTES),
    );
    budget.require_whole(
        memory + ORDER_BUFFER_BYTES,
        "putting the originals of a scope in the order of their record IDs",
    )?;
    work.require_disk(
        3 * rows * ROW_BYTES,
        "its originals in the order of their record IDs",
        &format!("{rows} originals were read, and nothing is kept"),
    )?;
    let (keys, counts) = (work.file(KEYS), work.file(COUNTS));
    let (unordered, ordered) = (work.file(UNORDERED), work.file(ORDERED));
    let open = |path: &Path| File::open(path).map_err(|error| failed("opening", path, &error));
    let create = |path: &Path| {
        File::create(path)
            .map(|file| BufWriter::with_capacity(BUFFER_BYTES, file))
            .map_err(|error| failed("creating", path, &error))
    };
    let end = |writer: BufWriter<File>, path: &Path| {
        writer
            .into_inner()
            .map(drop)
            .map_err(|error| failed("writing", path, &error.into_error()))
    };
    let remove =
        |path: &Path| fs::remove_file(path).map_err(|error| failed("removing", path, &error));
    let mut key_rows = vec![0u8; (CHUNK_ROWS * KEY_BYTES) as usize];
    let mut count_rows = vec![0u8; (CHUNK_ROWS * COUNT_BYTES) as usize];
    {
        let (mut from_keys, mut from_counts) = (open(&keys)?, open(&counts)?);
        let mut joined = create(&unordered)?;
        let mut left = rows;
        while left > 0 {
            let now = CHUNK_ROWS.min(left) as usize;
            let key_rows = &mut key_rows[..now * KEY_BYTES as usize];
            let count_rows = &mut count_rows[..now * COUNT_BYTES as usize];
            from_keys
                .read_exact(key_rows)
                .map_err(|error| failed("reading", &keys, &error))?;
            from_counts
                .read_exact(count_rows)
                .map_err(|error| failed("reading", &counts, &error))?;
            let (key_rows, _) = key_rows.as_chunks::<{ KEY_BYTES as usize }>();
            let (count_rows, _) = count_rows.as_chunks::<{ COUNT_BYTES as usize }>();
            for (key, count) in key_rows.iter().zip(count_rows) {
                joined
                    .write_all(key)
                    .and_then(|()| joined.write_all(count))
                    .map_err(|error| failed("writing", &unordered, &error))?;
            }
            left -= now as u64;
        }
        end(joined, &unordered)?;
    }
    remove(&keys)?;
    remove(&counts)?;
    sort_file(
        &unordered,
        &ordered,
        work.path(),
        ROW_BYTES as usize,
        rows,
        memory,
    )?;
    remove(&unordered)?;
    {
        let mut from = open(&ordered)?;
        let (mut to_keys, mut to_counts) = (create(&keys)?, create(&counts)?);
        let mut joined = vec![0u8; (CHUNK_ROWS * ROW_BYTES) as usize];
        let mut left = rows;
        while left > 0 {
            let now = CHUNK_ROWS.min(left) as usize;
            let joined = &mut joined[..now * ROW_BYTES as usize];
            from.read_exact(joined)
                .map_err(|error| failed("reading", &ordered, &error))?;
            for row in joined.as_chunks::<{ ROW_BYTES as usize }>().0 {
                let (key, count) = row.split_at(KEY_BYTES as usize);
                to_keys
                    .write_all(key)
                    .map_err(|error| failed("writing", &keys, &error))?;
                to_counts
                    .write_all(count)
                    .map_err(|error| failed("writing", &counts, &error))?;
            }
            left -= now as u64;
        }
        end(to_keys, &keys)?;
        end(to_counts, &counts)?;
    }
    remove(&ordered)
}

/// The rows of a scan on their way to disk.
pub(in crate::scope) struct Spool {
    keys: BufWriter<File>,
    counts: BufWriter<File>,
    rows: u64,
    counted: u64,
    /// Whether every position so far was above the one before it.
    ordered: bool,
    last: u64,
    work: Work,
}

impl Spool {
    pub(in crate::scope) fn create(work: Work) -> Result<Self, L2dError> {
        let open = |name: &str| {
            let path = work.file(name);
            File::create(&path)
                .map(|file| BufWriter::with_capacity(BUFFER_BYTES, file))
                .map_err(|error| failed("creating", &path, &error))
        };
        Ok(Self {
            keys: open(KEYS)?,
            counts: open(COUNTS)?,
            rows: 0,
            counted: 0,
            ordered: true,
            last: 0,
            work,
        })
    }

    pub(in crate::scope) fn work(&self) -> &Path {
        self.work.path()
    }

    /// The next original: its first native position and its native identity.
    pub(in crate::scope) fn push(
        &mut self,
        position: u64,
        id: &[u8; ID_BYTES],
    ) -> Result<(), L2dError> {
        if self.rows.is_multiple_of(CHUNK_ROWS) {
            self.work.require_disk(
                CHUNK_ROWS * (KEY_BYTES + COUNT_BYTES),
                "its next 1,024 originals",
                &format!("{} originals were indexed, and nothing is kept", self.rows),
            )?;
        }
        let path = || self.work.file(KEYS);
        self.keys
            .write_all(&position.to_le_bytes())
            .and_then(|()| self.keys.write_all(id))
            .map_err(|error| failed("writing", &path(), &error))?;
        self.ordered &= self.rows == 0 || position > self.last;
        self.last = position;
        self.rows += 1;
        self.work.written += KEY_BYTES;
        Ok(())
    }

    /// The occurrence count of the next original, in the order of [`Spool::push`].
    pub(in crate::scope) fn count(&mut self, count: u32) -> Result<(), L2dError> {
        self.counts
            .write_all(&count.to_le_bytes())
            .map_err(|error| failed("writing", &self.work.file(COUNTS), &error))?;
        self.counted += 1;
        self.work.written += COUNT_BYTES;
        Ok(())
    }

    /// Builds the lookup tables: in memory when `placement` allows it and `budget`
    /// admits the whole relation, on disk otherwise.
    pub(in crate::scope) fn finish(
        self,
        placement: IndexPlacement,
        budget: &MemoryBudget,
    ) -> Result<Index, L2dError> {
        let Spool {
            keys,
            counts,
            rows,
            counted,
            ordered,
            last: _,
            mut work,
        } = self;
        if counted != rows {
            return Err(corrupt(&format!(
                "{rows} originals were read, and {counted} occurrence counts"
            )));
        }
        for (name, writer) in [(KEYS, keys), (COUNTS, counts)] {
            writer
                .into_inner()
                .map_err(|error| failed("writing", &work.file(name), &error.into_error()))?;
        }
        if !ordered {
            order_rows(&work, rows, budget)?;
        }
        let slots = rows.saturating_mul(2).next_power_of_two().max(16);
        let table = slots * SLOT_BYTES;
        let memory = rows * (KEY_BYTES + COUNT_BYTES) + 2 * table;
        let in_memory = placement == IndexPlacement::MemoryWhenAdmitted
            && budget
                .require_whole(memory, "keeping a scope's locator index in memory")
                .is_ok();
        let (keys, counts, by_position, by_id, disk_bytes);
        if in_memory {
            let load = |name: &str, bytes: u64| -> Result<Bytes, L2dError> {
                let path = work.file(name);
                let mut file = File::open(&path).map_err(|e| failed("opening", &path, &e))?;
                let mut loaded = vec![0u8; bytes as usize];
                file.read_exact(&mut loaded)
                    .map_err(|error| failed("reading", &path, &error))?;
                if file
                    .read(&mut [0u8])
                    .map_err(|e| failed("reading", &path, &e))?
                    != 0
                {
                    return Err(corrupt("a table on disk is longer than its rows"));
                }
                drop(file);
                fs::remove_file(&path).map_err(|error| failed("removing", &path, &error))?;
                Ok(Bytes::Memory(loaded))
            };
            keys = load(KEYS, rows * KEY_BYTES)?;
            counts = load(COUNTS, rows * COUNT_BYTES)?;
            by_position = Bytes::Memory(vec![0u8; table as usize]);
            by_id = Bytes::Memory(vec![0u8; table as usize]);
            disk_bytes = 0;
        } else {
            work.require_disk(
                2 * table,
                "its two lookup tables",
                &format!("{rows} originals were read, and nothing is kept"),
            )?;
            let read = |name: &str| {
                let path = work.file(name);
                File::open(&path)
                    .map(Bytes::Disk)
                    .map_err(|error| failed("opening", &path, &error))
            };
            let zeroed = |name: &str| {
                let path = work.file(name);
                OpenOptions::new()
                    .read(true)
                    .write(true)
                    .create_new(true)
                    .open(&path)
                    .and_then(|file| file.set_len(table).map(|()| Bytes::Disk(file)))
                    .map_err(|error| failed("creating", &path, &error))
            };
            keys = read(KEYS)?;
            counts = read(COUNTS)?;
            by_position = zeroed(BY_POSITION)?;
            by_id = zeroed(BY_ID)?;
            work.written += 2 * table;
            disk_bytes = rows * (KEY_BYTES + COUNT_BYTES) + 2 * table;
            budget.note_spill();
        }
        let mut index = Index {
            keys,
            counts,
            by_position,
            by_id,
            rows,
            mask: slots - 1,
            occurrences: 0,
            digest: String::new(),
            disk_bytes,
            // The rows as they were written, and while they were put in order the
            // joined rows, their runs and the ordered rows beside one another.
            disk_peak: (rows * ROW_BYTES * if ordered { 1 } else { 3 }).max(disk_bytes),
            sorted: !ordered,
            work,
        };
        index.build()?;
        Ok(index)
    }
}
