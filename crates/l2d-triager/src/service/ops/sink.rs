//! The tables of a new set: whether they go to disk, their directory, and the
//! rows of a selection on their way to them.

use std::fs::File;
use std::io::{BufWriter, Read, Write};
use std::sync::Arc;

use l2d_core::{L2dError, MemoryBudget};

use super::super::membership::{State, States, put_code};
use super::super::tables::{BLOCK_ROWS, Scores, SetDir, TablePlacement, require_disk};
use super::{
    Gone, PLACE_BYTES, PLACE_RECORDS, SPOOL_BUFFER_BYTES, SPOOL_RECORD_BYTES, Worker, io_failed,
};
use crate::extsort::{IO_BYTES, MIN_SORT_BYTES, sort_file};

// --- Tables of a new set -------------------------------------------------------------------

/// Whether the tables of a new set go to disk: when the host placed them there, or
/// when `in_memory` bytes are more than the budget has left beside what the operation
/// holds.
pub(crate) fn tables_on_disk(worker: &Worker<'_>, in_memory: u64) -> bool {
    place_on_disk(worker.shared.config.tables, worker.budget, in_memory)
}

pub(super) fn place_on_disk(
    placement: TablePlacement,
    budget: &MemoryBudget,
    in_memory: u64,
) -> bool {
    placement == TablePlacement::Disk
        || budget
            .require_whole(in_memory, "keeping the tables of a set in memory")
            .is_err()
}

/// The directory of a new set's tables, after the disk was asked for `bytes`.
pub(crate) fn set_dir(
    worker: &mut Worker<'_>,
    bytes: u64,
    what: &str,
) -> Result<Arc<SetDir>, L2dError> {
    let config = &worker.shared.config;
    std::fs::create_dir_all(&config.work_root)
        .map_err(|error| io_failed("creating", &config.work_root, &error))?;
    require_disk(&config.work_root, bytes, config.free_disk_bytes, what)?;
    worker.budget.note_spill();
    SetDir::create(worker.fresh_dir("set"))
}

/// The rows of a selection on their way to its tables.
pub(super) enum Sink {
    /// Tables in memory, written as the rows come.
    Direct {
        states: States,
        scores: Option<Scores>,
    },
    /// Tables on disk: the rows are spooled, sorted by row and placed. The spool is
    /// removed with the sink, and the directory after it.
    Spool {
        writer: BufWriter<File>,
        spool: Gone,
        records: u64,
        rows: u64,
        with_scores: bool,
        sort_bytes: u64,
        dir: Arc<SetDir>,
    },
}

impl Sink {
    /// What a sink for `rows` rows takes in memory, and whether it is on disk; `left`
    /// is what the budget has left beside the rest of the operation.
    pub(super) fn plan(worker: &Worker<'_>, rows: u64, with_scores: bool) -> (u64, bool, u64) {
        let in_memory = States::bytes_for(rows)
            + if with_scores {
                Scores::bytes_for(rows)
            } else {
                0
            };
        if !tables_on_disk(worker, in_memory) {
            return (in_memory, false, 0);
        }
        let sort_bytes = Self::least_sort_bytes(rows);
        (Self::spool_share(sort_bytes), true, sort_bytes)
    }

    /// The memory the spool of `rows` rows is sorted in: the least that does it,
    /// [`MIN_SORT_BYTES`], or for very many rows twice what merges their runs in one
    /// pass (a run and its buffer in the merge both grow with the square root of the
    /// rows). A selection is on disk to leave the memory to the read of its source,
    /// whether the host placed it there or the budget did.
    pub(super) fn least_sort_bytes(rows: u64) -> u64 {
        let merge = (rows as f64 * (SPOOL_RECORD_BYTES as f64 + 4.0) * 256.0).sqrt() as u64;
        (2 * merge + IO_BYTES + 4096).max(MIN_SORT_BYTES)
    }

    /// What a spooled selection holds: the buffer of its spool and, after the read,
    /// the memory its rows are sorted in or the blocks they are placed through.
    pub(super) fn spool_share(sort_bytes: u64) -> u64 {
        SPOOL_BUFFER_BYTES + sort_bytes.max(PLACE_BYTES)
    }

    /// A spool in `dir` for `rows` rows, sorted within `sort_bytes`.
    pub(super) fn spool(
        dir: Arc<SetDir>,
        rows: u64,
        with_scores: bool,
        sort_bytes: u64,
    ) -> Result<Self, L2dError> {
        let path = dir.path().join("spool.bin");
        let writer = File::create(&path)
            .map(|file| BufWriter::with_capacity(SPOOL_BUFFER_BYTES as usize, file))
            .map_err(|error| io_failed("creating", &path, &error))?;
        Ok(Sink::Spool {
            writer,
            spool: Gone(path),
            records: 0,
            rows,
            with_scores,
            sort_bytes,
            dir,
        })
    }

    /// The disk a spooled selection takes at most: the spool, its runs and the sorted
    /// rows, and the tables.
    pub(super) fn disk_peak(rows: u64, with_scores: bool) -> u64 {
        3 * rows * SPOOL_RECORD_BYTES as u64
            + States::bytes_for(rows)
            + if with_scores {
                Scores::bytes_for(rows)
            } else {
                0
            }
    }

    pub(super) fn create(
        worker: &mut Worker<'_>,
        rows: u64,
        with_scores: bool,
        on_disk: bool,
        sort_bytes: u64,
    ) -> Result<Self, L2dError> {
        if !on_disk {
            return Ok(Sink::Direct {
                states: States::in_memory(rows, State::Unknown),
                scores: with_scores.then(|| Scores::in_memory(rows)),
            });
        }
        let dir = set_dir(
            worker,
            Self::disk_peak(rows, with_scores),
            "placing the membership of a selection on disk",
        )?;
        Self::spool(dir, rows, with_scores, sort_bytes)
    }

    /// The code of `row`, with its score or the line that named it in `beside`.
    pub(super) fn put(&mut self, row: u64, code: u8, beside: u32) -> Result<(), L2dError> {
        match self {
            Sink::Direct { states, scores } => {
                states.set(row, code)?;
                if let Some(scores) = scores {
                    scores.set(row, f32::from_bits(beside))?;
                }
                Ok(())
            }
            Sink::Spool {
                writer,
                spool,
                records,
                ..
            } => {
                let mut record = [0u8; SPOOL_RECORD_BYTES];
                record[..8].copy_from_slice(&row.to_le_bytes());
                record[8..12].copy_from_slice(&beside.to_le_bytes());
                record[12] = code;
                *records += 1;
                writer
                    .write_all(&record)
                    .map_err(|error| io_failed("writing", &spool.0, &error))
            }
        }
    }

    /// The code a row already has, where the tables are in memory.
    pub(super) fn code(&self, row: u64) -> Result<Option<u8>, L2dError> {
        match self {
            Sink::Direct { states, .. } => states.code(row).map(Some),
            Sink::Spool { .. } => Ok(None),
        }
    }

    /// The tables. A spool is sorted and placed; `conflict` makes the error for a row
    /// that was put twice with different codes, from the two values put beside it.
    pub(super) fn finish(
        self,
        conflict: &dyn Fn(u32, u32) -> L2dError,
    ) -> Result<(States, Option<Scores>), L2dError> {
        let (dir, writer, spool, records, rows, with_scores, sort_bytes) = match self {
            Sink::Direct { states, scores } => return Ok((states, scores)),
            Sink::Spool {
                writer,
                spool,
                records,
                rows,
                with_scores,
                sort_bytes,
                dir,
            } => (dir, writer, spool, records, rows, with_scores, sort_bytes),
        };
        // The spool and the sorted rows are removed however this ends, before the
        // directory is let go.
        let sorted = dir.path().join("spool-sorted.bin");
        let _sorted = Gone(sorted.clone());
        let path = spool.0.clone();
        writer
            .into_inner()
            .map(drop)
            .map_err(|error| io_failed("writing", &path, &error.into_error()))?;
        sort_file(
            &path,
            &sorted,
            dir.path(),
            SPOOL_RECORD_BYTES,
            records,
            sort_bytes,
        )?;
        drop(spool);
        let mut states = States::on_disk(&dir, rows)?;
        let mut scores = match with_scores {
            true => Some(Scores::on_disk(&dir, rows)?),
            false => None,
        };
        let mut from =
            File::open(&sorted).map_err(|error| io_failed("opening", &sorted, &error))?;
        let mut spooled = vec![0u8; PLACE_RECORDS * SPOOL_RECORD_BYTES];
        let mut codes = vec![0u8; States::BLOCK_BYTES];
        let mut values = vec![0u8; Scores::BLOCK_BYTES];
        // A row the spool does not name was not evaluated and has no score.
        let unknown = (State::Unknown as u8) * 0b0101_0101;
        let fresh = |codes: &mut [u8], values: &mut [u8]| {
            codes.fill(unknown);
            for value in values.as_chunks_mut::<4>().0 {
                *value = f32::NAN.to_le_bytes();
            }
        };
        fresh(&mut codes, &mut values);
        let mut block = 0u64;
        let flush = |block: u64,
                     codes: &[u8],
                     values: &[u8],
                     states: &mut States,
                     scores: &mut Option<Scores>|
         -> Result<(), L2dError> {
            let first = block * BLOCK_ROWS;
            let in_block = BLOCK_ROWS.min(rows.saturating_sub(first)) as usize;
            if in_block == 0 {
                return Ok(());
            }
            states.write_block(first, codes, in_block)?;
            if let Some(scores) = scores {
                scores.write_block(first, values, in_block)?;
            }
            Ok(())
        };
        let mut last: Option<(u64, u8, u32)> = None;
        let mut left = records;
        while left > 0 {
            let now = (left as usize).min(PLACE_RECORDS);
            let spooled = &mut spooled[..now * SPOOL_RECORD_BYTES];
            from.read_exact(spooled)
                .map_err(|error| io_failed("reading", &sorted, &error))?;
            left -= now as u64;
            for record in spooled.as_chunks::<SPOOL_RECORD_BYTES>().0 {
                let row = u64::from_le_bytes(record[..8].try_into().expect("8 bytes"));
                let beside = u32::from_le_bytes(record[8..12].try_into().expect("4 bytes"));
                let code = record[12];
                if row >= rows {
                    return Err(L2dError::Runtime {
                        detail: "a spooled row lies beyond the originals".into(),
                    });
                }
                if let Some((before, code_before, beside_before)) = last
                    && before == row
                {
                    if code_before != code {
                        return Err(conflict(beside_before, beside));
                    }
                    continue;
                }
                last = Some((row, code, beside));
                while block < row / BLOCK_ROWS {
                    flush(block, &codes, &values, &mut states, &mut scores)?;
                    fresh(&mut codes, &mut values);
                    block += 1;
                }
                let at = (row % BLOCK_ROWS) as usize;
                put_code(&mut codes, at, code);
                values[at * 4..at * 4 + 4].copy_from_slice(&beside.to_le_bytes());
            }
        }
        while block * BLOCK_ROWS < rows {
            flush(block, &codes, &values, &mut states, &mut scores)?;
            fresh(&mut codes, &mut values);
            block += 1;
        }
        Ok((states, scores))
    }
}
