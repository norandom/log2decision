//! The tables of a selection or view: fixed-width cells for every original of a
//! snapshot, in memory or in a file of the service's work directory (triager
//! requirement 6.2). Both placements are read and written through the same calls, so
//! an expression over sets on disk gives what it gives over sets in memory.
//!
//! A table in memory is held in the budget by the set that owns it. A table on disk
//! holds nothing: whoever reads or writes it does so in blocks through a buffer of its
//! own, which it has asked the budget for, or one cell at a time without a buffer.
//!
//! A committed table in memory can be moved to disk when memory runs short (task 3.4,
//! [`Table::move_to_disk`]). Its bytes do not change, so neither do the handle,
//! revision, membership or order of what owns it. Readers go on reading while the file
//! is written, from the memory form; the disk form is published by one swap, which
//! waits for the reads that started before it, and the memory form is let go only
//! then.

use std::fs::{File, OpenOptions};
use std::path::{Path, PathBuf};
use std::sync::{Arc, PoisonError, RwLock, RwLockReadGuard};

use l2d_core::L2dError;
use l2d_core::memory::exact;
use l2d_core::parts::free_disk_bytes;

use crate::scope::{read_at, write_at};

/// Where selections and views keep their membership and scores.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum TablePlacement {
    /// In memory when the budget admits all of it, on disk otherwise.
    #[default]
    MemoryWhenAdmitted,
    /// In the work directory.
    Disk,
}

/// The rows every reader and writer of a table takes at a time.
pub(crate) const BLOCK_ROWS: u64 = 16_384;

fn failed(doing: &str, path: &Path, error: &dyn std::fmt::Display) -> L2dError {
    L2dError::Runtime {
        detail: format!("{doing} {} failed: {error}", path.display()),
    }
}

/// [`L2dError::Refused`] with both figures unless `bytes` more fit the disk that holds
/// `dir`; `given` stands in for the operating system's figure.
pub(crate) fn require_disk(
    dir: &Path,
    bytes: u64,
    given: Option<u64>,
    what: &str,
) -> Result<(), L2dError> {
    let free = match given {
        Some(free) => free,
        None => free_disk_bytes(dir)?,
    };
    if bytes <= free {
        return Ok(());
    }
    Err(L2dError::Refused {
        reason: format!(
            "{what} needs {} of disk space in the work directory {}, but {} is free there; \
             nothing was committed",
            exact(bytes),
            dir.display(),
            exact(free)
        ),
    })
}

/// The directory of one set's tables; removed when the last table in it is let go.
pub(crate) struct SetDir(PathBuf);

impl SetDir {
    pub fn create(path: PathBuf) -> Result<Arc<Self>, L2dError> {
        std::fs::create_dir_all(&path).map_err(|error| failed("creating", &path, &error))?;
        Ok(Arc::new(Self(path)))
    }

    pub fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for SetDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir(&self.0);
    }
}

enum Backing {
    Memory(Vec<u8>),
    Disk {
        file: File,
        path: PathBuf,
        // After the file, so the file is removed before its directory.
        _dir: Arc<SetDir>,
    },
}

/// The bytes a move writes at a time, straight from the memory form: no buffer.
const MOVE_CHUNK_BYTES: usize = 1024 * 1024;

/// `len` bytes, in memory or in a file.
pub(crate) struct Table {
    /// Swapped at most once, from memory to disk, by [`Table::move_to_disk`]; a read
    /// takes it for the one read.
    backing: RwLock<Backing>,
    len: u64,
}

impl Table {
    fn new(backing: Backing, len: u64) -> Self {
        Self {
            backing: RwLock::new(backing),
            len,
        }
    }

    fn backing(&self) -> RwLockReadGuard<'_, Backing> {
        self.backing.read().unwrap_or_else(PoisonError::into_inner)
    }

    fn backing_mut(&mut self) -> &mut Backing {
        self.backing
            .get_mut()
            .unwrap_or_else(PoisonError::into_inner)
    }

    /// `len` bytes of `fill` in memory. The caller has asked the budget for them.
    pub fn in_memory(len: u64, fill: u8) -> Self {
        Self::new(Backing::Memory(vec![fill; len as usize]), len)
    }

    /// `len` zero bytes in the new file `name` of `dir`.
    pub fn on_disk(dir: &Arc<SetDir>, name: &str, len: u64) -> Result<Self, L2dError> {
        let path = dir.path().join(name);
        let file = OpenOptions::new()
            .read(true)
            .write(true)
            .create_new(true)
            .open(&path)
            .and_then(|file| file.set_len(len).map(|()| file))
            .map_err(|error| failed("creating", &path, &error))?;
        Ok(Self::new(
            Backing::Disk {
                file,
                path,
                _dir: dir.clone(),
            },
            len,
        ))
    }

    /// The file `name` of `dir`, written before, as a table of its `len` bytes: a table
    /// that was put in order on disk is kept where it is, not copied. The file is
    /// removed with the table.
    pub fn adopt(dir: &Arc<SetDir>, name: &str, len: u64) -> Result<Self, L2dError> {
        let path = dir.path().join(name);
        let file = OpenOptions::new()
            .read(true)
            .write(true)
            .open(&path)
            .map_err(|error| failed("opening", &path, &error))?;
        let found = file
            .metadata()
            .map_err(|error| failed("reading the length of", &path, &error))?
            .len();
        if found != len {
            return Err(L2dError::Runtime {
                detail: format!(
                    "{} holds {found} bytes where {len} were written",
                    path.display()
                ),
            });
        }
        Ok(Self::new(
            Backing::Disk {
                file,
                path,
                _dir: dir.clone(),
            },
            len,
        ))
    }

    /// `bytes` in memory as a table. The caller has asked the budget for them.
    pub fn from_bytes(bytes: Vec<u8>) -> Self {
        let len = bytes.len() as u64;
        Self::new(Backing::Memory(bytes), len)
    }

    pub fn byte_len(&self) -> u64 {
        self.len
    }

    pub fn is_on_disk(&self) -> bool {
        matches!(*self.backing(), Backing::Disk { .. })
    }

    /// What the table takes in memory.
    pub fn held_bytes(&self) -> u64 {
        match &*self.backing() {
            Backing::Memory(bytes) => bytes.capacity() as u64,
            Backing::Disk { .. } => 0,
        }
    }

    /// What the table takes in the work directory.
    pub fn disk_bytes(&self) -> u64 {
        match &*self.backing() {
            Backing::Memory(_) => 0,
            Backing::Disk { .. } => self.len,
        }
    }

    /// Moves a table in memory to the new file `name` of `dir` and returns what its
    /// memory form took, which is free when this returns; 0 for a table on disk.
    ///
    /// The file is written straight from the memory form, which readers go on reading
    /// meanwhile. The disk form is then published by one swap: it waits for the reads
    /// that started before it, and reads after it read the file. The bytes are the
    /// same in both forms, so a reader that reads some blocks before the swap and some
    /// after reads one table. When writing the file fails, the file is removed and the
    /// table stays in memory, unchanged.
    ///
    /// Nothing is allocated beyond the file's path and its handle; the caller has
    /// asked the budget for those and for what the disk form keeps of them.
    pub fn move_to_disk(&self, dir: &Arc<SetDir>, name: &str) -> Result<u64, L2dError> {
        if self.is_on_disk() {
            return Ok(0);
        }
        let path = dir.path().join(name);
        let file = OpenOptions::new()
            .read(true)
            .write(true)
            .create_new(true)
            .open(&path)
            .and_then(|file| file.set_len(self.len).map(|()| file))
            .map_err(|error| failed("creating", &path, &error))?;
        let written: std::io::Result<bool> = match &*self.backing() {
            Backing::Memory(bytes) => {
                let mut at = 0u64;
                bytes
                    .chunks(MOVE_CHUNK_BYTES)
                    .try_for_each(|chunk| {
                        write_at(&file, at, chunk)?;
                        at += chunk.len() as u64;
                        Ok(())
                    })
                    .map(|()| true)
            }
            // Only the worker moves tables, one after the other.
            Backing::Disk { .. } => Ok(false),
        };
        match written {
            Ok(true) => {}
            Ok(false) => {
                drop(file);
                let _ = std::fs::remove_file(&path);
                return Ok(0);
            }
            Err(error) => {
                drop(file);
                let _ = std::fs::remove_file(&path);
                return Err(failed("writing", &path, &error));
            }
        }
        let disk = Backing::Disk {
            file,
            path,
            _dir: dir.clone(),
        };
        let memory = std::mem::replace(
            &mut *self.backing.write().unwrap_or_else(PoisonError::into_inner),
            disk,
        );
        let freed = match &memory {
            Backing::Memory(bytes) => bytes.capacity() as u64,
            Backing::Disk { .. } => 0,
        };
        // No read uses it any more: the swap waited for the last one.
        drop(memory);
        Ok(freed)
    }

    fn beyond() -> L2dError {
        L2dError::Runtime {
            detail: "a cell lies beyond its table".into(),
        }
    }

    pub fn read(&self, at: u64, out: &mut [u8]) -> Result<(), L2dError> {
        if at
            .checked_add(out.len() as u64)
            .is_none_or(|end| end > self.len)
        {
            return Err(Self::beyond());
        }
        match &*self.backing() {
            Backing::Memory(bytes) => {
                out.copy_from_slice(&bytes[at as usize..at as usize + out.len()]);
                Ok(())
            }
            Backing::Disk { file, path, .. } => {
                read_at(file, at, out).map_err(|error| failed("reading", path, &error))
            }
        }
    }

    pub fn write(&mut self, at: u64, data: &[u8]) -> Result<(), L2dError> {
        if at
            .checked_add(data.len() as u64)
            .is_none_or(|end| end > self.len)
        {
            return Err(Self::beyond());
        }
        match self.backing_mut() {
            Backing::Memory(bytes) => {
                bytes[at as usize..at as usize + data.len()].copy_from_slice(data);
                Ok(())
            }
            Backing::Disk { file, path, .. } => {
                write_at(file, at, data).map_err(|error| failed("writing", path, &error))
            }
        }
    }
}

impl Drop for Table {
    fn drop(&mut self) {
        let backing = std::mem::replace(self.backing_mut(), Backing::Memory(Vec::new()));
        if let Backing::Disk { file, path, _dir } = backing {
            drop(file);
            let _ = std::fs::remove_file(&path);
            // The directory goes after its file, when this was its last table.
            drop(_dir);
        }
    }
}

/// The score of every original of a snapshot under one frozen scorer: four bytes a
/// row, not a number where the scorer gave none or was not asked.
pub(crate) struct Scores {
    table: Table,
    rows: u64,
}

impl Scores {
    /// The bytes of one block of scores.
    pub const BLOCK_BYTES: usize = BLOCK_ROWS as usize * 4;

    pub fn bytes_for(rows: u64) -> u64 {
        rows.saturating_mul(4).max(4)
    }

    /// No score for any row, in memory. The caller has asked the budget for
    /// [`Scores::bytes_for`].
    pub fn in_memory(rows: u64) -> Self {
        let mut table = Table::in_memory(Self::bytes_for(rows), 0);
        if let Backing::Memory(bytes) = table.backing_mut() {
            for cell in bytes.as_chunks_mut::<4>().0 {
                *cell = f32::NAN.to_le_bytes();
            }
        }
        Self { table, rows }
    }

    /// A file for the scores of `rows` rows, to be written block by block.
    pub fn on_disk(dir: &Arc<SetDir>, rows: u64) -> Result<Self, L2dError> {
        Ok(Self {
            table: Table::on_disk(dir, "scores.bin", Self::bytes_for(rows))?,
            rows,
        })
    }

    pub fn held_bytes(&self) -> u64 {
        self.table.held_bytes()
    }

    pub fn disk_bytes(&self) -> u64 {
        self.table.disk_bytes()
    }

    /// The table, for a move to disk ([`Table::move_to_disk`]).
    pub fn table(&self) -> &Table {
        &self.table
    }

    pub fn get(&self, row: u64) -> Result<f32, L2dError> {
        let mut cell = [0u8; 4];
        self.table.read(row * 4, &mut cell)?;
        Ok(f32::from_le_bytes(cell))
    }

    pub fn set(&mut self, row: u64, score: f32) -> Result<(), L2dError> {
        self.table.write(row * 4, &score.to_le_bytes())
    }

    /// Reads the scores of the block that starts at `first` into `out`, which holds
    /// [`Scores::BLOCK_BYTES`], and returns how many rows the block has.
    pub fn read_block(&self, first: u64, out: &mut [u8]) -> Result<usize, L2dError> {
        let rows = BLOCK_ROWS.min(self.rows.saturating_sub(first)) as usize;
        self.table.read(first * 4, &mut out[..rows * 4])?;
        Ok(rows)
    }

    /// Writes the first `rows` scores of `block` as the block that starts at `first`.
    pub fn write_block(&mut self, first: u64, block: &[u8], rows: usize) -> Result<(), L2dError> {
        self.table.write(first * 4, &block[..rows * 4])
    }
}

/// The score at `at` of a block read with [`Scores::read_block`].
pub(crate) fn score_in(block: &[u8], at: usize) -> f32 {
    f32::from_le_bytes(block[at * 4..at * 4 + 4].try_into().expect("4 bytes"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn both_placements_read_what_was_written_and_a_file_goes_with_its_table() {
        let root = tempfile::tempdir().unwrap();
        let dir = SetDir::create(root.path().join("set-1")).unwrap();
        let mut tables = [
            Table::in_memory(10_000, 0),
            Table::on_disk(&dir, "cells.bin", 10_000).unwrap(),
        ];
        for table in &mut tables {
            table.write(9_990, &[7u8; 10]).unwrap();
            table.write(0, &[1, 2, 3]).unwrap();
            let mut out = [9u8; 12];
            table.read(9_988, &mut out).unwrap();
            assert_eq!(out, [0, 0, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7]);
            table.read(1, &mut out[..3]).unwrap();
            assert_eq!(out[..3], [2, 3, 0]);
            assert!(table.read(9_995, &mut out).is_err());
            assert!(table.write(10_000, &[1]).is_err());
        }
        assert_eq!(tables[0].held_bytes(), 10_000);
        assert_eq!(tables[0].disk_bytes(), 0);
        assert!(tables[1].is_on_disk());
        assert_eq!(tables[1].held_bytes(), 0);
        assert_eq!(tables[1].disk_bytes(), 10_000);
        let path = dir.path().to_path_buf();
        drop(dir);
        assert!(path.join("cells.bin").exists());
        drop(tables);
        assert!(!path.exists(), "the directory goes with its last table");
    }

    #[test]
    fn scores_start_as_no_number_in_memory_and_are_written_in_blocks_on_disk() {
        let root = tempfile::tempdir().unwrap();
        let dir = SetDir::create(root.path().join("set-1")).unwrap();
        let mut memory = Scores::in_memory(5);
        assert!(memory.get(4).unwrap().is_nan());
        memory.set(2, 0.5).unwrap();
        assert_eq!(memory.get(2).unwrap(), 0.5);
        assert_eq!(memory.held_bytes(), 20);
        let mut disk = Scores::on_disk(&dir, BLOCK_ROWS + 3).unwrap();
        let mut block = vec![0u8; Scores::BLOCK_BYTES];
        block[..4].copy_from_slice(&1.5f32.to_le_bytes());
        block[8..12].copy_from_slice(&f32::NAN.to_le_bytes());
        disk.write_block(BLOCK_ROWS, &block, 3).unwrap();
        assert_eq!(disk.read_block(BLOCK_ROWS, &mut block).unwrap(), 3);
        assert_eq!(score_in(&block, 0), 1.5);
        assert!(score_in(&block, 2).is_nan());
        assert_eq!(disk.get(BLOCK_ROWS).unwrap(), 1.5);
        assert_eq!(disk.disk_bytes(), (BLOCK_ROWS + 3) * 4);
    }

    /// A table of `len` bytes that differ from row to row.
    fn patterned(len: usize) -> (Table, Vec<u8>) {
        let bytes: Vec<u8> = (0..len).map(|at| (at * 7 + at / 251) as u8).collect();
        (Table::from_bytes(bytes.clone()), bytes)
    }

    #[test]
    fn a_moved_table_reads_the_same_bytes_from_disk_and_frees_its_memory_form() {
        let root = tempfile::tempdir().unwrap();
        let dir = SetDir::create(root.path().join("moved-1")).unwrap();
        let len = 3 * MOVE_CHUNK_BYTES + 12_345;
        let (table, bytes) = patterned(len);
        let capacity = table.held_bytes();
        let ((freed, path), heap) = crate::test_heap::measure(|| {
            let freed = table.move_to_disk(&dir, "states.bin").unwrap();
            (freed, dir.path().join("states.bin"))
        });
        assert_eq!(freed, capacity);
        // The move writes from the memory form: it allocates its path and the
        // handle of its file, not a copy.
        assert!(
            heap <= super::super::relocate::MOVE_FIXED_BYTES,
            "a move allocated {heap} bytes at its peak"
        );
        assert!(table.is_on_disk());
        assert_eq!(table.held_bytes(), 0);
        assert_eq!(table.disk_bytes(), len as u64);
        assert_eq!(std::fs::read(&path).unwrap(), bytes);
        let mut out = vec![0u8; 70_001];
        for at in [0, MOVE_CHUNK_BYTES - 5, len - out.len()] {
            table.read(at as u64, &mut out).unwrap();
            assert_eq!(out, bytes[at..at + out.len()]);
        }
        // A table on disk is not moved again.
        assert_eq!(table.move_to_disk(&dir, "again.bin").unwrap(), 0);
        assert!(!dir.path().join("again.bin").exists());
        let dir_path = dir.path().to_path_buf();
        drop(dir);
        drop(table);
        assert!(!path.exists() && !dir_path.exists());
    }

    #[test]
    fn what_a_moved_table_keeps_in_memory_is_its_disk_form() {
        let root = tempfile::tempdir().unwrap();
        let dir = SetDir::create(root.path().join("moved-1")).unwrap();
        let (table, _) = patterned(200_000);
        let freed = table.held_bytes();
        let before = crate::test_heap::live();
        assert_eq!(table.move_to_disk(&dir, "scores.bin").unwrap(), freed);
        let kept = (crate::test_heap::live() + freed).saturating_sub(before);
        assert!(
            kept <= super::super::relocate::DISK_FORM_BYTES,
            "the disk form keeps {kept} bytes"
        );
    }

    #[test]
    fn a_read_in_flight_keeps_the_memory_form_until_it_ends() {
        let root = tempfile::tempdir().unwrap();
        let dir = SetDir::create(root.path().join("moved-1")).unwrap();
        let (table, bytes) = patterned(300_000);
        let table = Arc::new(table);
        // A read that started before the move: it holds the memory form.
        let reading = table.backing();
        let mover = {
            let (table, dir) = (table.clone(), dir.clone());
            std::thread::spawn(move || table.move_to_disk(&dir, "occurrences.bin").unwrap())
        };
        let file = dir.path().join("occurrences.bin");
        let started = std::time::Instant::now();
        while std::fs::read(&file).map_or(true, |found| found != bytes) {
            assert!(started.elapsed() < std::time::Duration::from_secs(30));
            std::thread::yield_now();
        }
        std::thread::sleep(std::time::Duration::from_millis(50));
        // The file is written; the swap waits for the read, which still reads memory.
        assert!(
            !mover.is_finished(),
            "the move did not wait for a read in flight"
        );
        match &*reading {
            Backing::Memory(memory) => assert_eq!(memory[..], bytes[..]),
            Backing::Disk { .. } => panic!("the read in flight lost its memory form"),
        }
        drop(reading);
        assert_eq!(mover.join().unwrap(), bytes.len() as u64);
        assert!(table.is_on_disk());
        let mut out = vec![0u8; bytes.len()];
        table.read(0, &mut out).unwrap();
        assert_eq!(out, bytes);
    }

    #[test]
    fn readers_read_one_table_while_it_moves() {
        use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
        let root = tempfile::tempdir().unwrap();
        let dir = SetDir::create(root.path().join("moved-1")).unwrap();
        let (table, bytes) = patterned(5 * MOVE_CHUNK_BYTES);
        let (table, bytes) = (Arc::new(table), Arc::new(bytes));
        let stop = Arc::new(AtomicBool::new(false));
        let seen = Arc::new([AtomicU64::new(0), AtomicU64::new(0)]);
        let readers: Vec<_> = (0..3)
            .map(|reader| {
                let (table, bytes, stop, seen) =
                    (table.clone(), bytes.clone(), stop.clone(), seen.clone());
                std::thread::spawn(move || {
                    let mut block = vec![0u8; 16_384 + reader];
                    let mut at = 0usize;
                    // Until the table was read from disk at least once.
                    while !stop.load(Ordering::Relaxed) || seen[1].load(Ordering::Relaxed) == 0 {
                        let placement = table.is_on_disk() as usize;
                        let end = (at + block.len()).min(bytes.len());
                        table.read(at as u64, &mut block[..end - at]).unwrap();
                        assert_eq!(block[..end - at], bytes[at..end], "at {at}");
                        seen[placement].fetch_add(1, Ordering::Relaxed);
                        at = if end == bytes.len() { 0 } else { end };
                    }
                })
            })
            .collect();
        while seen[0].load(Ordering::Relaxed) < 100 {
            std::thread::yield_now();
        }
        assert_eq!(
            table.move_to_disk(&dir, "states.bin").unwrap(),
            bytes.len() as u64
        );
        stop.store(true, Ordering::Relaxed);
        for reader in readers {
            reader.join().unwrap();
        }
        assert!(seen[0].load(Ordering::Relaxed) >= 100 && seen[1].load(Ordering::Relaxed) > 0);
    }

    #[test]
    fn a_disk_without_room_is_refused_with_both_figures() {
        let root = tempfile::tempdir().unwrap();
        assert!(require_disk(root.path(), 4_096, Some(4_096), "a table").is_ok());
        match require_disk(root.path(), 4_097, Some(4_096), "the membership of a view") {
            Err(L2dError::Refused { reason }) => {
                assert!(
                    reason.starts_with("the membership of a view needs "),
                    "{reason}"
                );
                assert!(reason.contains("(4097 bytes) of disk space"), "{reason}");
                assert!(reason.contains("(4096 bytes) is free"), "{reason}");
            }
            other => panic!("{other:?}"),
        }
        assert!(require_disk(root.path(), 1, None, "a table").is_ok());
    }
}
