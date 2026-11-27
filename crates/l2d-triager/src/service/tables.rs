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

mod scores;

pub(crate) use scores::{Scores, score_in};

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

#[cfg(test)]
mod tests;
