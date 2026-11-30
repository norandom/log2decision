//! The work directory of a scope, reads and writes at an offset of a file, and
//! fixed-width rows in memory or in a file of the work directory.

use std::fs::{self, File};
use std::io;
use std::path::{Path, PathBuf};

use l2d_core::L2dError;
use l2d_core::memory::exact;
use l2d_core::parts::{WorkDir, free_disk_bytes};

use super::{BY_ID, BY_POSITION, COUNTS, KEYS, ORDERED, UNORDERED, corrupt};

/// The work directory of one scope and the files it may hold. What this value made is
/// removed with it.
pub(in crate::scope) struct Work {
    dir: WorkDir,
    /// The free space to compare with in place of the operating system's figure, and
    /// what was written against it.
    free: Option<u64>,
    pub(super) written: u64,
}

impl Work {
    pub(in crate::scope) fn create(path: &Path, free: Option<u64>) -> Result<Self, L2dError> {
        Ok(Self {
            dir: WorkDir::create(path)?,
            free,
            written: 0,
        })
    }

    pub(in crate::scope) fn path(&self) -> &Path {
        self.dir.path()
    }

    pub(super) fn file(&self, name: &str) -> PathBuf {
        self.dir.path().join(name)
    }

    /// [`L2dError::Refused`] with both figures unless `bytes` more fit the disk.
    pub(super) fn require_disk(
        &self,
        bytes: u64,
        what: &str,
        progress: &str,
    ) -> Result<(), L2dError> {
        let free = match self.free {
            Some(given) => given.saturating_sub(self.written),
            None => free_disk_bytes(self.dir.path())?,
        };
        if bytes <= free {
            return Ok(());
        }
        Err(L2dError::Refused {
            reason: format!(
                "the scope's locator index needs {} of disk space in the work directory {} for \
                 {what}, but {} is free there; {progress}",
                exact(bytes),
                self.dir.path().display(),
                exact(free)
            ),
        })
    }
}

impl Drop for Work {
    fn drop(&mut self) {
        for name in [KEYS, COUNTS, BY_POSITION, BY_ID, UNORDERED, ORDERED] {
            let _ = fs::remove_file(self.file(name));
        }
        self.dir.remove_created();
    }
}

#[cfg(windows)]
pub(crate) fn read_at(file: &File, mut at: u64, mut out: &mut [u8]) -> io::Result<()> {
    use std::os::windows::fs::FileExt;
    while !out.is_empty() {
        match file.seek_read(out, at) {
            Ok(0) => return Err(io::ErrorKind::UnexpectedEof.into()),
            Ok(read) => {
                out = &mut out[read..];
                at += read as u64;
            }
            Err(error) if error.kind() == io::ErrorKind::Interrupted => {}
            Err(error) => return Err(error),
        }
    }
    Ok(())
}

#[cfg(windows)]
pub(crate) fn write_at(file: &File, mut at: u64, mut data: &[u8]) -> io::Result<()> {
    use std::os::windows::fs::FileExt;
    while !data.is_empty() {
        match file.seek_write(data, at) {
            Ok(0) => return Err(io::ErrorKind::WriteZero.into()),
            Ok(written) => {
                data = &data[written..];
                at += written as u64;
            }
            Err(error) if error.kind() == io::ErrorKind::Interrupted => {}
            Err(error) => return Err(error),
        }
    }
    Ok(())
}

#[cfg(unix)]
pub(crate) fn read_at(file: &File, at: u64, out: &mut [u8]) -> io::Result<()> {
    std::os::unix::fs::FileExt::read_exact_at(file, out, at)
}

#[cfg(unix)]
pub(crate) fn write_at(file: &File, at: u64, data: &[u8]) -> io::Result<()> {
    std::os::unix::fs::FileExt::write_all_at(file, data, at)
}

/// Fixed-width rows, in memory or in a file of the work directory.
pub(super) enum Bytes {
    Memory(Vec<u8>),
    Disk(File),
}

impl Bytes {
    pub(super) fn read(&self, at: u64, out: &mut [u8]) -> Result<(), L2dError> {
        match self {
            Bytes::Memory(bytes) => {
                let from = usize::try_from(at).ok();
                let part = from.and_then(|from| bytes.get(from..from.checked_add(out.len())?));
                out.copy_from_slice(part.ok_or_else(|| corrupt("a row lies beyond its table"))?);
                Ok(())
            }
            Bytes::Disk(file) => read_at(file, at, out)
                .map_err(|error| corrupt(&format!("reading a row from disk failed: {error}"))),
        }
    }

    pub(super) fn write(&mut self, at: u64, data: &[u8]) -> Result<(), L2dError> {
        match self {
            Bytes::Memory(bytes) => {
                let from = usize::try_from(at).ok();
                let part = from.and_then(|from| bytes.get_mut(from..from.checked_add(data.len())?));
                part.ok_or_else(|| corrupt("a row lies beyond its table"))?
                    .copy_from_slice(data);
                Ok(())
            }
            Bytes::Disk(file) => write_at(file, at, data)
                .map_err(|error| corrupt(&format!("writing a row to disk failed: {error}"))),
        }
    }

    pub(super) fn held(&self) -> u64 {
        match self {
            Bytes::Memory(bytes) => bytes.capacity() as u64,
            Bytes::Disk(_) => 0,
        }
    }
}
