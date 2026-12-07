//! Building sorted IDs: the builder that keeps a bounded run in memory, spills sorted
//! runs to temporary files and merges them two at a time, and the merge.

use crate::L2dError;
use std::fs::{self, File};
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::{
    Arc,
    atomic::{AtomicU64, Ordering},
};

use super::{Directory, Disk, ID_BYTES, Ids, WIDTH, failure};

pub(crate) struct Builder {
    cap: usize,
    ids: Vec<String>,
    directory: Option<Arc<Directory>>,
    runs: Vec<Option<PathBuf>>,
    sequence: u64,
}

impl Builder {
    pub(crate) fn new(bytes: u64) -> Self {
        Self {
            cap: (bytes / ID_BYTES).max(1) as usize,
            ids: Vec::new(),
            directory: None,
            runs: Vec::new(),
            sequence: 0,
        }
    }
    pub(crate) fn push(&mut self, id: &str) -> Result<(), L2dError> {
        if id.len() != WIDTH
            || !id
                .bytes()
                .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
        {
            return Err(failure(
                "expected a 64-character lower-case hexadecimal log ID",
            ));
        }
        if self.ids.len() == self.cap {
            self.flush()?;
        }
        self.ids.push(id.into());
        Ok(())
    }
    fn path(&mut self) -> Result<PathBuf, L2dError> {
        if self.directory.is_none() {
            static NEXT: AtomicU64 = AtomicU64::new(0);
            let stamp = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map_err(failure)?
                .as_nanos();
            let path = std::env::temp_dir().join(format!(
                "l2d-mark-ids-{}-{stamp}-{}",
                std::process::id(),
                NEXT.fetch_add(1, Ordering::Relaxed)
            ));
            fs::create_dir(&path).map_err(failure)?;
            self.directory = Some(Arc::new(Directory(path)));
        }
        self.sequence += 1;
        Ok(self
            .directory
            .as_ref()
            .unwrap()
            .0
            .join(format!("{}.ids", self.sequence)))
    }
    fn flush(&mut self) -> Result<(), L2dError> {
        if self.ids.is_empty() {
            return Ok(());
        }
        self.ids.sort_unstable();
        self.ids.dedup();
        let mut path = self.path()?;
        let mut writer = BufWriter::with_capacity(8192, File::create(&path).map_err(failure)?);
        for id in &self.ids {
            writer.write_all(id.as_bytes()).map_err(failure)?;
        }
        writer.flush().map_err(failure)?;
        drop(writer);
        self.ids.clear();
        let mut level = 0;
        loop {
            if level == self.runs.len() {
                self.runs.push(None);
            }
            match self.runs[level].take() {
                None => {
                    self.runs[level] = Some(path);
                    break;
                }
                Some(previous) => {
                    let output = self.path()?;
                    merge(&previous, &path, &output)?;
                    fs::remove_file(previous).map_err(failure)?;
                    fs::remove_file(path).map_err(failure)?;
                    path = output;
                    level += 1;
                }
            }
        }
        Ok(())
    }
    pub(crate) fn finish(mut self) -> Result<Ids, L2dError> {
        if self.directory.is_none() {
            self.ids.sort_unstable();
            self.ids.dedup();
            self.ids.shrink_to_fit();
            return Ok(Ids::Memory(self.ids));
        }
        self.flush()?;
        let mut result: Option<PathBuf> = None;
        for index in 0..self.runs.len() {
            if let Some(run) = self.runs[index].take() {
                result = Some(match result {
                    None => run,
                    Some(previous) => {
                        let output = self.path()?;
                        merge(&previous, &run, &output)?;
                        fs::remove_file(previous).map_err(failure)?;
                        fs::remove_file(run).map_err(failure)?;
                        output
                    }
                });
            }
        }
        let file = File::open(result.unwrap()).map_err(failure)?;
        let count = (file.metadata().map_err(failure)?.len() / WIDTH as u64) as usize;
        Ok(Ids::Disk(Arc::new(Disk {
            file,
            count,
            _directory: self.directory.unwrap(),
        })))
    }
}

fn next(reader: &mut impl Read) -> Result<Option<[u8; WIDTH]>, L2dError> {
    let mut bytes = [0; WIDTH];
    if reader.read(&mut bytes[..1]).map_err(failure)? == 0 {
        return Ok(None);
    }
    reader.read_exact(&mut bytes[1..]).map_err(failure)?;
    Ok(Some(bytes))
}

fn merge(a: &Path, b: &Path, out: &Path) -> Result<(), L2dError> {
    let mut a = BufReader::with_capacity(8192, File::open(a).map_err(failure)?);
    let mut b = BufReader::with_capacity(8192, File::open(b).map_err(failure)?);
    let mut out = BufWriter::with_capacity(8192, File::create(out).map_err(failure)?);
    let (mut left, mut right) = (next(&mut a)?, next(&mut b)?);
    let mut last = None;
    while left.is_some() || right.is_some() {
        let value = if right.is_none() || left.is_some_and(|left| left <= right.unwrap()) {
            let value = left.take().unwrap();
            left = next(&mut a)?;
            value
        } else {
            let value = right.take().unwrap();
            right = next(&mut b)?;
            value
        };
        if last != Some(value) {
            out.write_all(&value).map_err(failure)?;
            last = Some(value);
        }
    }
    out.flush().map_err(failure)
}
