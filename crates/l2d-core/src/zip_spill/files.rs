//! The files of deduplication on disk: its directory taken, its state made with its
//! buffers and what it holds, the files created, the freeze of the set, the keys of the
//! rows handed out and the rows written to their partitions; and the files removed when
//! it is dropped.

use std::fs::{File, OpenOptions};
use std::io::{BufWriter, Write};
use std::path::Path;

use crate::error::L2dError;
use crate::parts::WorkDir;

use super::{
    BUFFER_BYTES, DiskDedup, PARTITIONS, Partition, RECORD_HEADER, SPILL_HELD, Spill, buffer_for,
    failed,
};

/// Creates the directory `dir`, or takes it when it is empty.
fn take_directory(dir: &Path) -> Result<(), L2dError> {
    if dir.exists() {
        let holds_something = match std::fs::read_dir(dir) {
            Ok(mut entries) => entries.next().is_some(),
            Err(_) => true,
        };
        if holds_something {
            return Err(L2dError::Refused {
                reason: format!(
                    "the directory for deduplication on disk, {}, exists and is not an empty \
                     directory; nothing in it was touched",
                    dir.display()
                ),
            });
        }
    }
    std::fs::create_dir_all(dir).map_err(|error| failed("creating", dir, &error))
}

impl Spill {
    fn new(dir: &Path, max_set_texts: Option<u64>, made: Option<WorkDir>, buffer: usize) -> Self {
        Self {
            dir: dir.to_path_buf(),
            max_set_texts,
            keeps_counts: made.is_none(),
            made,
            buffer,
            files: Vec::new(),
            keys_path: dir.join("keys.bin"),
            keys: None,
            counts_path: dir.join("counts.bin"),
            counts: None,
            partitions: None,
            report: DiskDedup {
                set_texts: 0,
                spilled_records: 0,
                spilled_bytes: 0,
                spilled_distinct: 0,
                partitions: PARTITIONS as u32,
            },
        }
    }

    /// Takes the directory `dir`: creates it, or uses it when it is empty. The key of
    /// every row handed out is written from here on, for the occurrence counts.
    pub(crate) fn create(dir: &Path, max_set_texts: Option<u64>) -> Result<Self, L2dError> {
        take_directory(dir)?;
        let mut spill = Self::new(dir, max_set_texts, None, BUFFER_BYTES);
        let keys_path = spill.keys_path.clone();
        spill.keys = Some(spill.new_file(&keys_path)?);
        Ok(spill)
    }

    /// Takes `dedup/` below the work directory `work`, which was just made because the
    /// set is about to be frozen; `work` is removed again as far as it is empty when
    /// the value is dropped. Keeps no occurrence counts. `room` is what is left for its
    /// buffers ([`buffer_for`]).
    pub(crate) fn create_in(
        work: WorkDir,
        max_set_texts: Option<u64>,
        room: u64,
    ) -> Result<Self, L2dError> {
        let dir = work.path().join("dedup");
        if let Err(error) = take_directory(&dir) {
            work.remove_created();
            return Err(error);
        }
        Ok(Self::new(&dir, max_set_texts, Some(work), buffer_for(room)))
    }

    /// The directory of the files.
    pub(crate) fn dir(&self) -> &Path {
        &self.dir
    }

    /// What this value holds in memory until the end of the read.
    pub(crate) fn held(&self) -> u64 {
        match self.keeps_counts {
            true => SPILL_HELD,
            false => ((PARTITIONS + 2) * self.buffer) as u64,
        }
    }

    pub(super) fn new_file(&mut self, path: &Path) -> Result<BufWriter<File>, L2dError> {
        let file = OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(path)
            .map_err(|error| failed("creating", path, &error))?;
        self.files.push(path.to_path_buf());
        Ok(BufWriter::with_capacity(self.buffer, file))
    }

    /// Whether the set in memory is frozen.
    pub(crate) fn frozen(&self) -> bool {
        self.partitions.is_some()
    }

    /// What was done on disk; `None` while the set in memory takes every text.
    pub(crate) fn report(&self) -> Option<DiskDedup> {
        self.frozen().then_some(self.report)
    }

    /// Distinct texts among the rows on disk, once they are deduplicated.
    pub(crate) fn spilled_distinct(&self) -> u64 {
        self.report.spilled_distinct
    }

    /// Freezes the set in memory at `set_texts` texts: rows not in it go to disk from
    /// here on.
    pub(crate) fn freeze(&mut self, set_texts: u64) {
        if self.partitions.is_some() {
            return;
        }
        self.report.set_texts = set_texts;
        self.partitions = Some(
            (0..PARTITIONS)
                .map(|index| Partition {
                    path: self.dir.join(format!("partition-{index:02}.bin")),
                    writer: None,
                    records: 0,
                    counted_records: 0,
                    counted_distinct: 0,
                })
                .collect(),
        );
    }

    /// Notes the key of a row that was handed out during the read.
    pub(crate) fn note_key(&mut self, key: &[u8; 16]) -> Result<(), L2dError> {
        match &mut self.keys {
            Some(keys) => keys
                .write_all(key)
                .map_err(|error| failed("writing", &self.keys_path, &error)),
            None => Ok(()),
        }
    }

    /// Writes a row whose text is not in the frozen set to its partition. Whether the
    /// partition still fits is checked between batches ([`Spill::check_partitions`]).
    pub(crate) fn spill(
        &mut self,
        key: &[u8; 16],
        position: u64,
        occurrences: u32,
        text: &str,
    ) -> Result<(), L2dError> {
        let index = usize::from(key[0]) % PARTITIONS;
        let not_frozen = || L2dError::Runtime {
            detail: "deduplication on disk: a row was written before the set was frozen".into(),
        };
        let (path, has_file) = match &self.partitions {
            Some(partitions) => (
                partitions[index].path.clone(),
                partitions[index].writer.is_some(),
            ),
            None => return Err(not_frozen()),
        };
        let new_file = match has_file {
            true => None,
            false => Some(self.new_file(&path)?),
        };
        let partition = match &mut self.partitions {
            Some(partitions) => &mut partitions[index],
            None => return Err(not_frozen()),
        };
        if new_file.is_some() {
            partition.writer = new_file;
        }
        let Some(writer) = &mut partition.writer else {
            return Err(not_frozen());
        };
        let mut header = [0u8; RECORD_HEADER];
        header[..16].copy_from_slice(key);
        header[16..24].copy_from_slice(&position.to_le_bytes());
        header[24..28].copy_from_slice(&occurrences.to_le_bytes());
        header[28..32].copy_from_slice(&(text.len() as u32).to_le_bytes());
        writer
            .write_all(&header)
            .and_then(|()| writer.write_all(text.as_bytes()))
            .map_err(|error| failed("writing", &path, &error))?;
        partition.records += 1;
        self.report.spilled_records += 1;
        self.report.spilled_bytes += (RECORD_HEADER + text.len()) as u64;
        Ok(())
    }
}

impl Drop for Spill {
    fn drop(&mut self) {
        self.keys = None;
        self.counts = None;
        self.partitions = None;
        for file in &self.files {
            let _ = std::fs::remove_file(file);
        }
        // Only an empty directory goes: what is not from here stays.
        let _ = std::fs::remove_dir(&self.dir);
        if let Some(work) = &self.made {
            work.remove_created();
        }
    }
}
