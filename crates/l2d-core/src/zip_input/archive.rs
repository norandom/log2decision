//! The archive opened and what a caller asks of it or tells it: opening it (the
//! settings checked, the file hashed, the directory read), its hash, path and longest
//! entry path, how many entries are read at once, its batches, the occurrences of a
//! text, what it holds, the directory for deduplication on disk and the free-disk check
//! of the freeze, what the caller holds beside it, what the entries to be opened
//! declare, and what deduplication on disk did; with its `Debug` form and the hash of
//! the file.

use std::collections::HashMap;
use std::fmt;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;
use std::sync::Arc;

use sha2::{Digest, Sha256};

use crate::error::L2dError;
use crate::input::{Accepted, PARSE_COST, hex};
use crate::memory::{Batcher, MemoryBudget};
use crate::zip_directory::{DirectoryEntry, read_directory, unreadable};
use crate::zip_spill::Spill;

use super::{
    DiskDedup, EntryReport, EntrySkip, FreezeDisk, FreezeDiskCheck, HASH_READ_BYTES,
    MAX_ENTRIES_AT_ONCE, MAX_RECORD_BYTES, SelectedBytes, ZipBatches, ZipInput, ZipInputSettings,
    table_bytes, text_key,
};

// Named by intra-doc links only.
#[cfg(doc)]
use super::MAX_ENTRIES;

impl fmt::Debug for ZipInput {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ZipInput")
            .field("path", &self.path)
            .field("entries", &self.directory.len())
            .field("next_entry", &self.next_entry)
            .field("records", &self.records)
            .field("distinct_texts", &self.counts.len())
            .finish_non_exhaustive()
    }
}

impl ZipInput {
    /// Opens the archive at `path`: hashes the file and reads its directory.
    ///
    /// The directory is held from here on; what it takes counts against `budget` from
    /// the first batch on ([`ZipInput::held_bytes`]).
    ///
    /// - [`L2dError::InvalidInput`]: a pattern that cannot be used, a maximum record
    ///   length outside 1 to [`MAX_RECORD_BYTES`], a file that is not a zip archive, or
    ///   a directory that is damaged.
    /// - [`L2dError::Missing`]: the file cannot be opened or read.
    /// - [`L2dError::Refused`]: the directory does not fit what `budget` leaves, or
    ///   holds more than [`MAX_ENTRIES`] entries.
    pub fn open(
        path: &Path,
        settings: &ZipInputSettings,
        budget: &MemoryBudget,
    ) -> Result<Self, L2dError> {
        if settings.max_record_bytes == 0 || settings.max_record_bytes > MAX_RECORD_BYTES {
            return Err(L2dError::InvalidInput {
                detail: format!(
                    "the maximum record length must be 1 to {MAX_RECORD_BYTES} bytes, not {}",
                    settings.max_record_bytes
                ),
            });
        }
        if let Some(at_once) = settings.entries_at_once
            && !(1..=MAX_ENTRIES_AT_ONCE).contains(&at_once)
        {
            return Err(L2dError::InvalidInput {
                detail: format!(
                    "the entries read at once must be 1 to {MAX_ENTRIES_AT_ONCE}, not {at_once}"
                ),
            });
        }
        let patterns = settings
            .entries
            .iter()
            .map(|pattern| {
                glob::Pattern::new(pattern).map_err(|error| L2dError::InvalidInput {
                    detail: format!("the entry pattern `{pattern}` cannot be used: {error}"),
                })
            })
            .collect::<Result<Vec<_>, _>>()?;

        let mut file = File::open(path).map_err(|error| unreadable(path, &error))?;
        let file_bytes = file
            .metadata()
            .map_err(|error| unreadable(path, &error))?
            .len();
        let content_sha256 = hash_file(&mut file).map_err(|error| unreadable(path, &error))?;
        let entry_bytes =
            (size_of::<DirectoryEntry>() + size_of::<String>() + size_of::<EntryReport>()) as u64;
        let (directory, names, directory_held) =
            read_directory(&mut file, file_bytes, path, entry_bytes, budget)?;
        let reports = names
            .into_iter()
            .map(|path| EntryReport {
                path,
                records: 0,
                skipped: Some(EntrySkip::NotReached),
            })
            .collect();
        Ok(Self {
            path: path.to_path_buf(),
            file,
            file_bytes,
            content_sha256,
            patterns,
            max_record_bytes: settings.max_record_bytes,
            // The vector moves into the shared value; its entries are not copied.
            directory: Arc::new(directory),
            reports,
            directory_held,
            next_entry: 0,
            counts: HashMap::new(),
            skipped: Vec::new(),
            skipped_held: 0,
            records: 0,
            plan: None,
            spare: Vec::new(),
            spill: None,
            pending: None,
            disk_check: None,
            freeze_disk: None,
            reserved_held: 0,
            beside: 0,
            wanted_at_once: settings.entries_at_once,
            at_once: 1,
            opened_entries: 0,
        })
    }

    /// The SHA-256 of the archive file, in lower-case hexadecimal, taken when it was
    /// opened: the content hash its summary will carry. A caller checks it against what
    /// it was given before it reads a batch (task 1.22: a mark set's input).
    pub fn content_sha256(&self) -> &str {
        &self.content_sha256
    }

    /// The path the archive was opened from.
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// The length in bytes of the longest entry path of the directory, as the entry
    /// reports name it (0 for an empty archive): a bound on what a caller keeps per log
    /// when it keeps a part of the path of the log's entry (task 1.23, the host of an
    /// AIT entry as a group key).
    pub fn longest_entry_path(&self) -> u64 {
        self.reports
            .iter()
            .map(|report| report.path.len() as u64)
            .max()
            .unwrap_or(0)
    }

    /// How many entries are read at once (task 1.19): decided when
    /// [`ZipInput::batches`] is called, from the settings, the memory limit and the
    /// entries that will be opened; 1 before.
    pub fn entries_at_once(&self) -> usize {
        self.at_once
    }

    /// The batches of the archive, within `budget`: every item is the logs frame of the
    /// texts first seen in one batch (module documentation), or the error that ended
    /// the read. After an error nothing more is handed out.
    ///
    /// [`L2dError::Refused`] when what is held for the archive, or the smallest batch
    /// beside it, does not fit the memory limit; the message states the memory needed
    /// and available. A damaged entry is not an error of the read: it is in the entry
    /// reports.
    pub fn batches<'a>(&'a mut self, budget: &'a mut MemoryBudget) -> ZipBatches<'a> {
        // What the entries still to be read declare: only an estimate of the rows.
        let (opened, declared) = self.directory[self.next_entry..]
            .iter()
            .zip(&self.reports[self.next_entry..])
            .filter(|(entry, report)| self.selected(entry, &report.path).is_ok())
            .fold((0u64, 0u64), |(opened, sum), (entry, _)| {
                (opened + 1, sum.saturating_add(entry.size))
            });
        self.choose_at_once(opened, budget);
        ZipBatches {
            batcher: Some(Batcher::new(budget, declared, PARSE_COST)),
            input: self,
            accepted: Accepted::new(),
            current: None,
            line: Vec::new(),
            started: false,
            ended: false,
            budget: None,
            merge: None,
            readers: None,
            reading: None,
            observer: None,
        }
    }

    /// How often `text` occurred in the records read so far; 0 when it did not. The
    /// count stops at `u32::MAX`, the largest count a logs frame holds.
    ///
    /// With deduplication on disk this answers for the texts of the set in memory
    /// only (0 for a text on disk): [`ZipInput::occurrence_counts`] gives the counts
    /// of all rows.
    pub fn occurrences(&self, text: &str) -> u64 {
        self.counts
            .get(&text_key(text))
            .map_or(0, |count| u64::from(*count))
    }

    /// What the archive holds between batches, in bytes: the directory and the entry
    /// reports, the readers of one entry with room for a record of the maximum record
    /// length, the deduplication set, and the skipped records.
    pub fn held_bytes(&self) -> u64 {
        self.directory_held
            + self.readers_held()
            + table_bytes(self.counts.capacity())
            + self.skipped_held
            + self.spill_held()
            + self.beside
    }

    /// Names the directory for deduplication on disk (requirement 13.12): when the set
    /// of distinct texts can no longer grow within the memory limit, the read goes on
    /// there instead of being refused. Call it before [`ZipInput::batches`].
    ///
    /// The directory must be absent or empty; it is created, and removed with the
    /// files in it when the archive is finished or dropped. The file names are made up
    /// by the tool.
    ///
    /// The rows handed out are the same with and without it, in the same order. With
    /// it, the rows on disk are handed out after the last entry was read, in frames of
    /// their own, with their occurrence counts over the archive; and
    /// [`ZipInput::occurrence_counts`] gives the counts of all rows.
    ///
    /// `max_set_texts` is the most distinct texts the set in memory may take before
    /// the read goes on on disk; `None` leaves that to the memory limit.
    ///
    /// [`L2dError::Refused`] when the directory holds something, [`L2dError::Runtime`]
    /// when it cannot be created.
    pub fn spill_into(&mut self, dir: &Path, max_set_texts: Option<u64>) -> Result<(), L2dError> {
        self.spill = Some(Spill::create(dir, max_set_texts)?);
        Ok(())
    }

    /// Names the work directory for deduplication on disk without making it (task
    /// 1.20, remediation): while the set of distinct texts fits the memory the read is
    /// the read without a directory, with nothing made, no disk looked at and nothing
    /// more held. When the set is frozen, the directory `work_dir` is made then (with
    /// the files in `dedup/` below it), the free-disk check is taken then
    /// ([`ZipInput::check_disk_at_freeze`]), the buffers of deduplication on disk are
    /// held from then on, and the read goes on on disk with the rows and counts of a
    /// read in memory. Call it before [`ZipInput::batches`].
    ///
    /// Such a read keeps no occurrence counts of all rows
    /// ([`ZipInput::occurrence_counts`] is an error): for a command that wants only the
    /// summary. What was made is removed when the archive is finished or dropped, the
    /// work directory and the absent directories above it as far as they are empty.
    ///
    /// The directory is not checked here: [`crate::parts::WorkDir::check`] does that.
    /// Failing to make it at the freeze ends the read with that error.
    pub fn spill_when_needed(&mut self, work_dir: &Path, max_set_texts: Option<u64>) {
        self.pending = Some((work_dir.to_path_buf(), max_set_texts));
    }

    /// Has the free space of the work directory's volume checked when the set is
    /// frozen, against what deduplication on disk is estimated to write
    /// ([`SelectedBytes::dedup_disk_bytes`]) and what `check` names beside it. A read
    /// whose set fits the memory takes no check.
    ///
    /// The read is then refused at the freeze, before a row is written to disk, with
    /// both figures and what was read until then ([`L2dError::Refused`]).
    pub fn check_disk_at_freeze(&mut self, check: FreezeDiskCheck) {
        self.disk_check = Some(check);
    }

    /// The free-disk check taken at the freeze; `None` when the set was not frozen or
    /// no check was asked for.
    pub fn freeze_disk(&self) -> Option<&FreezeDisk> {
        self.freeze_disk.as_ref()
    }

    /// Tells the archive what the caller holds in memory beside it for the whole read
    /// (a loaded model, an output buffer): it counts as held from the first batch on.
    pub fn hold_beside(&mut self, bytes: u64) {
        self.beside = bytes;
    }

    /// What the entries that will be opened declare, by the directory alone: their
    /// number, their bytes in the archive and their bytes unpacked. A gzip entry
    /// declares the size of its compressed content.
    pub fn selected_bytes(&self) -> SelectedBytes {
        let mut selected = SelectedBytes::default();
        for (entry, report) in self.directory.iter().zip(&self.reports) {
            if self.selected(entry, &report.path).is_ok() {
                selected.entries += 1;
                selected.packed = selected.packed.saturating_add(entry.compressed_size);
                selected.unpacked = selected.unpacked.saturating_add(entry.size);
            }
        }
        selected
    }

    /// What deduplication on disk did; `None` when no directory was named for it or
    /// the set in memory took every text.
    pub fn disk_dedup(&self) -> Option<DiskDedup> {
        self.spill.as_ref().and_then(Spill::report)
    }
}

/// The lower-case hexadecimal SHA-256 of the whole file.
fn hash_file(file: &mut File) -> std::io::Result<String> {
    let mut hasher = Sha256::new();
    let mut piece = vec![0u8; HASH_READ_BYTES];
    file.seek(SeekFrom::Start(0))?;
    loop {
        match file.read(&mut piece) {
            Ok(0) => break,
            Ok(count) => hasher.update(&piece[..count]),
            Err(error) if error.kind() == std::io::ErrorKind::Interrupted => {}
            Err(error) => return Err(error),
        }
    }
    Ok(hex(&hasher.finalize()))
}
