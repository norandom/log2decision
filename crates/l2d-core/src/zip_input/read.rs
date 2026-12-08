//! Reading the entries: which entries are opened (entry patterns, kind, encryption,
//! method), opening an entry as lines, a failed read of the archive file, and noting
//! skipped entries and records; the batches as an iterator, their public methods, and
//! the loop that reads entry after entry on the calling thread or takes the lines the
//! reader threads read.

use std::fmt;
use std::io::{Seek, SeekFrom};

use crate::error::L2dError;
use crate::input::SKIPPED_RECORD_BYTES;
use crate::types::{LogsFrame, SkippedRecord};
use crate::zip_directory::{DataFault, DirectoryEntry, EntryKind, locate_data};

use super::parallel::Ending;
use super::{
    DiskDedup, EntrySkip, MAX_ENTRY_LINES, Observer, OpenEntry, Readers, Reading, ZipBatches,
    ZipInput, entry_lines, judge, short_reason,
};

// Named by intra-doc links only.
#[cfg(doc)]
use super::ArchivePosition;

/// How entry patterns match: `*` and `?` match `/` too, so `*.log` selects the logs of
/// every directory.
const PATTERN_OPTIONS: glob::MatchOptions = glob::MatchOptions {
    case_sensitive: true,
    require_literal_separator: false,
    require_literal_leading_dot: false,
};

impl ZipInput {
    /// Whether the entry is one to open, by its directory entry and its path alone.
    pub(super) fn selected(&self, entry: &DirectoryEntry, path: &str) -> Result<(), EntrySkip> {
        if !self.patterns.is_empty()
            && !self
                .patterns
                .iter()
                .any(|pattern| pattern.matches_with(path, PATTERN_OPTIONS))
        {
            return Err(EntrySkip::NoPatternMatch);
        }
        match entry.kind {
            EntryKind::Directory => return Err(EntrySkip::Directory),
            EntryKind::Link => return Err(EntrySkip::Link),
            EntryKind::File => {}
        }
        if entry.encrypted() {
            return Err(EntrySkip::Encrypted);
        }
        if !matches!(entry.method, 0 | 8) {
            return Err(EntrySkip::UnsupportedMethod(entry.method));
        }
        Ok(())
    }

    /// The failure of reading the archive file itself while the entry at `index` was
    /// opened or read: not damage of the entry, an I/O failure of the run.
    fn read_failed(&self, index: usize, error: &dyn fmt::Display) -> L2dError {
        L2dError::Runtime {
            detail: format!(
                "reading {} failed in entry {} of {} after {} records: {error}",
                self.path.display(),
                index + 1,
                self.directory.len(),
                self.records
            ),
        }
    }

    /// Opens the entry at `index` as lines, or says why it is not read (`Ok(Err(..))`).
    ///
    /// [`L2dError::Runtime`] when the archive file itself cannot be read: that is a
    /// failure of the run, not a damaged entry.
    fn open_entry(&mut self, index: usize) -> Result<Result<OpenEntry, EntrySkip>, L2dError> {
        let entry = &self.directory[index];
        if let Err(skip) = self.selected(entry, &self.reports[index].path) {
            return Ok(Err(skip));
        }
        let data_at = match locate_data(&mut self.file, entry, self.file_bytes) {
            Ok(data_at) => data_at,
            Err(DataFault::Damaged(reason)) => {
                return Ok(Err(EntrySkip::Damaged(short_reason(reason))));
            }
            Err(DataFault::Io(error)) => return Err(self.read_failed(index, &error)),
        };
        // A handle of its own for the entry's readers; it shares the file with the
        // archive's, which is not used while the entry is open.
        let data = self
            .file
            .try_clone()
            .and_then(|mut data| data.seek(SeekFrom::Start(data_at)).map(|_| data))
            .map_err(|error| self.read_failed(index, &error))?;
        let (lines, failure) = entry_lines(data, entry, std::mem::take(&mut self.spare));
        if let Some(error) = failure.borrow().as_ref() {
            return Err(self.read_failed(index, error));
        }
        Ok(lines.map(|lines| OpenEntry {
            index,
            lines,
            line: 0,
            failure,
        }))
    }

    /// Notes why the entry at `index` was not read, or not to its end.
    fn skip_entry(&mut self, index: usize, skip: EntrySkip) {
        if let EntrySkip::Damaged(reason) = &skip {
            self.skipped_held += reason.capacity() as u64 + 16;
        }
        self.reports[index].skipped = Some(skip);
    }

    /// Notes that the record at `position` was skipped, and why.
    pub(super) fn skip_record(&mut self, position: u64, reason: impl Into<String>) {
        let mut reason: String = reason.into();
        reason.shrink_to_fit();
        self.skipped_held += SKIPPED_RECORD_BYTES + reason.capacity() as u64;
        self.skipped.push(SkippedRecord { position, reason });
    }
}

fn not_running() -> L2dError {
    L2dError::Runtime {
        detail: "the readers of the archive's entries are not running".into(),
    }
}

impl Iterator for ZipBatches<'_> {
    type Item = Result<LogsFrame, L2dError>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.ended {
            return None;
        }
        match self.advance() {
            Ok(Some(batch)) => Some(Ok(batch)),
            Ok(None) => {
                self.ended = true;
                None
            }
            Err(error) => {
                self.ended = true;
                self.current = None;
                // The reader threads stop and are joined now.
                self.reading = None;
                self.readers = None;
                Some(Err(error))
            }
        }
    }
}

impl<'a> ZipBatches<'a> {
    /// The path of the entry with the index `entry` in the directory, as a position
    /// names it ([`ArchivePosition::entry`]).
    pub fn entry_path(&self, entry: u32) -> Option<&str> {
        self.input
            .reports
            .get(entry as usize)
            .map(|report| report.path.as_str())
    }

    /// Tells the archive, between batches, what the caller now holds beside it, as
    /// [`ZipInput::hold_beside`] does before the read: for a caller whose holding grows
    /// with the batches it takes (the marked positions of task 1.21). It counts from the
    /// end of the next batch on: the batch after that is sized with it, and the read is
    /// refused there, with it named among what is held, when it does not fit. The next
    /// batch was sized already, so a caller keeps in `bytes` the room for what it may
    /// take of that batch as well.
    pub fn hold_beside(&mut self, bytes: u64) {
        self.input.beside = bytes;
    }

    /// What deduplication on disk has done so far, as [`ZipInput::disk_dedup`] says
    /// once the read is over: for a caller that reports, between batches, whether
    /// the read has gone on on disk (triager task 1.2).
    pub fn disk_dedup(&self) -> Option<DiskDedup> {
        self.input.disk_dedup()
    }

    /// Calls `observer` with the packed position ([`ArchivePosition`]) and the text of
    /// every accepted record, repeats included, in the order the records are read: entry
    /// by entry in directory order and line by line, whatever the batch size, the number
    /// of entries read at once or the placement of deduplication. Skipped records are not
    /// observed. An error of `observer` ends the read as any other error does. For a
    /// caller that projects every occurrence of an original while the batches carry only
    /// its first position and its count (triager task 3.1). The observer allocates
    /// nothing here; what it keeps is the caller's to hold.
    pub fn observe(&mut self, observer: &'a mut Observer<'a>) {
        self.observer = Some(observer);
    }

    /// Reads on until a batch with new texts is complete; `None` at the end of the
    /// archive.
    fn advance(&mut self) -> Result<Option<LogsFrame>, L2dError> {
        let Some(batcher) = &mut self.batcher else {
            return self.merged();
        };
        if !self.started {
            self.started = true;
            // What the archive holds counts from the first batch on.
            let held = self.input.require_held(batcher.budget(), 0)?;
            batcher
                .processed(held)
                .map_err(|error| self.input.explained(error, batcher.budget()))?;
            // The readers of several entries were held from here on and fit: they
            // start now.
            if self.input.at_once > 1 {
                self.readers = Some(self.input.start_readers()?);
            }
        }
        if self.input.at_once > 1 {
            return self.advance_at_once();
        }
        loop {
            let Some(entry) = &mut self.current else {
                let index = self.input.next_entry;
                if index == self.input.directory.len() {
                    return self.end();
                }
                self.input.next_entry += 1;
                match self.input.open_entry(index)? {
                    Ok(entry) => self.current = Some(entry),
                    Err(skip) => self.input.skip_entry(index, skip),
                }
                continue;
            };
            let index = entry.index;
            let read = if entry.line == MAX_ENTRY_LINES {
                Err(format!("it has more than {MAX_ENTRY_LINES} lines"))
            } else {
                entry
                    .lines
                    .next_line(&mut self.line, self.input.max_record_bytes)
                    .map_err(|error| format!("reading stopped after line {}: {error}", entry.line))
            };
            let read = match read {
                Ok(Some(read)) => read,
                Ok(None) => {
                    self.input.reports[index].skipped = None;
                    self.close();
                    continue;
                }
                Err(reason) => {
                    // The file could not be read: the run fails. Anything else is the
                    // entry's data.
                    if let Some(error) = entry.failure.borrow().as_ref() {
                        return Err(self.input.read_failed(index, error));
                    }
                    self.input
                        .skip_entry(index, EntrySkip::Damaged(short_reason(reason)));
                    self.close();
                    continue;
                }
            };
            entry.line += 1;
            let line = entry.line;
            let judged = judge(&self.line, &read);
            let text = std::mem::take(&mut self.line);
            let taken = self.take(index, line, judged, &text, read.source_bytes);
            self.line = text;
            if let Some(batch) = taken? {
                return Ok(Some(batch));
            }
        }
    }

    /// [`ZipBatches::advance`] when entries are read at once: the lines come from the
    /// reader threads, entry by entry in directory order, and are taken one by one as
    /// a line read here is.
    fn advance_at_once(&mut self) -> Result<Option<LogsFrame>, L2dError> {
        loop {
            let Some(mut reading) = self.reading.take() else {
                let index = self.input.next_entry;
                if index == self.input.directory.len() {
                    // Every entry was taken: the readers have ended.
                    self.readers = None;
                    return self.end();
                }
                self.input.next_entry += 1;
                if let Err(skip) = self.input.selected(
                    &self.input.directory[index],
                    &self.input.reports[index].path,
                ) {
                    self.input.skip_entry(index, skip);
                    continue;
                }
                let (reader, piece) = self.readers()?.first(index)?;
                self.reading = Some(Reading {
                    index,
                    reader,
                    piece,
                    at: 0,
                    text_at: 0,
                    line: 0,
                });
                continue;
            };
            let index = reading.index;
            if let Some(&line) = reading.piece.lines.get(reading.at) {
                reading.at += 1;
                reading.line += 1;
                let text_end = reading.text_at + line.text_bytes as usize;
                let taken = self.take(
                    index,
                    reading.line,
                    line.judged,
                    &reading.piece.text[reading.text_at..text_end],
                    line.source_bytes,
                );
                reading.text_at = text_end;
                self.reading = Some(reading);
                if let Some(batch) = taken? {
                    return Ok(Some(batch));
                }
                continue;
            }
            // Every line of the piece is taken: the next piece, or the end of the entry.
            let ending = reading.piece.end.take();
            let Some(readers) = self.readers.as_mut() else {
                return Err(not_running());
            };
            let piece = std::mem::take(&mut reading.piece);
            readers.give_back(reading.reader, piece);
            match ending {
                None => {
                    reading.piece = readers.next(reading.reader, index)?;
                    reading.at = 0;
                    reading.text_at = 0;
                    self.reading = Some(reading);
                }
                Some(Ending::Read) => self.input.reports[index].skipped = None,
                Some(Ending::Skipped(skip)) => self.input.skip_entry(index, skip),
                Some(Ending::FileFailed(error)) => {
                    return Err(self.input.read_failed(index, &error));
                }
            }
        }
    }

    fn readers(&mut self) -> Result<&mut Readers, L2dError> {
        self.readers.as_mut().ok_or_else(not_running)
    }
}
