//! One reader thread at work: the archive file read at a position of its own, the guard
//! that notes the end of a reader, and the reader taking entries, reading their lines
//! into pieces and handing them on.

use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::sync::Arc;
use std::sync::atomic::Ordering;
use std::sync::mpsc::TryRecvError;

use crate::zip_directory::{DataFault, locate_data};

use super::super::{MAX_ENTRY_LINES, entry_lines, judge, short_reason};
use super::{
    Ending, EntrySkip, Gone, Judged, PIECE_LINES, PIECES_PER_READER, Piece, PieceLine, Reader,
    Shared, piece_text_capacity,
};

/// The archive file read at a position of its own: several readers share one handle
/// and none moves the position of another.
struct FileAt {
    file: Arc<File>,
    at: u64,
}

impl Read for FileAt {
    fn read(&mut self, out: &mut [u8]) -> std::io::Result<usize> {
        #[cfg(windows)]
        let count = std::os::windows::fs::FileExt::seek_read(&*self.file, out, self.at)?;
        #[cfg(unix)]
        let count = std::os::unix::fs::FileExt::read_at(&*self.file, out, self.at)?;
        self.at += count as u64;
        Ok(count)
    }
}

impl Seek for FileAt {
    fn seek(&mut self, to: SeekFrom) -> std::io::Result<u64> {
        let beyond = || std::io::Error::new(std::io::ErrorKind::InvalidInput, "seek out of range");
        self.at = match to {
            SeekFrom::Start(at) => at,
            SeekFrom::Current(by) => self.at.checked_add_signed(by).ok_or_else(beyond)?,
            SeekFrom::End(by) => self
                .file
                .metadata()?
                .len()
                .checked_add_signed(by)
                .ok_or_else(beyond)?,
        };
        Ok(self.at)
    }
}

/// Notes the end of a reader, also when it panics.
struct Running(Arc<Shared>);

impl Drop for Running {
    fn drop(&mut self) {
        self.0.claims().running -= 1;
        self.0.changed.notify_all();
    }
}

impl Reader {
    pub(super) fn run(mut self) {
        let _running = Running(Arc::clone(&self.shared));
        while let Some(index) = self.claim() {
            if self.read_entry(index).is_err() {
                return;
            }
        }
    }

    /// Takes the next entry and notes it; `None` when there is none or the readers
    /// are to stop.
    fn claim(&self) -> Option<usize> {
        let mut claims = self.shared.claims();
        if self.shared.stop.load(Ordering::Relaxed) || claims.next == self.opened.len() {
            return None;
        }
        let index = self.opened[claims.next] as usize;
        claims.next += 1;
        claims.taken.push_back((index, self.id));
        drop(claims);
        self.shared.changed.notify_all();
        Some(index)
    }

    /// An empty piece: one given back, a new one while fewer than
    /// [`PIECES_PER_READER`] are made, or one given back after a wait.
    fn piece(&mut self, entry: usize) -> Result<Piece, Gone> {
        let mut piece = match self.empty.try_recv() {
            Ok(piece) => piece,
            Err(TryRecvError::Empty) if self.made < PIECES_PER_READER => {
                self.made += 1;
                Piece::new(piece_text_capacity(self.max_record_bytes))
            }
            Err(TryRecvError::Empty) => self.empty.recv().map_err(|_| Gone)?,
            Err(TryRecvError::Disconnected) => return Err(Gone),
        };
        piece.entry = entry;
        piece.text.clear();
        piece.lines.clear();
        piece.end = None;
        Ok(piece)
    }

    fn hand_on(&self, piece: Piece) -> Result<(), Gone> {
        if self.shared.stop.load(Ordering::Relaxed) {
            return Err(Gone);
        }
        self.full.send(piece).map_err(|_| Gone)
    }

    /// Reads the entry at `index` as [`super::ZipInput::open_entry`] and the batches
    /// would, and hands its lines on.
    fn read_entry(&mut self, index: usize) -> Result<(), Gone> {
        let mut piece = self.piece(index)?;
        let ending = self.read_lines(index, &mut piece)?;
        piece.end = Some(ending);
        self.hand_on(piece)
    }

    /// The lines of the entry into pieces; `piece` is the one being filled. How the
    /// entry ended.
    fn read_lines(&mut self, index: usize, piece: &mut Piece) -> Result<Ending, Gone> {
        let directory = Arc::clone(&self.directory);
        let entry = &directory[index];
        let mut data = FileAt {
            file: Arc::clone(&self.file),
            at: 0,
        };
        match locate_data(&mut data, entry, self.file_bytes) {
            Ok(at) => data.at = at,
            Err(DataFault::Damaged(reason)) => {
                return Ok(Ending::Skipped(EntrySkip::Damaged(short_reason(reason))));
            }
            Err(DataFault::Io(error)) => return Ok(Ending::FileFailed(error.to_string())),
        }
        let (lines, failure) = entry_lines(data, entry, std::mem::take(&mut self.spare));
        if let Some(error) = failure.borrow().as_ref() {
            return Ok(Ending::FileFailed(error.clone()));
        }
        let mut lines = match lines {
            Ok(lines) => lines,
            Err(skip) => return Ok(Ending::Skipped(skip)),
        };
        let capacity = piece_text_capacity(self.max_record_bytes);
        let mut line_number = 0u64;
        let ending = loop {
            let read = if line_number == MAX_ENTRY_LINES {
                Err(format!("it has more than {MAX_ENTRY_LINES} lines"))
            } else {
                lines
                    .next_line_until(&mut self.line, self.max_record_bytes, || {
                        self.shared.stop.load(Ordering::Relaxed)
                    })
                    .map_err(|error| format!("reading stopped after line {line_number}: {error}"))
            };
            let read = match read {
                Ok(Some(read)) => read,
                Ok(None) => break Ending::Read,
                Err(reason) => {
                    if self.shared.stop.load(Ordering::Relaxed) {
                        return Err(Gone);
                    }
                    // The file could not be read: the run fails. Anything else is
                    // the entry's data.
                    if let Some(error) = failure.borrow().as_ref() {
                        break Ending::FileFailed(error.clone());
                    }
                    break Ending::Skipped(EntrySkip::Damaged(short_reason(reason)));
                }
            };
            line_number += 1;
            let judged = judge(&self.line, &read);
            let text_bytes = match judged {
                Judged::Text(_) => self.line.len(),
                _ => 0,
            };
            if piece.lines.len() == PIECE_LINES || piece.text.len() + text_bytes > capacity {
                // Handed on before an empty one is asked for: a reader never holds a
                // full piece while it waits.
                self.hand_on(std::mem::take(piece))?;
                *piece = self.piece(index)?;
            }
            piece.text.extend_from_slice(&self.line[..text_bytes]);
            piece.lines.push(PieceLine {
                judged,
                text_bytes: text_bytes as u32,
                source_bytes: read.source_bytes,
            });
        };
        self.spare = lines.buffer;
        Ok(ending)
    }
}
