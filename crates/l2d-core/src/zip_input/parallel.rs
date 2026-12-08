//! Reading several entries of an archive at once (task 1.19).
//!
//! # What runs where
//!
//! A reader thread takes the next entry to be opened, in directory order, and reads it
//! as the calling thread would: it finds the entry's data, inflates it, splits it into
//! lines and judges every line as the validation pass does ([`super::judge`]: too long,
//! blank, not UTF-8, or a text with its row digest). It hands the lines on in pieces
//! ([`Piece`]): the texts one after the other, and per line what was judged. The last
//! piece of an entry says how the entry ended: read to its end, not read (with the
//! reason), or a failed read of the archive file.
//!
//! The calling thread takes the pieces entry by entry in directory order, and line by
//! line does what it does with a line it read itself: counts the record, notes the
//! skipped ones, hands the texts to the batch, cuts the batches, parses them,
//! deduplicates them, and goes to disk when the set is frozen. So the records arrive in
//! the order of a read of one entry after the other, every step after the reading is
//! the same code on the same thread, and the batches, the rows, the counts, the
//! summary and the point of every refusal are those of that read, whatever the timing
//! of the reader threads.
//!
//! # Order
//!
//! A reader takes an entry and notes which reader took it in one step, under one lock,
//! so the notes are in directory order. The calling thread takes the note of the entry
//! it is at, and then the pieces of that reader, which come in the order the reader
//! made them. A reader takes its next entry only after the last piece of the one
//! before, so the pieces of one reader are in directory order too.
//!
//! # Memory
//!
//! A reader makes at most [`PIECES_PER_READER`] pieces of a fixed size and reuses
//! them: the calling thread gives every piece back when it has taken its lines, and a
//! reader whose pieces are all on their way waits. What a reader holds is therefore
//! fixed ([`reader_bytes`]): the readers of one entry, the line being read, its pieces
//! and its stack. It is counted against the memory limit for every reader from the
//! first batch on, and a number of readers that does not fit is refused before a
//! reader is started. A reader that waits for pieces cannot hold up the entry the
//! calling thread is at: its pieces that are on their way are all of that entry, since
//! every entry before it has been taken.
//!
//! # The end
//!
//! When the batches are let go (at the end, on an error, or when the caller stops),
//! the readers are told to stop, the channels close, and the threads are joined before
//! anything else is let go.

mod reader;

use std::collections::VecDeque;
use std::fs::File;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{Receiver, Sender, channel};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError};
use std::thread::JoinHandle;

use crate::error::L2dError;
use crate::zip_directory::DirectoryEntry;

use super::{EntrySkip, Judged, STREAM_BYTES};

// Named by intra-doc links only.
#[cfg(doc)]
use super::ZipInput;

/// The text bytes a piece holds before it is handed on (at least one line of the
/// maximum record length).
pub(super) const PIECE_TEXT_BYTES: usize = 256 * 1024;
/// The most lines a piece holds.
pub(super) const PIECE_LINES: usize = 1024;
/// The most pieces a reader makes; it reuses them. 16 MiB of text a reader can read
/// ahead: while the calling thread parses and deduplicates a batch (up to 65,536 rows,
/// some 26 MB of text on the AIT archive) the readers go on. Measured on the AIT
/// archive (`ingest --entry *.log`, 512 MB, 2 entries at once, single runs, task 1.19):
/// 8 pieces 30.6 s, 64 pieces 27.5 s, 128 pieces 25.9 s, against 32.9 s for one entry
/// at a time; 64 was taken as the middle between time and memory.
pub(super) const PIECES_PER_READER: u64 = 64;
/// The stack of a reader thread: it is counted whole.
const READER_STACK_BYTES: usize = 256 * 1024;
/// What a reader holds beside its stack, its readers, its line and its pieces: the
/// thread's own records, the two channels, its note in the queue.
const READER_FIXED_BYTES: u64 = 16 * 1024;

/// One line of a piece: what was judged, and the bytes it took in the entry.
#[derive(Debug, Clone, Copy)]
pub(super) struct PieceLine {
    pub judged: Judged,
    /// The bytes of its text in [`Piece::text`]; 0 for a line that is not a text.
    pub text_bytes: u32,
    /// The bytes the line took in the entry, its terminator included.
    pub source_bytes: u64,
}

/// How an entry ended, in its last piece.
#[derive(Debug)]
pub(super) enum Ending {
    /// Read to its end.
    Read,
    /// Not read, or not to its end: why.
    Skipped(EntrySkip),
    /// A read of the archive file failed: the message.
    FileFailed(String),
}

/// Lines of one entry, in order, as a reader hands them on. The default holds nothing
/// and takes no memory.
#[derive(Debug, Default)]
pub(super) struct Piece {
    /// The index of the entry in the directory.
    pub entry: usize,
    /// The texts of the lines that are texts, one after the other.
    pub text: Vec<u8>,
    pub lines: Vec<PieceLine>,
    /// Set on the last piece of an entry.
    pub end: Option<Ending>,
}

impl Piece {
    fn new(text_capacity: usize) -> Self {
        Self {
            entry: 0,
            text: Vec::with_capacity(text_capacity),
            lines: Vec::with_capacity(PIECE_LINES),
            end: None,
        }
    }
}

/// The text a piece can hold without growing: a line of the maximum record length
/// always fits an empty piece.
fn piece_text_capacity(max_record_bytes: u64) -> usize {
    PIECE_TEXT_BYTES.max(max_record_bytes as usize)
}

/// What one reader thread holds while it reads, in bytes: the readers of one entry, the
/// line being read (counted twice, as for a read on the calling thread), its pieces,
/// its stack and its records.
pub(super) fn reader_bytes(max_record_bytes: u64) -> u64 {
    let piece = piece_text_capacity(max_record_bytes) as u64
        + (PIECE_LINES * size_of::<PieceLine>()) as u64
        + size_of::<Piece>() as u64;
    STREAM_BYTES
        + 2 * max_record_bytes
        + PIECES_PER_READER * piece
        + READER_STACK_BYTES as u64
        + READER_FIXED_BYTES
}

/// Which entries are taken: by whom, in order.
struct Claims {
    /// The next of the entries to be opened to take.
    next: usize,
    /// Entry and reader, in the order they were taken (directory order).
    taken: VecDeque<(usize, usize)>,
    /// The readers still running.
    running: usize,
}

struct Shared {
    claims: Mutex<Claims>,
    /// Notified when an entry is taken and when a reader ends.
    changed: Condvar,
    stop: AtomicBool,
}

impl Shared {
    fn claims(&self) -> MutexGuard<'_, Claims> {
        self.claims.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

/// The calling thread is gone or asked the readers to stop.
struct Gone;

/// One reader thread.
struct Reader {
    id: usize,
    file: Arc<File>,
    file_bytes: u64,
    directory: Arc<Vec<DirectoryEntry>>,
    /// The entries to be opened, by index, in directory order.
    opened: Arc<Vec<u32>>,
    max_record_bytes: u64,
    shared: Arc<Shared>,
    full: Sender<Piece>,
    empty: Receiver<Piece>,
    made: u64,
    /// The line buffer of the entry read last, for the next one.
    spare: Vec<u8>,
    line: Vec<u8>,
}

/// The reader threads of one read, and the calling thread's end of their channels.
pub(super) struct Readers {
    shared: Arc<Shared>,
    full: Vec<Receiver<Piece>>,
    empty: Vec<Sender<Piece>>,
    threads: Vec<JoinHandle<()>>,
}

impl Readers {
    /// Starts `count` readers over the entries `opened` (indices in directory order).
    pub(super) fn start(
        file: &File,
        file_bytes: u64,
        directory: &Arc<Vec<DirectoryEntry>>,
        opened: Vec<u32>,
        max_record_bytes: u64,
        count: usize,
    ) -> std::io::Result<Self> {
        let file = Arc::new(file.try_clone()?);
        let opened = Arc::new(opened);
        let shared = Arc::new(Shared {
            claims: Mutex::new(Claims {
                next: 0,
                taken: VecDeque::with_capacity(count * PIECES_PER_READER as usize + 1),
                running: count,
            }),
            changed: Condvar::new(),
            stop: AtomicBool::new(false),
        });
        let mut readers = Self {
            shared: Arc::clone(&shared),
            full: Vec::with_capacity(count),
            empty: Vec::with_capacity(count),
            threads: Vec::with_capacity(count),
        };
        for id in 0..count {
            let (full_in, full_out) = channel();
            let (empty_in, empty_out) = channel();
            let reader = Reader {
                id,
                file: Arc::clone(&file),
                file_bytes,
                directory: Arc::clone(directory),
                opened: Arc::clone(&opened),
                max_record_bytes,
                shared: Arc::clone(&shared),
                full: full_in,
                empty: empty_out,
                made: 0,
                spare: Vec::new(),
                line: Vec::with_capacity(max_record_bytes as usize + 1),
            };
            let spawned = std::thread::Builder::new()
                .name(format!("l2d-zip-reader-{id}"))
                .stack_size(READER_STACK_BYTES)
                .spawn(move || reader.run());
            match spawned {
                Ok(thread) => {
                    readers.full.push(full_out);
                    readers.empty.push(empty_in);
                    readers.threads.push(thread);
                }
                Err(error) => {
                    // The readers not started are not running; the others stop when
                    // `readers` is let go.
                    shared.claims().running -= count - id;
                    return Err(error);
                }
            }
        }
        Ok(readers)
    }

    /// The first piece of the entry at `index`, which must be the next entry to be
    /// opened, and the reader that reads it.
    pub(super) fn first(&mut self, index: usize) -> Result<(usize, Piece), L2dError> {
        let mut claims = self.shared.claims();
        let reader = loop {
            if let Some(&(entry, reader)) = claims.taken.front() {
                claims.taken.pop_front();
                if entry != index {
                    return Err(L2dError::Runtime {
                        detail: format!(
                            "the readers of the archive took entry {} where entry {} was next",
                            entry + 1,
                            index + 1
                        ),
                    });
                }
                break reader;
            }
            if claims.running == 0 {
                return Err(stopped(index));
            }
            claims = self
                .shared
                .changed
                .wait(claims)
                .unwrap_or_else(PoisonError::into_inner);
        };
        drop(claims);
        Ok((reader, self.next(reader, index)?))
    }

    /// The next piece of `reader`, which reads the entry at `index`.
    pub(super) fn next(&mut self, reader: usize, index: usize) -> Result<Piece, L2dError> {
        let piece = self.full[reader].recv().map_err(|_| stopped(index))?;
        if piece.entry != index {
            return Err(L2dError::Runtime {
                detail: format!(
                    "a reader of the archive handed on a line of entry {} where entry {} was \
                     read",
                    piece.entry + 1,
                    index + 1
                ),
            });
        }
        Ok(piece)
    }

    /// Gives a piece whose lines were taken back to its reader.
    pub(super) fn give_back(&mut self, reader: usize, piece: Piece) {
        // A reader that ended no longer needs it.
        let _ = self.empty[reader].send(piece);
    }
}

/// A reader ended before it handed on the end of the entry at `index`: it panicked,
/// or could not be started.
fn stopped(index: usize) -> L2dError {
    L2dError::Runtime {
        detail: format!(
            "a reader of the archive stopped before the end of entry {}",
            index + 1
        ),
    }
}

impl Drop for Readers {
    fn drop(&mut self) {
        self.shared.stop.store(true, Ordering::Relaxed);
        self.shared.changed.notify_all();
        // Closing the channels wakes a reader that waits for a piece or hands one on.
        self.full.clear();
        self.empty.clear();
        for thread in self.threads.drain(..) {
            let _ = thread.join();
        }
    }
}

#[cfg(test)]
mod hardening_tests;
