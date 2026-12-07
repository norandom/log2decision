//! The source: a file opened read-only and read front to back in small pieces, with the
//! SHA-256 of its raw bytes, the window of bytes a reader may still ask for, and its
//! lines.

use std::fs::File;
use std::io::{BufRead, BufReader, Read};
use std::path::{Path, PathBuf};

use sha2::{Digest, Sha256};

use crate::error::L2dError;
use crate::memory::RecordLimit;

use super::{READ_BYTES, hex};

// --- The source --------------------------------------------------------------------------

pub(super) const BYTE_ORDER_MARK: &[u8] = b"\xef\xbb\xbf";

/// A source file opened read-only and read front to back in small pieces.
///
/// As a [`Read`] it gives the content without a leading UTF-8 byte-order mark. Every
/// byte of the file, the mark included, goes into the SHA-256 that [`Source::finish`]
/// returns, so the hash is that of the raw file although the file is never in memory
/// as a whole.
pub struct Source {
    path: PathBuf,
    file: File,
    size: u64,
    hasher: Sha256,
    started: bool,
    /// Bytes read while looking for the byte-order mark that are content.
    head: Vec<u8>,
    read_size: usize,
    pub(super) window: Option<Window>,
    pub(super) failure: Option<SourceFailure>,
}

pub(super) enum SourceFailure {
    /// The file could not be read.
    Read(L2dError),
    /// The record being read is larger than the [`RecordLimit`].
    RecordTooLarge,
}

impl Source {
    /// Opens the file at `path`.
    ///
    /// Any failure to open or read it reports [`L2dError::Missing`] with the path as
    /// expected location.
    pub fn open(path: &Path) -> Result<Self, L2dError> {
        let file = File::open(path).map_err(|error| missing(path, &error))?;
        let size = file
            .metadata()
            .map_err(|error| missing(path, &error))?
            .len();
        Ok(Self {
            path: path.to_path_buf(),
            file,
            size,
            hasher: Sha256::new(),
            started: false,
            head: Vec::new(),
            read_size: READ_BYTES,
            window: None,
            failure: None,
        })
    }

    /// Hands out at most `bytes` bytes per read (at least one). The result of a read
    /// does not depend on it; tests use small values to put the end of a read inside a
    /// record, a line end or the byte-order mark.
    pub fn with_read_size(mut self, bytes: usize) -> Self {
        self.read_size = bytes.max(1);
        self
    }

    /// The path the source was opened at.
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// The size of the file in bytes when it was opened.
    pub fn size(&self) -> u64 {
        self.size
    }

    /// The source as lines; a line longer than `limit` allows is refused.
    pub fn lines(self, limit: RecordLimit) -> Lines {
        Lines {
            reader: BufReader::with_capacity(READ_BYTES, self),
            limit,
            position: 0,
        }
    }

    /// Reads what is left of the file and returns the lower-case hexadecimal SHA-256 of
    /// all its bytes.
    pub fn finish(mut self) -> Result<String, L2dError> {
        self.window = None;
        let mut rest = [0u8; 4096];
        loop {
            match self.read(&mut rest) {
                Ok(0) => break,
                Ok(_) => {}
                Err(error) => return Err(self.failed(&error, None)),
            }
        }
        Ok(hex(&self.hasher.finalize()))
    }

    /// The error for a failed read: what the source noted, or `error` itself.
    /// `record` is the limit and the position of the record that was being read.
    fn failed(&mut self, error: &std::io::Error, record: Option<(RecordLimit, u64)>) -> L2dError {
        match (self.failure.take(), record) {
            (Some(SourceFailure::Read(failure)), _) => failure,
            (Some(SourceFailure::RecordTooLarge), Some((limit, position))) => {
                limit.refusal(position)
            }
            _ => missing(&self.path, error),
        }
    }

    fn read_file(&mut self, out: &mut [u8]) -> std::io::Result<usize> {
        loop {
            match self.file.read(out) {
                Ok(count) => {
                    self.hasher.update(&out[..count]);
                    return Ok(count);
                }
                Err(error) if error.kind() == std::io::ErrorKind::Interrupted => {}
                Err(error) => {
                    self.failure = Some(SourceFailure::Read(missing(&self.path, &error)));
                    return Err(error);
                }
            }
        }
    }

    /// Reads the first three bytes and drops them when they are the byte-order mark.
    fn start(&mut self) -> std::io::Result<()> {
        let mut head = [0u8; BYTE_ORDER_MARK.len()];
        let mut filled = 0;
        while filled < head.len() {
            match self.read_file(&mut head[filled..])? {
                0 => break,
                count => filled += count,
            }
        }
        if &head[..filled] != BYTE_ORDER_MARK {
            self.head = head[..filled].to_vec();
        }
        self.started = true;
        Ok(())
    }
}

impl Read for Source {
    fn read(&mut self, out: &mut [u8]) -> std::io::Result<usize> {
        if out.is_empty() {
            return Ok(0);
        }
        if !self.started {
            self.start()?;
        }
        let wanted = out.len().min(self.read_size);
        let count = if self.head.is_empty() {
            self.read_file(&mut out[..wanted])?
        } else {
            let count = wanted.min(self.head.len());
            out[..count].copy_from_slice(&self.head[..count]);
            self.head.drain(..count);
            count
        };
        if let Some(window) = &mut self.window
            && !window.push(&out[..count])
        {
            self.failure = Some(SourceFailure::RecordTooLarge);
            return Err(std::io::Error::other("a record is larger than allowed"));
        }
        Ok(count)
    }
}

fn missing(path: &Path, error: &std::io::Error) -> L2dError {
    let item = if error.kind() == std::io::ErrorKind::NotFound {
        "input file".to_string()
    } else {
        format!("readable input file ({error})")
    };
    L2dError::Missing {
        item,
        expected_at: path.to_path_buf(),
    }
}

/// The bytes a reader has taken from a [`Source`] and may still ask for: from the start
/// of the record being read to the end of what the reader read ahead.
pub(super) struct Window {
    pub(super) bytes: Vec<u8>,
    /// The offset of `bytes[0]` in the content.
    pub(super) base: u64,
    /// The offset before which nothing is asked for any more.
    pub(super) keep_from: u64,
    /// How many bytes may be kept.
    pub(super) limit: u64,
}

impl Window {
    /// Appends `bytes`; `false` when more than the limit would have to be kept.
    fn push(&mut self, bytes: &[u8]) -> bool {
        let done = (self.keep_from - self.base) as usize;
        if done >= READ_BYTES || done == self.bytes.len() {
            self.bytes.drain(..done);
            self.base = self.keep_from;
        }
        self.bytes.extend_from_slice(bytes);
        self.base + self.bytes.len() as u64 - self.keep_from <= self.limit
    }

    /// The content from offset `start` to offset `end`.
    pub(super) fn get(&self, start: u64, end: u64) -> &[u8] {
        let at = |offset: u64| offset.saturating_sub(self.base) as usize;
        self.bytes.get(at(start)..at(end)).unwrap_or_default()
    }

    /// Lets go of everything before offset `end`.
    pub(super) fn done_before(&mut self, end: u64) {
        let read = self.base + self.bytes.len() as u64;
        self.keep_from = end.clamp(self.keep_from, read);
    }
}

/// The lines of a [`Source`], without their `\n` or `\r\n` terminators.
///
/// A final terminator does not start another line; an empty source has no lines.
pub struct Lines {
    reader: BufReader<Source>,
    limit: RecordLimit,
    position: u64,
}

impl Lines {
    /// Reads the next line into `line` and returns how many source bytes it took, its
    /// terminator included; `None` at the end of the source.
    ///
    /// A line longer than the record limit is [`L2dError::Refused`], naming its
    /// position; it is not read to its end.
    pub fn next_line(&mut self, line: &mut Vec<u8>) -> Result<Option<u64>, L2dError> {
        line.clear();
        self.position += 1;
        let mut taken = 0u64;
        loop {
            let buffer = match self.reader.fill_buf() {
                Ok(buffer) => buffer,
                Err(error) => return Err(self.reader.get_mut().failed(&error, None)),
            };
            if buffer.is_empty() {
                if taken == 0 {
                    return Ok(None);
                }
                break;
            }
            let end = buffer.iter().position(|byte| *byte == b'\n');
            let used = end.map_or(buffer.len(), |end| end + 1);
            line.extend_from_slice(&buffer[..end.unwrap_or(used)]);
            self.reader.consume(used);
            taken += used as u64;
            if line.len() as u64 > self.limit.max_bytes {
                return Err(self.limit.refusal(self.position));
            }
            if end.is_some() {
                break;
            }
        }
        if line.last() == Some(&b'\r') {
            line.pop();
        }
        Ok(Some(taken))
    }

    /// The source, once all lines are read.
    pub fn into_source(self) -> Source {
        self.reader.into_inner()
    }
}
