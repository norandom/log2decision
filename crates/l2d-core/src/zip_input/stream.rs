//! The stream of one entry: its content held to the size and CRC-32 its directory entry
//! declares, the first bytes that decide whether it is text or another archive, its
//! lines read without their terminators within the maximum record length, the judgment
//! of each line, and the archive file under its readers, whose failures are noted apart
//! from damaged data.

use std::io::{BufReader, Cursor, Read};
use std::rc::Rc;

use crate::input::{READ_BYTES, row_digest};
use crate::types::Label;
use crate::zip_directory::DirectoryEntry;

use super::{BYTE_ORDER_MARK, EntrySkip, FileFailure, GZIP_MAGIC, TEXT_CHECK_BYTES, short_reason};

// --- The stream of one entry ---------------------------------------------------------------

/// The content of an entry while it is read: counts the bytes and their CRC-32, and
/// holds them to what the directory declares.
struct Checked<R> {
    inner: R,
    crc: flate2::Crc,
    read: u64,
    declared_bytes: u64,
    declared_crc: u32,
    ended: bool,
}

fn damaged_data(what: String) -> std::io::Error {
    std::io::Error::new(std::io::ErrorKind::InvalidData, what)
}

impl<R: Read> Read for Checked<R> {
    fn read(&mut self, out: &mut [u8]) -> std::io::Result<usize> {
        if self.ended || out.is_empty() {
            return Ok(0);
        }
        let count = self.inner.read(out)?;
        if count == 0 {
            self.ended = true;
            if self.read != self.declared_bytes {
                return Err(damaged_data(format!(
                    "it holds {} bytes, its directory entry declares {}",
                    self.read, self.declared_bytes
                )));
            }
            if self.crc.sum() != self.declared_crc {
                return Err(damaged_data("it fails its checksum".into()));
            }
            return Ok(0);
        }
        self.read += count as u64;
        if self.read > self.declared_bytes {
            self.ended = true;
            return Err(damaged_data(format!(
                "it holds more than the {} bytes its directory entry declares",
                self.declared_bytes
            )));
        }
        self.crc.update(&out[..count]);
        Ok(count)
    }
}

/// Reads into `out` until it is full or the reader ends.
fn read_full(reader: &mut impl Read, out: &mut [u8]) -> std::io::Result<usize> {
    let mut filled = 0;
    while filled < out.len() {
        match reader.read(&mut out[filled..]) {
            Ok(0) => break,
            Ok(count) => filled += count,
            Err(error) if error.kind() == std::io::ErrorKind::Interrupted => {}
            Err(error) => return Err(error),
        }
    }
    Ok(filled)
}

/// The first [`TEXT_CHECK_BYTES`] of a reader, or all of it when it is shorter.
fn read_head(reader: &mut impl Read) -> std::io::Result<Vec<u8>> {
    let mut head = vec![0u8; TEXT_CHECK_BYTES];
    let filled = read_full(reader, &mut head)?;
    head.truncate(filled);
    Ok(head)
}

/// Whether content that starts with `head` is an archive or a compressed file (gzip is
/// judged by the caller).
fn is_nested_archive(head: &[u8]) -> bool {
    const STARTS: [&[u8]; 8] = [
        b"PK\x03\x04",         // zip
        b"PK\x05\x06",         // zip without entries
        b"PK\x07\x08",         // zip in parts
        b"\xfd7zXZ\x00",       // xz
        b"\x28\xb5\x2f\xfd",   // zstd
        b"7z\xbc\xaf\x27\x1c", // 7z
        b"\x04\x22\x4d\x18",   // lz4
        b"\x1f\x9d",           // compress
    ];
    let bzip2 = head.len() >= 10
        && head.starts_with(b"BZh")
        && head[3].is_ascii_digit()
        && head[4..10] == [0x31, 0x41, 0x59, 0x26, 0x53, 0x59];
    let lzip = head.len() >= 5 && head.starts_with(b"LZIP") && head[4] <= 1;
    let tar = head.get(257..262) == Some(b"ustar");
    STARTS.iter().any(|start| head.starts_with(start)) || bzip2 || lzip || tar
}

/// Whether `head` is text: no NUL byte and valid UTF-8. A character cut off at the end
/// of a full head is not held against it.
fn is_text(head: &[u8]) -> bool {
    if head.contains(&0) {
        return false;
    }
    match std::str::from_utf8(head) {
        Ok(_) => true,
        Err(error) => error.error_len().is_none() && head.len() == TEXT_CHECK_BYTES,
    }
}

/// One line as [`EntryLines::next_line`] read it.
pub(super) struct LineRead {
    /// The bytes it took in the entry, its terminator included.
    pub(super) source_bytes: u64,
    /// The bytes of the line without its terminator.
    bytes: u64,
    /// Whether the line is in the caller's buffer; `false` when it is longer than the
    /// maximum record length.
    kept: bool,
}

/// The lines of one entry, without their `\n` or `\r\n` terminators.
///
/// A final terminator does not start another line; an empty entry has no lines.
pub(super) struct EntryLines {
    reader: Box<dyn Read>,
    pub(super) buffer: Vec<u8>,
    start: usize,
    end: usize,
}

impl EntryLines {
    /// The lines of content that starts with `head` and goes on in `rest`, read
    /// through `buffer` (its content does not matter).
    pub(super) fn new(head: &[u8], rest: Box<dyn Read>, mut buffer: Vec<u8>) -> Self {
        buffer.resize(READ_BYTES.max(head.len()), 0);
        buffer[..head.len()].copy_from_slice(head);
        Self {
            reader: rest,
            buffer,
            start: 0,
            end: head.len(),
        }
    }

    /// Reads the next line into `line`; `None` at the end of the entry.
    ///
    /// A line of more than `max_bytes` bytes is passed over: `line` is left empty and
    /// only its length is counted, so the memory taken does not follow the line.
    pub(super) fn next_line(
        &mut self,
        line: &mut Vec<u8>,
        max_bytes: u64,
    ) -> std::io::Result<Option<LineRead>> {
        self.next_line_until(line, max_bytes, || false)
    }

    pub(super) fn next_line_until(
        &mut self,
        line: &mut Vec<u8>,
        max_bytes: u64,
        mut stopped: impl FnMut() -> bool,
    ) -> std::io::Result<Option<LineRead>> {
        line.clear();
        // One byte more is kept for a carriage return before the line feed.
        let room = max_bytes as usize + 1;
        let mut read = LineRead {
            source_bytes: 0,
            bytes: 0,
            kept: true,
        };
        let mut last = None;
        loop {
            if stopped() {
                return Err(std::io::Error::other("archive reader cancelled"));
            }
            if self.start == self.end {
                let count = loop {
                    if stopped() {
                        return Err(std::io::Error::other("archive reader cancelled"));
                    }
                    match self.reader.read(&mut self.buffer) {
                        Err(error) if error.kind() == std::io::ErrorKind::Interrupted => {}
                        other => break other?,
                    }
                };
                self.start = 0;
                self.end = count;
                if count == 0 {
                    if read.source_bytes == 0 {
                        return Ok(None);
                    }
                    break;
                }
            }
            let piece = &self.buffer[self.start..self.end];
            let feed = piece.iter().position(|byte| *byte == b'\n');
            let used = feed.map_or(piece.len(), |feed| feed + 1);
            let content = &piece[..feed.unwrap_or(used)];
            if let Some(byte) = content.last() {
                last = Some(*byte);
            }
            read.bytes += content.len() as u64;
            if read.kept {
                if line.len() + content.len() > room {
                    read.kept = false;
                    line.clear();
                } else {
                    line.extend_from_slice(content);
                }
            }
            self.start += used;
            read.source_bytes += used as u64;
            if feed.is_some() {
                break;
            }
        }
        if last == Some(b'\r') {
            read.bytes -= 1;
            if read.kept {
                line.pop();
            }
        }
        if read.kept && read.bytes > max_bytes {
            read.kept = false;
            line.clear();
        }
        Ok(Some(read))
    }
}

/// What the validation pass of the lines adapter makes of one line of an entry.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Judged {
    /// Longer than the maximum record length: its length in bytes.
    TooLong(u64),
    /// Blank: nothing but white space.
    Blank,
    NotUtf8,
    /// A text, with the [`row_digest`] of it as an unlabelled record.
    Text(u64),
}

/// Judges the line `line` that `read` describes (the reader of an entry and a reader
/// thread both judge with this).
pub(super) fn judge(line: &[u8], read: &LineRead) -> Judged {
    if !read.kept {
        return Judged::TooLong(read.bytes);
    }
    match std::str::from_utf8(line) {
        Ok(text) if text.trim().is_empty() => Judged::Blank,
        Ok(text) => Judged::Text(row_digest(text, Label::Unknown, None)),
        Err(_) => Judged::NotUtf8,
    }
}

/// The archive file under the readers of an entry. An error of the file itself is
/// noted, so that it can be told from an error of the data (a corrupt stream, a wrong
/// checksum), which the readers above it raise.
struct Watched<R> {
    inner: R,
    failure: FileFailure,
}

impl<R: Read> Read for Watched<R> {
    fn read(&mut self, out: &mut [u8]) -> std::io::Result<usize> {
        loop {
            match self.inner.read(out) {
                Err(error) if error.kind() == std::io::ErrorKind::Interrupted => {}
                Err(error) => {
                    *self.failure.borrow_mut() = Some(error.to_string());
                    return Err(error);
                }
                read => return read,
            }
        }
    }
}

/// The lines of an entry whose data starts where `data` stands, or why the entry is
/// not read; and where a failed read of `data` itself is noted.
pub(super) fn entry_lines(
    data: impl Read + 'static,
    entry: &DirectoryEntry,
    spare: Vec<u8>,
) -> (Result<EntryLines, EntrySkip>, FileFailure) {
    let failure = FileFailure::default();
    let data = Watched {
        inner: data.take(entry.compressed_size),
        failure: Rc::clone(&failure),
    };
    (inflated_lines(data, entry, spare), failure)
}

fn inflated_lines(
    data: impl Read + 'static,
    entry: &DirectoryEntry,
    spare: Vec<u8>,
) -> Result<EntryLines, EntrySkip> {
    let unreadable = |error: std::io::Error| {
        EntrySkip::Damaged(short_reason(format!("it cannot be read: {error}")))
    };
    let buffer = READ_BYTES.min(entry.compressed_size.max(1) as usize);
    let data = BufReader::with_capacity(buffer, data);
    let inflated: Box<dyn Read> = match entry.method {
        0 => Box::new(data),
        _ => Box::new(flate2::bufread::DeflateDecoder::new(data)),
    };
    let mut content = Checked {
        inner: inflated,
        crc: flate2::Crc::new(),
        read: 0,
        declared_bytes: entry.size,
        declared_crc: entry.crc32,
        ended: false,
    };
    let head = read_head(&mut content).map_err(unreadable)?;
    if is_nested_archive(&head) {
        return Err(EntrySkip::NestedArchive);
    }
    let (head, rest): (Vec<u8>, Box<dyn Read>) = if head.starts_with(GZIP_MAGIC) {
        // Members that follow one another are read as one file, as gzip does.
        let outer = BufReader::with_capacity(READ_BYTES / 2, Cursor::new(head).chain(content));
        let mut inner = flate2::bufread::MultiGzDecoder::new(outer);
        let head = read_head(&mut inner).map_err(unreadable)?;
        if is_nested_archive(&head) || head.starts_with(GZIP_MAGIC) {
            return Err(EntrySkip::NestedArchive);
        }
        (head, Box::new(inner))
    } else {
        (head, Box::new(content))
    };
    if !is_text(&head) {
        return Err(EntrySkip::NotText);
    }
    // The byte-order mark of the entry, once. A second U+FEFF is text.
    let text = head.strip_prefix(BYTE_ORDER_MARK).unwrap_or(&head);
    Ok(EntryLines::new(text, rest, spare))
}
