//! The files read back: the deduplicated partitions opened for merging, the counts of
//! the rows handed out from disk written, the readers of the key and count files, a
//! file of fixed-size items read in chunks, and the partitions merged by position.

use std::cmp::Reverse;
use std::collections::BinaryHeap;
use std::fs::File;
use std::io::{BufReader, Read, Write};
use std::path::{Path, PathBuf};

use crate::error::L2dError;

use super::{BUFFER_BYTES, COUNT_CHUNK_ROWS, DISTINCT_HEADER, MergedRows, Spill, failed};

impl Spill {
    /// Opens the deduplicated partitions for merging by position.
    pub(crate) fn merge(&self) -> Result<Merge, L2dError> {
        let mut merge = Merge {
            readers: Vec::new(),
            next: BinaryHeap::new(),
        };
        for partition in self.partitions.iter().flatten() {
            if partition.records == 0 {
                continue;
            }
            let file = File::open(&partition.path)
                .map_err(|error| failed("reading", &partition.path, &error))?;
            merge.readers.push((
                BufReader::with_capacity(self.buffer, file),
                partition.path.clone(),
            ));
            merge.advance(merge.readers.len() - 1)?;
        }
        Ok(merge)
    }

    /// Notes the counts of rows handed out from disk, in the order handed out.
    pub(crate) fn note_counts(&mut self, counts: &[u32]) -> Result<(), L2dError> {
        if !self.keeps_counts {
            return Ok(());
        }
        if self.counts.is_none() {
            let path = self.counts_path.clone();
            self.counts = Some(self.new_file(&path)?);
        }
        let Some(out) = &mut self.counts else {
            return Ok(());
        };
        for count in counts {
            out.write_all(&count.to_le_bytes())
                .map_err(|error| failed("writing", &self.counts_path, &error))?;
        }
        Ok(())
    }

    /// Readers over the keys of the rows handed out during the read and over the
    /// counts of the rows handed out from disk, from their starts.
    pub(crate) fn count_readers(&mut self) -> Result<(CountFile, Option<CountFile>), L2dError> {
        if !self.keeps_counts {
            return Err(L2dError::Runtime {
                detail: "the occurrence counts of the rows are not kept by a read whose \
                         directory for deduplication on disk was made when the set was frozen"
                    .into(),
            });
        }
        if let Some(keys) = &mut self.keys {
            keys.flush()
                .map_err(|error| failed("writing", &self.keys_path, &error))?;
        }
        if let Some(counts) = &mut self.counts {
            counts
                .flush()
                .map_err(|error| failed("writing", &self.counts_path, &error))?;
        }
        let keys = CountFile::open(&self.keys_path, 16)?;
        let counts = match self.counts {
            Some(_) => Some(CountFile::open(&self.counts_path, 4)?),
            None => None,
        };
        Ok((keys, counts))
    }
}

/// A file of fixed-size items, read in chunks.
pub(crate) struct CountFile {
    reader: BufReader<File>,
    path: PathBuf,
    item_bytes: usize,
    buffer: Vec<u8>,
}

impl CountFile {
    fn open(path: &Path, item_bytes: usize) -> Result<Self, L2dError> {
        let file = File::open(path).map_err(|error| failed("reading", path, &error))?;
        Ok(Self {
            reader: BufReader::with_capacity(BUFFER_BYTES, file),
            path: path.to_path_buf(),
            item_bytes,
            buffer: Vec::new(),
        })
    }

    /// The next items, at most [`COUNT_CHUNK_ROWS`], end to end; empty at the end.
    pub(crate) fn next_chunk(&mut self) -> Result<&[u8], L2dError> {
        self.buffer.resize(COUNT_CHUNK_ROWS * self.item_bytes, 0);
        let mut filled = 0;
        while filled < self.buffer.len() {
            match self.reader.read(&mut self.buffer[filled..]) {
                Ok(0) => break,
                Ok(count) => filled += count,
                Err(error) if error.kind() == std::io::ErrorKind::Interrupted => {}
                Err(error) => return Err(failed("reading", &self.path, &error)),
            }
        }
        if filled % self.item_bytes != 0 {
            return Err(failed(
                "reading",
                &self.path,
                &"the file ends inside an item",
            ));
        }
        self.buffer.truncate(filled);
        Ok(&self.buffer)
    }
}

/// The deduplicated partitions, merged by position.
pub(crate) struct Merge {
    readers: Vec<(BufReader<File>, PathBuf)>,
    /// The next row of every partition that has one: position, reader, count, length.
    next: BinaryHeap<Reverse<(u64, usize, u32, u32)>>,
}

impl Merge {
    /// Reads the header of the next row of the reader at `index`, if it has one.
    fn advance(&mut self, index: usize) -> Result<(), L2dError> {
        let (reader, path) = &mut self.readers[index];
        let mut header = [0u8; DISTINCT_HEADER];
        let mut filled = 0;
        while filled < DISTINCT_HEADER {
            match reader.read(&mut header[filled..]) {
                Ok(0) => break,
                Ok(count) => filled += count,
                Err(error) if error.kind() == std::io::ErrorKind::Interrupted => {}
                Err(error) => return Err(failed("reading", path, &error)),
            }
        }
        match filled {
            0 => Ok(()),
            DISTINCT_HEADER => {
                let mut position = [0u8; 8];
                position.copy_from_slice(&header[..8]);
                let word = |at: usize| {
                    u32::from_le_bytes([header[at], header[at + 1], header[at + 2], header[at + 3]])
                };
                self.next.push(Reverse((
                    u64::from_le_bytes(position),
                    index,
                    word(8),
                    word(12),
                )));
                Ok(())
            }
            _ => Err(failed("reading", path, &"the file ends inside a row")),
        }
    }

    /// The next rows in order of position: at most `max_rows`, and no more text than
    /// `max_bytes` unless the first row alone is longer. `None` at the end.
    pub(crate) fn next_rows(
        &mut self,
        max_rows: u64,
        max_bytes: u64,
    ) -> Result<Option<MergedRows>, L2dError> {
        let (mut texts, mut positions, mut counts) = (Vec::new(), Vec::new(), Vec::new());
        let mut bytes: u64 = 0;
        while let Some(Reverse((position, index, count, length))) = self.next.peek().copied() {
            let full =
                texts.len() as u64 >= max_rows.max(1) || bytes + u64::from(length) > max_bytes;
            if full && !texts.is_empty() {
                break;
            }
            self.next.pop();
            let (reader, path) = &mut self.readers[index];
            let mut text = vec![0u8; length as usize];
            reader
                .read_exact(&mut text)
                .map_err(|error| failed("reading", path, &error))?;
            let text = String::from_utf8(text)
                .map_err(|_| failed("reading", path, &"a text is not valid UTF-8"))?;
            bytes += u64::from(length);
            texts.push(text);
            positions.push(position);
            counts.push(count);
            self.advance(index)?;
        }
        Ok((!texts.is_empty()).then_some((texts, positions, counts)))
    }
}
