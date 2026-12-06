//! The reading cursor of a reopen: the receipt file, the digests its lines feed and
//! what the reopen holds of the budget.

use std::fs::File;
use std::io::BufReader;

use l2d_core::{L2dError, MemoryBudget};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};

use super::super::wire::Fault;
use super::{
    IO_BYTES, Job, MAX_PREAMBLE_BYTES, MAX_STEP_BYTES, PREFIX, ReopenTask, damaged, io, read_line,
    unknown_receipt,
};

/// The sections of a receipt before its trailer, by the digests their lines feed.
#[derive(Clone, Copy, Debug)]
pub(super) enum Section {
    /// The preamble and the header: the receipt's handle only. The content takes the
    /// header without its lineage ([`ReceiptReader::read_header`]).
    Head,
    /// The recipe, the entry names and the judgments: the handle and the content.
    Body,
    /// A row: the handle, the content and the rows.
    Row,
}

/// The digests a receipt's trailer states, as the lines read so far make them.
struct Digests {
    /// Every line before the trailer: the receipt's handle.
    receipt: Sha256,
    /// The header without its lineage and every line after it up to the trailer.
    content: Sha256,
    /// The row lines.
    rows: Sha256,
}

impl Digests {
    /// Reads one line of `section` into `line` and feeds the digests it belongs to.
    fn read(
        &mut self,
        section: Section,
        file: &mut BufReader<File>,
        line: &mut Vec<u8>,
        most: usize,
    ) -> Result<bool, L2dError> {
        let Self {
            receipt,
            content,
            rows,
        } = self;
        match section {
            Section::Head => read_line(file, line, most, &mut [receipt]),
            Section::Body => read_line(file, line, most, &mut [receipt, content]),
            Section::Row => read_line(file, line, most, &mut [receipt, content, rows]),
        }
    }
}

/// The reading cursor of a reopen: the receipt file, the digests every line read
/// feeds, the buffer of the preamble, the entry names and the trailer, and what the
/// reopen holds of the budget. A line is read and hashed in one step, so the digests
/// are always those of the lines read; a share is asked for and held in one step, so
/// the budget always holds what the reopen holds.
pub(super) struct ReceiptReader {
    /// The receipt file, read through a buffer of [`IO_BYTES`].
    file: BufReader<File>,
    /// The digests of the lines read so far.
    digests: Digests,
    /// The buffer of the preamble, the entry names and the trailer.
    line: Vec<u8>,
    /// What the reopen holds of the budget: the worker's base, this reader's buffer and
    /// a line, and every share admitted or kept since.
    held: u64,
}

impl ReceiptReader {
    /// Opens the receipt of the job's task and holds its buffer and a line.
    ///
    /// # Errors
    ///
    /// `unknown_receipt` when the directory holds no such receipt; a refusal when the
    /// budget does not admit the buffer and a line.
    pub(super) fn open(job: &mut Job<'_, '_, ReopenTask>) -> Result<Self, Fault> {
        let task = job.task;
        let file = match File::open(&task.path) {
            Ok(file) => file,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
                return Err(unknown_receipt(&task.receipt));
            }
            Err(error) => return Err(io("opening", &error).into()),
        };
        let worker = &mut *job.worker;
        worker.budget.hold(worker.base);
        let reading = IO_BYTES + MAX_PREAMBLE_BYTES as u64 + 2 * MAX_STEP_BYTES as u64;
        worker
            .budget
            .require_whole(reading, "reading a receipt: its buffer and a line,")?;
        let held = worker.base.saturating_add(reading);
        worker.budget.hold(held);
        Ok(Self {
            file: BufReader::with_capacity(IO_BYTES as usize, file),
            digests: Digests {
                receipt: Sha256::new(),
                content: Sha256::new(),
                rows: Sha256::new(),
            },
            line: Vec::with_capacity(MAX_PREAMBLE_BYTES + 2),
            held,
        })
    }

    /// Asks `budget` for `share` more, for `what`, and holds it.
    pub(super) fn admit(
        &mut self,
        budget: &mut MemoryBudget,
        share: u64,
        what: &str,
    ) -> Result<(), L2dError> {
        budget.require_whole(share, what)?;
        self.keep(budget, share);
        Ok(())
    }

    /// Holds `share` more, which was admitted otherwise.
    pub(super) fn keep(&mut self, budget: &mut MemoryBudget, share: u64) {
        self.held = self.held.saturating_add(share);
        budget.hold(self.held);
    }

    /// Holds what the reopen holds again: the base a relation built next counts from.
    pub(super) fn hold(&self, budget: &mut MemoryBudget) {
        budget.hold(self.held);
    }

    /// Reads one line of at most `most` bytes of `section` into the reader's own buffer;
    /// `None` at the end of the file.
    pub(super) fn read(
        &mut self,
        section: Section,
        most: usize,
    ) -> Result<Option<&[u8]>, L2dError> {
        let read = self
            .digests
            .read(section, &mut self.file, &mut self.line, most)?;
        Ok(read.then_some(&self.line[..]))
    }

    /// Reads one line of at most `most` bytes of `section` into `line`; `false` at the
    /// end of the file.
    pub(super) fn read_into(
        &mut self,
        section: Section,
        line: &mut Vec<u8>,
        most: usize,
    ) -> Result<bool, L2dError> {
        self.digests.read(section, &mut self.file, line, most)
    }

    /// Reads the header line of `header_bytes` bytes and parses it. The content digest
    /// takes it without its lineage.
    ///
    /// # Errors
    ///
    /// A refusal when the line is not as long as the preamble says, or is no JSON
    /// object.
    pub(super) fn read_header(&mut self, header_bytes: usize) -> Result<Value, L2dError> {
        let mut text: Vec<u8> = Vec::with_capacity(header_bytes + 2);
        if !self.read_into(Section::Head, &mut text, header_bytes)? || text.len() != header_bytes {
            return Err(damaged("the header is not as long as the preamble says"));
        }
        let mut header: Value =
            serde_json::from_slice(&text).map_err(|_| damaged("the header is no JSON object"))?;
        drop(text);
        // JSON that is no object has no lineage to take out: indexing it by a key would
        // panic (or, for null, make an object of it).
        if !header.is_object() {
            return Err(damaged("the header is no JSON object"));
        }
        {
            // The content without the lineage, taken out and put back: no copy is made.
            let lineage = header["lineage"].take();
            self.digests.content.update(header.to_string().as_bytes());
            self.digests.content.update(b"\n");
            header["lineage"] = lineage;
        }
        Ok(header)
    }

    /// Reads the trailer, checks that every digest it states is the one recomputed and
    /// that nothing follows it, and closes the file. `rows` is how many rows were read.
    /// Returns the content digest.
    pub(super) fn finish(self, receipt: &str, rows: u64) -> Result<String, L2dError> {
        let Self {
            mut file,
            digests,
            mut line,
            ..
        } = self;
        let receipt_digest = format!("{:x}", digests.receipt.finalize());
        if !read_line(&mut file, &mut line, MAX_PREAMBLE_BYTES, &mut [])? {
            return Err(damaged("it has no trailer"));
        }
        let trailer: Value =
            serde_json::from_slice(&line).map_err(|_| damaged("the trailer is no JSON object"))?;
        let rows_sha256 = format!("{:x}", digests.rows.finalize());
        let content_sha256 = format!("{:x}", digests.content.finalize());
        let expected = format!("{PREFIX}{}", &receipt_digest[..32]);
        if trailer["end"]["rows"] != json!(rows)
            || trailer["end"]["rows_sha256"] != json!(rows_sha256)
            || trailer["end"]["content_sha256"] != json!(content_sha256)
            || trailer["end"]["receipt"] != json!(expected)
            || expected != receipt
        {
            return Err(damaged("its digests are not those of its content"));
        }
        if read_line(&mut file, &mut line, 1, &mut [])? || !line.is_empty() {
            return Err(damaged("it goes on after its trailer"));
        }
        Ok(content_sha256)
    }
}
