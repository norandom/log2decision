//! The CSV validation pass: a CSV source with a header row, the end of a standard
//! record, and the records the pass accepts.

use crate::error::L2dError;
use crate::memory::{Batcher, RecordLimit};
use crate::types::Label;

use super::dedup::Dedup;
use super::parse::Accepted;
use super::source::{Source, SourceFailure, Window};
use super::{READ_BYTES, batch_end, batch_step};

// Named by intra-doc links only.
#[cfg(doc)]
use super::parse::row_digest;

// --- The CSV validation pass -------------------------------------------------------------

/// A CSV source with a header row, opened for the validation pass.
pub struct CsvSource {
    reader: csv::Reader<Source>,
    headers: csv::ByteRecord,
    limit: RecordLimit,
}

impl CsvSource {
    /// Reads the header row of `source`. A record larger than `limit` allows is
    /// refused instead of read.
    pub fn open(mut source: Source, limit: RecordLimit) -> Result<Self, L2dError> {
        // The raw bytes of a record are taken from what the CSV reader has read: at
        // most one record and one buffer of the reader ahead of it.
        source.window = Some(Window {
            bytes: Vec::new(),
            base: 0,
            keep_from: 0,
            limit: limit.max_bytes.saturating_add(READ_BYTES as u64),
        });
        let mut reader = csv::ReaderBuilder::new()
            .has_headers(true)
            // Rows of any length are read so that a wrong field count is reported as a
            // skipped record with its position instead of ending the read.
            .flexible(true)
            .buffer_capacity(READ_BYTES)
            .from_reader(source);
        let headers = match reader.byte_headers() {
            Ok(headers) => headers.clone(),
            Err(error) => {
                return Err(match reader.get_mut().failure.take() {
                    Some(SourceFailure::Read(failure)) => failure,
                    Some(SourceFailure::RecordTooLarge) => limit.refusal(0),
                    None => L2dError::InvalidInput {
                        detail: format!("unreadable CSV header: {error}"),
                    },
                });
            }
        };
        Ok(Self {
            reader,
            headers,
            limit,
        })
    }

    /// The header row.
    pub fn headers(&self) -> &csv::ByteRecord {
        &self.headers
    }

    /// Walks all data rows in source order, in batches, and returns the source once it
    /// is read to its end.
    ///
    /// A row whose field count differs from the header is skipped; `line_in_reason`
    /// adds the file line to that reason. Every other row is handed to `check`, which
    /// returns the [`row_digest`] of what it read in the row and the row's label, or
    /// the reason the row cannot be read. Accepted rows are copied for Polars as they
    /// stand in the source; a row that is not in the standard form (see
    /// [`standard_record_end`]) is rewritten into it, so that Polars splits it into the
    /// same fields.
    ///
    /// Whenever `batcher` finds a batch complete, and at the end of the source, the
    /// accepted rows of the batch are handed to `process`, which parses them and pushes
    /// them into the deduplication. `process` is also called for a batch without
    /// accepted rows.
    pub fn validate(
        mut self,
        line_in_reason: bool,
        dedup: &mut Dedup,
        batcher: &mut Batcher<'_>,
        mut check: impl FnMut(&csv::ByteRecord) -> Result<(u64, Label), String>,
        mut process: impl FnMut(&mut Dedup, Accepted) -> Result<(), L2dError>,
    ) -> Result<Source, L2dError> {
        let mut accepted = Accepted::new();
        let mut row = csv::ByteRecord::new();
        let mut position = 0u64;
        loop {
            let more = match self.reader.read_byte_record(&mut row) {
                Ok(more) => more,
                Err(error) => {
                    return Err(match self.reader.get_mut().failure.take() {
                        Some(SourceFailure::Read(failure)) => failure,
                        Some(SourceFailure::RecordTooLarge) => self.limit.refusal(position + 1),
                        None => L2dError::Runtime {
                            detail: format!("reading CSV data row {}: {error}", position + 1),
                        },
                    });
                }
            };
            if !more {
                batch_end(batcher, dedup, accepted, &mut process)?;
                return Ok(self.reader.into_inner());
            }
            position += 1;
            let start = row.position().map_or(0, csv::Position::byte);
            let end = self.reader.position().byte();
            if row.len() != self.headers.len() {
                let line = row
                    .position()
                    .filter(|_| line_in_reason)
                    .map(|at| format!(" (line {})", at.line()))
                    .unwrap_or_default();
                dedup.skip(
                    position,
                    format!(
                        "expected {} fields, found {}{line}",
                        self.headers.len(),
                        row.len()
                    ),
                );
            } else {
                match check(&row) {
                    Ok((digest, label)) => {
                        accepted.record(position, digest, label);
                        let raw = self
                            .reader
                            .get_ref()
                            .window
                            .as_ref()
                            .map_or(&[][..], |window| window.get(start, end));
                        match standard_record_end(raw, &row) {
                            Some(end) => accepted.push_raw(&raw[..end]),
                            None => push_standard_record(&mut accepted, &row),
                        }
                        accepted.push_raw(b"\n");
                    }
                    Err(reason) => dedup.skip(position, reason),
                }
            }
            if let Some(window) = &mut self.reader.get_mut().window {
                window.done_before(end);
            }
            batch_step(
                batcher,
                end.saturating_sub(start),
                dedup,
                &mut accepted,
                &mut process,
            )?;
        }
    }
}

/// Where the fields of `record` end in `raw`, if `raw` is the record in the standard
/// form of RFC 4180 followed only by its line terminator; `None` otherwise.
///
/// In the standard form a field is either enclosed in quotes, with every quote inside
/// doubled, or it holds no quote, comma or line break. CSV readers agree on how such a
/// record splits into fields; they differ on anything else, for example a quote in the
/// middle of an unquoted field or a lone carriage return as line end.
pub fn standard_record_end(raw: &[u8], record: &csv::ByteRecord) -> Option<usize> {
    let mut at = 0;
    for (index, field) in record.iter().enumerate() {
        if index > 0 {
            if raw.get(at) != Some(&b',') {
                return None;
            }
            at += 1;
        }
        if raw.get(at) == Some(&b'"') {
            at += 1;
            for byte in field {
                if raw.get(at) != Some(byte) {
                    return None;
                }
                at += 1;
                if *byte == b'"' {
                    if raw.get(at) != Some(&b'"') {
                        return None;
                    }
                    at += 1;
                }
            }
            if raw.get(at) != Some(&b'"') {
                return None;
            }
            at += 1;
        } else {
            if field
                .iter()
                .any(|byte| matches!(byte, b'"' | b',' | b'\r' | b'\n'))
                || !raw[at..].starts_with(field)
            {
                return None;
            }
            at += field.len();
        }
    }
    raw[at..]
        .iter()
        .all(|byte| matches!(byte, b'\r' | b'\n'))
        .then_some(at)
}

/// Appends `record` in the standard form, every field enclosed in quotes.
fn push_standard_record(accepted: &mut Accepted, record: &csv::ByteRecord) {
    for (index, field) in record.iter().enumerate() {
        if index > 0 {
            accepted.push_raw(b",");
        }
        accepted.push_raw(b"\"");
        for part in field.split_inclusive(|byte| *byte == b'"') {
            accepted.push_raw(part);
            if part.ends_with(b"\"") {
                accepted.push_raw(b"\"");
            }
        }
        accepted.push_raw(b"\"");
    }
}
