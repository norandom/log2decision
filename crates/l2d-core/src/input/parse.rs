//! The accepted batch and parsing it with Polars: the digest of a row, the records one
//! validation pass accepted with the rows Polars must find in them, and the CSV records
//! and JSON lines Polars parses into string columns.

use std::io::Cursor;
use std::sync::Arc;

use polars::prelude::{
    Column, CsvEncoding, CsvReadOptions, DataFrame, DataType, Field, IntoLazy, JsonLineReader,
    PolarsError, Schema, SerReader, col, lit,
};

use crate::error::L2dError;
use crate::types::{Label, LogsFrame};

use super::PARALLEL_PARSE_BYTES;
use super::dedup::{SEEN_BAD, SEEN_GOOD};
use super::source::BYTE_ORDER_MARK;

// --- The accepted batch ------------------------------------------------------------------

/// A digest of one row's text, label and group key (64-bit FNV-1a).
///
/// The validation pass notes the digest of every record it accepts; after parsing, the
/// same digest is taken of every row Polars produced. Equal digests in the same order
/// are the evidence that Polars read the accepted records as the validation pass did.
pub fn row_digest(text: &str, label: Label, group: Option<&str>) -> u64 {
    const OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
    const PRIME: u64 = 0x0000_0100_0000_01b3;
    // 0xFF and 0xFE cannot occur in UTF-8, so the three parts cannot run into each other
    // and an absent group differs from an empty one.
    let parts: [&[u8]; 5] = [
        text.as_bytes(),
        &[0xFF],
        label.as_str().as_bytes(),
        &[0xFF],
        group.map_or(&[0xFE], str::as_bytes),
    ];
    parts.into_iter().flatten().fold(OFFSET, |hash, byte| {
        (hash ^ u64::from(*byte)).wrapping_mul(PRIME)
    })
}

/// The records one validation pass accepted, in source order: their raw bytes for
/// Polars to parse, and what the validation pass expects Polars to find in them.
#[derive(Debug, Default)]
pub struct Accepted {
    raw: Vec<u8>,
    /// Whether a byte-order mark was put in front of `raw` for Polars to drop.
    guarded: bool,
    positions: Vec<u64>,
    digests: Vec<u64>,
    pub(super) good: u64,
    pub(super) bad: u64,
}

impl Accepted {
    pub fn new() -> Self {
        Self::default()
    }

    /// Notes one accepted record: its position, the [`row_digest`] of the text, label
    /// and group key the validation pass read in it, and its label.
    pub fn record(&mut self, position: u64, digest: u64, label: Label) {
        self.positions.push(position);
        self.digests.push(digest);
        match label {
            Label::Good => self.good += 1,
            Label::Bad => self.bad += 1,
            Label::Unknown => {}
        }
    }

    /// Appends raw source bytes for Polars to parse. The caller adds the record
    /// terminator.
    ///
    /// Polars takes U+FEFF at the start of a buffer it parses for a byte-order mark and
    /// drops it, once. Here it is text: the byte-order mark of a source is dropped
    /// where the source is opened, so a record that starts with U+FEFF means it. When
    /// the first record of the batch starts with one, a second one is put in front of
    /// it for Polars to drop. This does not depend on how the bytes are cut into
    /// calls.
    pub fn push_raw(&mut self, bytes: &[u8]) {
        let at_start = !self.guarded && self.raw.len() < BYTE_ORDER_MARK.len();
        self.raw.extend_from_slice(bytes);
        if at_start && self.raw.starts_with(BYTE_ORDER_MARK) {
            self.raw
                .splice(..0, BYTE_ORDER_MARK.iter().copied())
                .for_each(drop);
            self.guarded = true;
        }
    }

    /// The bytes for Polars to parse: the raw bytes of the accepted records, behind a
    /// byte-order mark when the first record starts with U+FEFF (see
    /// [`Accepted::push_raw`]).
    pub fn raw(&self) -> &[u8] {
        &self.raw
    }

    /// The number of accepted records.
    pub fn len(&self) -> usize {
        self.positions.len()
    }

    pub fn is_empty(&self) -> bool {
        self.positions.is_empty()
    }

    /// Joins the positions to the columns Polars produced, after checking that Polars
    /// and the validation pass agree. The result has the columns `text`,
    /// `first_position`, `occurrences`, `group`, `seen_good` and `seen_bad`, one row per
    /// accepted record.
    pub(crate) fn rows(
        self,
        text: Column,
        label: Column,
        group: Column,
    ) -> Result<DataFrame, L2dError> {
        let disagree = |what: String| L2dError::Runtime {
            detail: format!("Polars and the validation pass disagree: {what}"),
        };
        let accepted = self.positions.len();
        for (name, column) in [("text", &text), ("label", &label), ("group", &group)] {
            if column.len() != accepted {
                return Err(disagree(format!(
                    "Polars produced {} {name} rows, the validation pass accepted {accepted} \
                     records",
                    column.len()
                )));
            }
        }
        let column_error = |error: PolarsError| disagree(error.to_string());
        let texts = text.str().map_err(column_error)?;
        let labels = label.str().map_err(column_error)?;
        let groups = group.str().map_err(column_error)?;
        let parsed = texts.iter().zip(labels.iter()).zip(groups.iter());
        for (((text, label), group), (position, digest)) in
            parsed.zip(self.positions.iter().zip(&self.digests))
        {
            let same = match (text, label.and_then(Label::from_name)) {
                (Some(text), Some(label)) if !text.is_empty() => {
                    row_digest(text, label, group) == *digest
                }
                _ => false,
            };
            if !same {
                return Err(disagree(format!(
                    "the record at position {position} reads differently after parsing \
                     (text of {} bytes, label {label:?}, group {group:?})",
                    text.map_or(0, str::len)
                )));
            }
        }

        DataFrame::new(vec![
            text.with_name(LogsFrame::TEXT.into()),
            label.with_name(LogsFrame::LABEL.into()),
            group.with_name(LogsFrame::GROUP.into()),
            Column::new(LogsFrame::FIRST_POSITION.into(), self.positions),
        ])
        .and_then(|frame| {
            frame
                .lazy()
                .select([
                    col(LogsFrame::TEXT),
                    col(LogsFrame::FIRST_POSITION),
                    lit(1u32).alias(LogsFrame::OCCURRENCES),
                    col(LogsFrame::GROUP),
                    col(LogsFrame::LABEL)
                        .eq(lit(Label::Good.as_str()))
                        .alias(SEEN_GOOD),
                    col(LogsFrame::LABEL)
                        .eq(lit(Label::Bad.as_str()))
                        .alias(SEEN_BAD),
                ])
                .collect()
        })
        .map_err(|error| frame_error("joining positions to the parsed rows", &error))
    }
}

// --- Parsing with Polars -----------------------------------------------------------------

/// The name [`parse_csv_records`] gives the field at `index` (0-based).
pub fn csv_field_name(index: usize) -> String {
    format!("f{index}")
}

/// Parses CSV records without a header row into string columns with Polars.
///
/// Every record must hold `fields` fields. Only the fields listed in `used` are
/// materialized; their columns are named by [`csv_field_name`]. An empty field is a
/// null. Polars infers nothing: no header, no types, no dates.
///
/// Polars drops one U+FEFF at the start of `raw` as a byte-order mark. A caller whose
/// first record starts with one as text puts a second one in front;
/// [`Accepted::push_raw`] does.
pub fn parse_csv_records(
    raw: &[u8],
    fields: usize,
    used: &[usize],
    separator: u8,
    quote: Option<u8>,
) -> Result<DataFrame, L2dError> {
    let schema = Schema::from_iter(
        (0..fields).map(|index| Field::new(csv_field_name(index).into(), DataType::String)),
    );
    let mut projection = used.to_vec();
    projection.sort_unstable();
    projection.dedup();
    // Polars splits its input among its threads and gives every part buffers of a fixed
    // size, megabytes for a batch of a few kilobytes. A small batch is parsed on one
    // thread, where the memory follows the size of the batch.
    let threads = (raw.len() < PARALLEL_PARSE_BYTES).then_some(1);
    CsvReadOptions::default()
        .with_n_threads(threads)
        .with_has_header(false)
        .with_schema(Some(Arc::new(schema)))
        .with_projection(Some(Arc::new(projection)))
        .with_infer_schema_length(Some(0))
        .with_ignore_errors(false)
        .with_raise_if_empty(false)
        .with_rechunk(true)
        .map_parse_options(|options| {
            options
                .with_separator(separator)
                .with_quote_char(quote)
                .with_eol_char(b'\n')
                // Only fields the validation pass found to be valid UTF-8 are used;
                // other fields may hold any bytes and must not fail the read.
                .with_encoding(CsvEncoding::LossyUtf8)
                .with_null_values(None)
                .with_missing_is_null(true)
                .with_truncate_ragged_lines(false)
                .with_try_parse_dates(false)
        })
        .into_reader_with_file_handle(Cursor::new(raw))
        .finish()
        .map_err(|error| frame_error("parsing the accepted CSV records", &error))
}

/// Parses JSON lines into string columns with Polars, one column per key in `keys`.
///
/// Other keys are ignored; an absent key or a JSON `null` is a null.
pub fn parse_json_lines(raw: &[u8], keys: &[&str]) -> Result<DataFrame, L2dError> {
    let mut unique: Vec<&str> = Vec::new();
    for key in keys {
        if !unique.contains(key) {
            unique.push(key);
        }
    }
    let schema = Schema::from_iter(
        unique
            .into_iter()
            .map(|key| Field::new(key.into(), DataType::String)),
    );
    JsonLineReader::new(Cursor::new(raw))
        .with_schema(Arc::new(schema))
        .with_ignore_errors(false)
        .with_rechunk(true)
        .finish()
        .map_err(|error| frame_error("parsing the accepted JSON lines", &error))
}

/// The string column `name` of a frame Polars parsed.
pub fn string_column<'a>(
    frame: &'a DataFrame,
    name: &str,
) -> Result<&'a polars::prelude::StringChunked, L2dError> {
    frame
        .column(name)
        .and_then(Column::str)
        .map_err(|error| frame_error("reading a parsed column", &error))
}

pub(crate) fn frame_error(doing: &str, error: &PolarsError) -> L2dError {
    L2dError::Runtime {
        detail: format!("{doing} failed: {error}"),
    }
}
