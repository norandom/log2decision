//! The input contract shared by all adapters: reading a source in batches, the
//! validation pass, parsing with Polars, exact-text deduplication as frame operations,
//! and the input summary with its content hash.
//!
//! # How a source becomes a logs frame
//!
//! The source is read front to back in small pieces ([`Source`]) and processed in
//! batches of records. A [`Batcher`] sizes the batches to the free memory
//! (requirement 12): it samples the first records for the bytes per row, plans the
//! batch size within the [`MemoryBudget`], and has the free memory read again before
//! every batch. Steps 1 to 3 below happen once per batch, in source order; the
//! deduplication of step 4 keeps its state across batches. Record boundaries never
//! depend on where a read or a batch ends, so frame and summary are the same for any
//! batch size.
//!
//! 1. **Validation pass.** The adapter walks the raw records in source order. A record
//!    that cannot be read is reported to [`Dedup::skip`] with its position and the
//!    reason. A readable record is copied into an [`Accepted`] batch together with its
//!    position and a digest of the text, label and group key the adapter read in it.
//! 2. **Polars parses the accepted records** ([`parse_csv_records`],
//!    [`parse_json_lines`]) into string columns, from which the adapter takes the
//!    `text`, `label` and `group` columns.
//! 3. **Agreement check.** [`Dedup::push`] compares what Polars produced with what the
//!    validation pass accepted: the number of rows, and row by row the digest of text,
//!    label and group key. Any difference fails the read with [`L2dError::Runtime`]
//!    naming the first differing position; a frame that disagrees with the validation
//!    pass is never returned, and no row is dropped silently.
//! 4. **Deduplication** is a stable group-by on the text. [`Dedup`] keeps its state as a
//!    frame between pushes, so a source may be pushed in several batches; the result is
//!    the same for any batch size as long as the batches arrive in source order.
//!
//! Both Polars readers and the group-by may use Polars' thread pool. The result does not
//! depend on scheduling: the readers return rows in input order, the group-by keeps
//! groups in order of first occurrence, and the first position is a minimum.
//!
//! # Positions
//!
//! A *position* is the 1-based index of a record in its source, counted over every
//! record the adapter saw, readable or not:
//!
//! - line-based and JSONL input: the line number in the file;
//! - CSV input: the data-row index, the header row not counted (data row 121 is file
//!   line 122 when no earlier field spans several lines). Blank lines between CSV rows
//!   are not rows and take no position.
//!
//! The `first_position` column and `SkippedRecord::position` both use this definition.
//!
//! # Untrusted data
//!
//! Log text, labels and group keys are data only. Nothing here executes them or uses
//! them to build paths or commands; the only path touched is the one the caller passed.

mod csv_source;
mod dedup;
mod parse;
mod source;

use std::path::Path;

use sha2::{Digest, Sha256};

use crate::error::L2dError;
use crate::memory::{BatchCost, BatchPlan, Batcher, MemoryBudget, MemorySettings};
use crate::types::{InputSummary, LogsFrame, SkippedRecord};

pub use csv_source::{CsvSource, standard_record_end};
pub use dedup::Dedup;
pub use parse::{
    Accepted, csv_field_name, parse_csv_records, parse_json_lines, row_digest, string_column,
};
pub use source::{Lines, Source};

pub(crate) use dedup::{combine, own_strings};
pub(crate) use parse::frame_error;

/// How many bytes of memory reading needs per byte of source while it processes one
/// batch: the expansion factor the adapters declare for
/// [`estimate_rows`](crate::memory::estimate_rows).
///
/// A batch is in memory several times before it is merged into the deduplicated rows:
/// the accepted records copied for Polars (in a buffer that doubles as it grows), the
/// columns Polars parsed, the text, label and group columns derived from them, the
/// rows grouped by text, and the copy that lets go of the parse buffers.
///
/// The three figures of [`PARSE_COST`] were set together from the heap a batch really
/// takes (counting allocator, lines of 1 to 5,000 bytes, all distinct, in batches of
/// 1,024 to 65,536 rows): with them the peak of every batch stayed below what was
/// held before it plus `rows * (PARSE_ROW_BYTES + PARSE_EXPANSION * source bytes per
/// row)` by more than the batch needed in all shapes but the smallest batches, which
/// exceeded it by at most 1.9 MB; [`PARSE_BATCH_BYTES`] covers that. The test
/// `tests/memory_limit.rs` holds the result to the limit.
pub const PARSE_EXPANSION: f64 = 6.0;

/// The fixed cost of a row while its batch is parsed and deduplicated, in bytes:
/// string views of text, label and group, position, digest, occurrences, the grouping,
/// and, for a row that cannot be read, its record in the list of skipped records with
/// a reason of up to about 350 bytes.
pub const PARSE_ROW_BYTES: u64 = 500;

/// The fixed cost of a batch while it is parsed and grouped, in bytes: buffers of the
/// data layer that do not follow the size of the batch.
pub const PARSE_BATCH_BYTES: u64 = 4 * 1024 * 1024;

/// What the adapters declare to the [`Batcher`] for reading.
pub const PARSE_COST: BatchCost = BatchCost {
    expansion: PARSE_EXPANSION,
    row_bytes: PARSE_ROW_BYTES,
    batch_bytes: PARSE_BATCH_BYTES,
};

/// From this many bytes on, a batch is parsed on all threads of the data layer.
const PARALLEL_PARSE_BYTES: usize = 4 * 1024 * 1024;

/// What a skipped record is counted as besides its reason, in bytes: the record three
/// times over, because its list doubles when it is full and holds the old and the new
/// room for a moment, and the bookkeeping of the allocation of its reason.
pub(crate) const SKIPPED_RECORD_BYTES: u64 = 3 * size_of::<SkippedRecord>() as u64 + 16;

/// What merging costs per row besides the frames, in bytes: see [`Dedup::held_bytes`].
///
/// Measured (counting allocator): the peak of a merge of all rows is 239 bytes per row
/// for texts of 7 bytes (26 bytes per row estimated by Polars), 278 for 30 bytes (49
/// estimated) and 516 for 120 bytes (139 estimated). `200 + 2.6 * estimated` is above
/// all three by 8 to 12 percent.
const HELD_ROW_BYTES: u64 = 200;

/// How many times the estimated size of the frames a merge takes: the rows before the
/// merge, the merged rows, and room the string buffers have beyond their content.
const HELD_FACTOR: f64 = 2.6;

/// How many bytes are asked of the file in one read.
pub const READ_BYTES: usize = 64 * 1024;

/// Turns one local file into the logs frame and a summary of what was read.
///
/// The source is read in batches sized by a [`MemoryBudget`]; it is never in memory as
/// a whole. An adapter implements [`InputAdapter::read_from`]; the other two methods
/// open the source and observe the memory of the host.
///
/// - Precondition: the path exists and is readable; otherwise [`L2dError::Missing`].
/// - Postconditions: every text in the frame is unique; rows are in order of first
///   occurrence; `InputSummary::records` equals the sum of occurrences plus the number
///   of skipped records. Frame and summary are the same for any batch size and any
///   read size. The source is never modified.
/// - [`L2dError::Refused`] when the smallest batch, or a single record, does not fit the
///   memory limit; nothing is returned then.
pub trait InputAdapter {
    /// Reads an opened source in batches within `budget` and also returns the batch
    /// plan: what was observed and chosen, and how the batch size moved.
    fn read_from(
        &self,
        source: Source,
        budget: &mut MemoryBudget,
    ) -> Result<(LogsFrame, InputSummary, BatchPlan), L2dError>;

    /// Reads the file at `path` in batches within `budget`.
    fn read_with(
        &self,
        path: &Path,
        budget: &mut MemoryBudget,
    ) -> Result<(LogsFrame, InputSummary, BatchPlan), L2dError> {
        self.read_from(Source::open(path)?, budget)
    }

    /// Reads the file at `path` with the default budget: the free memory of the host
    /// is read now, and the batch plan is not returned.
    fn read(&self, path: &Path) -> Result<(LogsFrame, InputSummary), L2dError> {
        let mut budget = MemoryBudget::observe(&MemorySettings::default())?;
        self.read_with(path, &mut budget)
            .map(|(logs, summary, _)| (logs, summary))
    }
}

/// The lower-case hexadecimal SHA-256 of `bytes`.
pub fn content_sha256(bytes: &[u8]) -> String {
    hex(&Sha256::digest(bytes))
}

pub(crate) fn hex(digest: &[u8]) -> String {
    digest.iter().map(|byte| format!("{byte:02x}")).collect()
}

// --- Batches -----------------------------------------------------------------------------

/// Notes one source record of `source_bytes` bytes, read or skipped, and processes the
/// batch with `process` when the record completes it.
///
/// `batch` is whatever the adapter collects for one batch; it is taken and left empty.
/// `process` must accept a batch without accepted records.
pub fn batch_step<B: Default>(
    batcher: &mut Batcher<'_>,
    source_bytes: u64,
    dedup: &mut Dedup,
    batch: &mut B,
    process: &mut impl FnMut(&mut Dedup, B) -> Result<(), L2dError>,
) -> Result<(), L2dError> {
    if batcher.record(source_bytes)? {
        process(dedup, std::mem::take(batch))?;
        batcher.processed(dedup.held_bytes())?;
    }
    Ok(())
}

/// Processes the last, partial batch at the end of the source.
pub fn batch_end<B>(
    batcher: &mut Batcher<'_>,
    dedup: &mut Dedup,
    batch: B,
    process: &mut impl FnMut(&mut Dedup, B) -> Result<(), L2dError>,
) -> Result<(), L2dError> {
    if batcher.end()? {
        process(dedup, batch)?;
        batcher.processed(dedup.held_bytes())?;
    }
    Ok(())
}
