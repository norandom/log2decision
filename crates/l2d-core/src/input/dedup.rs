//! Deduplication: the stable group-by on the text, which keeps its state as a frame
//! across batches, checks what Polars parsed against the validation pass, and makes the
//! logs frame and the input summary.

use std::path::Path;

use polars::prelude::{
    Column, DataFrame, DataType, IntoColumn, IntoLazy, PolarsError, StringChunkedBuilder, col, lit,
    when,
};

use crate::error::L2dError;
use crate::types::{InputSummary, Label, LogsFrame, SkippedRecord};

use super::parse::{Accepted, frame_error};
use super::{HELD_FACTOR, HELD_ROW_BYTES, SKIPPED_RECORD_BYTES, content_sha256};

// Named by intra-doc links only.
#[cfg(doc)]
use super::source::Source;
#[cfg(doc)]
use crate::memory::MemoryBudget;

// --- Deduplication -----------------------------------------------------------------------

pub(super) const SEEN_GOOD: &str = "seen_good";
pub(super) const SEEN_BAD: &str = "seen_bad";

/// Collects the records of one source, deduplicated by exact text, as frame operations.
///
/// For a repeated text the first position and the first group key are kept and the
/// occurrence count grows. A text seen with both a good and a bad label becomes
/// `unknown` and is counted once in `InputSummary::label_conflicts`; an unlabelled
/// occurrence never conflicts with a labelled one.
///
/// The state between pushes is kept as frames with one row per distinct text in order of
/// first occurrence, so batches pushed in source order give the same result as one
/// batch. Every batch is deduplicated in itself when it is pushed. It is merged with the
/// earlier rows only when the rows waiting for a merge are as many as the rows already
/// merged, and at the end; so the work of all merges together grows with the number of
/// rows, not with the number of batches times the number of rows.
#[derive(Default)]
pub struct Dedup {
    /// The merged rows: one row per distinct text of the batches merged so far.
    state: Option<DataFrame>,
    /// The batches pushed since the last merge, each deduplicated in itself, in source
    /// order.
    waiting: Option<DataFrame>,
    skipped: Vec<SkippedRecord>,
    /// What the skipped records are counted as in [`Dedup::held_bytes`].
    skipped_bytes: u64,
    /// What the merged rows and the waiting rows are counted as in
    /// [`Dedup::held_bytes`]; kept up to date by `push`, so that asking is cheap.
    state_held: u64,
    waiting_held: u64,
    records: u64,
    good: u64,
    bad: u64,
}

impl Dedup {
    pub fn new() -> Self {
        Self::default()
    }

    /// Records that the record at `position` could not be read, and why.
    pub fn skip(&mut self, position: u64, reason: impl Into<String>) {
        let mut reason: String = reason.into();
        reason.shrink_to_fit();
        self.records += 1;
        self.skipped_bytes += SKIPPED_RECORD_BYTES + reason.capacity() as u64;
        self.skipped.push(SkippedRecord { position, reason });
    }

    /// Adds the accepted records of one batch.
    ///
    /// `text`, `label` (`good`, `bad` or `unknown`) and `group` (nullable) are the
    /// string columns taken from what Polars parsed out of [`Accepted::raw`], one row
    /// per accepted record in the same order. The push fails with
    /// [`L2dError::Runtime`] when they disagree with what the validation pass
    /// accepted: another number of rows, or a row whose text, label or group key is
    /// not what the validation pass read at that position.
    pub fn push(
        &mut self,
        accepted: Accepted,
        text: Column,
        label: Column,
        group: Column,
    ) -> Result<(), L2dError> {
        let (records, good, bad) = (accepted.len() as u64, accepted.good, accepted.bad);
        let batch = own_strings(combine(accepted.rows(text, label, group)?)?)?;
        let batch_held = held_for(&batch);
        let waiting = append(self.waiting.take(), batch)?;
        match self.state.take() {
            // The first batch; rows wait only behind merged rows.
            None => {
                self.state = Some(waiting);
                self.state_held = batch_held;
            }
            Some(state) if waiting.height() >= state.height() => {
                let merged = combine(append(Some(state), waiting)?)?;
                self.state_held = held_for(&merged);
                self.waiting_held = 0;
                self.state = Some(merged);
            }
            Some(state) => {
                self.state = Some(state);
                self.waiting = Some(waiting);
                self.waiting_held += batch_held;
            }
        }
        self.records += records;
        self.good += good;
        self.bad += bad;
        Ok(())
    }

    /// How many accepted records carried the good and the bad label, before
    /// deduplication.
    pub fn label_counts(&self) -> (u64, u64) {
        (self.good, self.bad)
    }

    /// An estimate of the memory a read needs between batches for what it has collected
    /// so far, in bytes ([`MemoryBudget::hold`]).
    ///
    /// For the rows it is the peak of merging all of them, which happens at the latest
    /// when the read ends: the rows before the merge, the grouping, and the merged rows
    /// (`HELD_ROW_BYTES` per row and `HELD_FACTOR` times the size Polars estimates for
    /// the frames). The skipped records are counted with their reasons and the room
    /// their list takes while it grows.
    pub fn held_bytes(&self) -> u64 {
        self.state_held + self.waiting_held + self.skipped_bytes
    }

    /// The logs frame in order of first occurrence, and the summary of the source at
    /// `source_path` whose raw content is `source_bytes`.
    pub fn finish(
        self,
        source_path: &Path,
        source_bytes: &[u8],
    ) -> Result<(LogsFrame, InputSummary), L2dError> {
        self.finish_hashed(source_path, content_sha256(source_bytes))
    }

    /// Like [`Dedup::finish`] for a source that was not kept in memory:
    /// `content_sha256` is the hash of its raw content ([`Source::finish`]).
    pub fn finish_hashed(
        self,
        source_path: &Path,
        content_sha256: String,
    ) -> Result<(LogsFrame, InputSummary), L2dError> {
        let failed = |error: PolarsError| frame_error("building the logs frame", &error);
        let state = match (self.state, self.waiting) {
            (state, Some(waiting)) => Some(combine(append(state, waiting)?)?),
            (state, None) => state,
        };
        let (logs, label_conflicts) = match state {
            None => (LogsFrame::empty(), 0),
            Some(state) => {
                let conflicts = col(SEEN_GOOD).and(col(SEEN_BAD));
                let label = when(conflicts.clone())
                    .then(lit(Label::Unknown.as_str()))
                    .when(col(SEEN_GOOD))
                    .then(lit(Label::Good.as_str()))
                    .when(col(SEEN_BAD))
                    .then(lit(Label::Bad.as_str()))
                    .otherwise(lit(Label::Unknown.as_str()));
                let label_conflicts = state
                    .clone()
                    .lazy()
                    .select([conflicts.cast(DataType::UInt64).sum().alias("conflicts")])
                    .collect()
                    .and_then(|frame| Ok(frame.column("conflicts")?.u64()?.get(0)))
                    .map_err(failed)?
                    .unwrap_or(0);
                let frame = state
                    .lazy()
                    .select([
                        col(LogsFrame::TEXT),
                        label.alias(LogsFrame::LABEL),
                        col(LogsFrame::GROUP),
                        col(LogsFrame::FIRST_POSITION),
                        col(LogsFrame::OCCURRENCES),
                    ])
                    .collect()
                    .map_err(failed)?;
                (LogsFrame::new(frame)?, label_conflicts)
            }
        };
        // An adapter may report a skipped record after later ones; the report is in
        // source order.
        let mut skipped = self.skipped;
        if !skipped.is_sorted_by_key(|record| record.position) {
            skipped.sort_by_key(|record| record.position);
        }
        let summary = InputSummary {
            source_path: source_path.to_path_buf(),
            records: self.records,
            distinct_texts: logs.len() as u64,
            content_sha256,
            skipped,
            label_conflicts,
        };
        Ok((logs, summary))
    }
}

/// What keeping and merging the rows of `frame` is counted as: see
/// [`Dedup::held_bytes`].
fn held_for(frame: &DataFrame) -> u64 {
    frame.height() as u64 * HELD_ROW_BYTES + (frame.estimated_size() as f64 * HELD_FACTOR) as u64
}

/// `frame` with text and group columns that own their bytes.
///
/// The columns of a parsed batch point into the buffers of the parse, which are larger
/// than the strings they hold and stay allocated as long as one string is in use.
/// Copying the strings of the deduplicated batch lets go of those buffers.
pub(crate) fn own_strings(mut frame: DataFrame) -> Result<DataFrame, L2dError> {
    let failed = |error: PolarsError| frame_error("copying the strings of a batch", &error);
    for name in [LogsFrame::TEXT, LogsFrame::GROUP] {
        let strings = frame.column(name).and_then(Column::str).map_err(failed)?;
        let mut owned = StringChunkedBuilder::new(name.into(), strings.len());
        for value in strings.iter() {
            owned.append_option(value);
        }
        let owned = owned.finish().into_column();
        frame.with_column(owned).map_err(failed)?;
    }
    Ok(frame)
}

/// `batch` appended to `rows`, without copying either.
fn append(rows: Option<DataFrame>, batch: DataFrame) -> Result<DataFrame, L2dError> {
    match rows {
        None => Ok(batch),
        Some(rows) => rows
            .vstack(&batch)
            .map_err(|error| frame_error("appending a batch", &error)),
    }
}

/// One row per distinct text in order of first occurrence: the smallest position, the
/// sum of the occurrences, the first group key, and whether any row was good or bad.
pub(crate) fn combine(rows: DataFrame) -> Result<DataFrame, L2dError> {
    rows.lazy()
        .group_by_stable([col(LogsFrame::TEXT)])
        .agg([
            col(LogsFrame::FIRST_POSITION).min(),
            col(LogsFrame::OCCURRENCES).sum().cast(DataType::UInt32),
            col(LogsFrame::GROUP).first(),
            col(SEEN_GOOD).any(true),
            col(SEEN_BAD).any(true),
        ])
        .collect()
        .map_err(|error| frame_error("deduplicating", &error))
}
