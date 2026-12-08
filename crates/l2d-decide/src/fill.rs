//! Encoding logs into a store (task 2.7; requirements 4.1, 5.1, 5.6 and 12): the one
//! place where the logs frame of `l2d-core`, the encoder session of `l2d-encoder` and the
//! store of `l2d-store` meet. It lives here because this is the first crate that may
//! import both of the latter.
//!
//! [`encode_into_store`] takes the distinct texts of a logs frame, has the encoder turn
//! them into vectors batch by batch, and adds each batch to the store under the encoder's
//! identity and the release of the AMD runtime the vectors were made under
//! ([`VectorOrigin`]). The store keeps one vector per log.
//!
//! # NPU only
//!
//! The tool's one encoder is [`EncoderSession`], which opens on the NPU or not at all;
//! there is no other provider and no fallback. A caller opens the session first: when the
//! NPU cannot be used, `EncoderSession::open` says why and there is no encoder to call
//! this with, so nothing is stored. [`LogEncoder`] is the seam that lets everything
//! around the device (the batches, the rows, the refusals, the memory) be tested on a
//! host without it; the tests put the encoder crate's `ImageEncoder` around a formula
//! behind it.
//!
//! # Nothing here knows an encoder
//!
//! The dimension, the name, the revision and the release are what the encoder says they
//! are; the input mode and the input length are the encoder's own business and are seen
//! here only as the flags it reports per text. A store made by one encoder, or under one
//! release, refuses the vectors of another before a text is encoded.
//!
//! # What is stored of the flags
//!
//! The store keeps three flags per log ([`LogFlags`]), and each is what the encoder
//! reports for the text ([`TextInput`]): `truncated` (the part of the text the encoder
//! reads was cut), `text_longer_than_input` (the whole text is longer than the encoder's
//! input: the second flag of requirement 1.5) and `empty` (no byte other than padding
//! reached the model). They are also counted in the [`FillReport`].
//!
//! # A fill is all or nothing
//!
//! All batches of one call go into one transaction of the store ([`Fill`]): the vectors
//! are encoded and added batch by batch, and nothing of them is kept here after its
//! batch is added, but they become stored together, when the last batch is in. A failure
//! anywhere (the encoder, the memory budget, the store) rolls the whole fill back: the
//! store, its text index included, is as it was before, and encoding the same logs into
//! it again is safe. [`FillError`] says so.
//!
//! A text the store cannot hold (it has a NUL character, or more than
//! [`MAX_TEXT_BYTES`] bytes) is taken out before anything is encoded and reported by its
//! position in the source, as the input adapters report records they skip. It does not
//! end a batch: a batch is the next usable texts.
//!
//! # Memory (requirement 12)
//!
//! The logs frame is the caller's and is counted by the caller in the budget it passes.
//! On top of that, for as long as it runs, the fill counts:
//!
//! - what the open store keeps ([`Store::retained_bytes`]);
//! - the store's own share of an add ([`Store::add_share_bytes`]: the database, and the
//!   text index for the longest text). It is worked out from the longest text of the
//!   whole frame, checked before the first text is encoded, and held for the whole fill,
//!   between the adds too, because the store keeps that memory while its transaction is
//!   open;
//! - per batch, the bytes of its own rows in the logs frame (not the frame's average
//!   row) and, per row, [`fill_row_bytes`] without the frame's row: the vectors as the
//!   encoder returns them, the rows frame of the batch, and what the store asks per row
//!   while it writes.
//!
//! The number of rows of a batch comes from [`MemoryBudget::plan`] and
//! [`MemoryBudget::next_batch_rows`] (the free memory is read again before each one),
//! which reckon with the frame's average row. A batch whose own rows need more than is
//! left of the memory limit is halved until it fits, down to one row
//! ([`FillReport::batches_cut`]). Whether every row fits a batch of its own is known
//! from the frame and the limit alone, so it is checked before the first text is
//! encoded, and logs that fail it are refused there, naming the row. The smallest and
//! the largest batch in the plan of the report are those that were encoded and added.
//!
//! Whatever the outcome, the budget holds afterwards what it held before.

mod encode;
mod report;

use l2d_core::polars::prelude::{DataFrame, PolarsError};
use l2d_core::{EncoderIdentity, LogsFrame, SkippedRecord};
use l2d_encoder::{EncoderError, EncoderSession, TextInput};
use l2d_store::{ADD_ROW_BYTES, MAX_TEXT_BYTES, StoreError};

pub use encode::encode_into_store;
pub use report::{FillCause, FillError, FillReport};

// Named by intra-doc links only.
#[cfg(doc)]
use l2d_core::{MemoryBudget, RunRecord};
#[cfg(doc)]
use l2d_store::{Fill, LogFlags, Store, VectorOrigin};

/// The key of what was stored in [`RunRecord::settings`] ([`FillReport::record`]).
pub const STORE_KEY: &str = "store";

/// Bytes per row of a batch beside the vectors, the source and the logs frame's own row:
/// the encoder's flags of a text (32), the reference to the text (16), the three flags
/// as the store takes them (3), the row's place in the columns the rows frame adds
/// (offsets, the flags), the batch's own copy of the row's fixed-width values and string
/// views when texts were left out of it (64), the same again in what the store asks for,
/// and [`ADD_ROW_BYTES`].
pub const FILL_ROW_BYTES: u64 = 192 + ADD_ROW_BYTES;

/// What one row of a batch takes while it is encoded and added, for vectors of
/// `dimension` values, a source name of `source_bytes` bytes and logs whose frame takes
/// `logs_row_bytes` per row.
///
/// Three copies of the vector (the encoder's output, the column of the rows frame, and
/// the further copy of its rows the store asks the budget for), the source twice, the
/// frame's row once (the store's further copy; the frame itself is the caller's), and
/// [`FILL_ROW_BYTES`].
///
/// The plan of a fill is made with the average row of the frame for `logs_row_bytes`. A
/// batch is then held to the bytes of its own rows: the bytes its part of the frame has,
/// and this figure with 0 for `logs_row_bytes` for each of its rows.
pub fn fill_row_bytes(dimension: u16, source_bytes: u64, logs_row_bytes: u64) -> u64 {
    12 * u64::from(dimension) + 2 * source_bytes + logs_row_bytes + FILL_ROW_BYTES
}

/// The part of [`fill_row_bytes`] the fill itself holds while the store adds a batch:
/// two copies of the vector, the source once and 160 of the [`FILL_ROW_BYTES`]. The rest
/// is what the store asks the budget for per row.
fn own_row_bytes(dimension: u16, source_bytes: u64) -> u64 {
    8 * u64::from(dimension) + source_bytes + 160
}

/// Whatever turns texts into vectors for a store. The tool has one implementation,
/// [`EncoderSession`] on the NPU; the trait is the seam for tests without the device.
pub trait LogEncoder {
    /// Name, revision and dimension of the encoder: what the store is held to.
    fn identity(&self) -> &EncoderIdentity;

    /// The release of the AMD runtime the vectors are made under.
    fn runtime_release(&self) -> &str;

    /// Appends the vectors of the distinct `texts` to `vectors` (the identity's dimension
    /// values per text, in the order of the texts) and one [`TextInput`] per text to
    /// `flags`. On an error both are left as long as they were.
    fn encode_into(
        &mut self,
        texts: &[&str],
        vectors: &mut Vec<f32>,
        flags: &mut Vec<TextInput>,
    ) -> Result<(), EncoderError>;
}

impl LogEncoder for EncoderSession {
    fn identity(&self) -> &EncoderIdentity {
        &self.info().identity
    }

    fn runtime_release(&self) -> &str {
        &self.info().runtime_release
    }

    fn encode_into(
        &mut self,
        texts: &[&str],
        vectors: &mut Vec<f32>,
        flags: &mut Vec<TextInput>,
    ) -> Result<(), EncoderError> {
        EncoderSession::encode_into(self, texts, vectors, flags)
    }
}

fn not_logs(error: PolarsError) -> StoreError {
    StoreError::InvalidRows {
        detail: error.to_string(),
    }
}

/// The rows of a logs frame the store can hold, and the others.
struct Usable {
    /// The rows (from 0) of the texts the store cannot hold, ascending.
    unusable: Vec<usize>,
    skipped: Vec<SkippedRecord>,
    /// The bytes of the longest text among the others, and its row (from 1).
    longest_bytes: u64,
    longest_row: usize,
}

fn usable_rows(logs: &LogsFrame) -> Result<Usable, StoreError> {
    let frame = logs.frame();
    let texts = frame
        .column(LogsFrame::TEXT)
        .and_then(|column| column.str())
        .map_err(not_logs)?;
    let positions = frame
        .column(LogsFrame::FIRST_POSITION)
        .and_then(|column| column.u64())
        .map_err(not_logs)?;
    let mut usable = Usable {
        unusable: Vec::new(),
        skipped: Vec::new(),
        longest_bytes: 0,
        longest_row: 0,
    };
    for (row, (text, position)) in texts.iter().zip(positions.iter()).enumerate() {
        let text = text.unwrap_or_default();
        let bytes = text.len() as u64;
        let reason = if bytes > MAX_TEXT_BYTES {
            Some(format!(
                "the text has {bytes} bytes; a stored text has at most {MAX_TEXT_BYTES} bytes"
            ))
        } else {
            text.bytes().position(|byte| byte == 0).map(|at| {
                format!(
                    "the text holds a NUL character (at byte {at}); the text index of a store \
                     reads a text only up to it"
                )
            })
        };
        match reason {
            Some(reason) => {
                usable.unusable.push(row);
                usable.skipped.push(SkippedRecord {
                    position: position.unwrap_or_default(),
                    reason,
                });
            }
            None if bytes > usable.longest_bytes || usable.longest_row == 0 => {
                usable.longest_bytes = bytes;
                usable.longest_row = row + 1;
            }
            None => {}
        }
    }
    Ok(usable)
}

/// The usable rows of a logs frame, cut into batches by what their own bytes need.
struct Batches<'a> {
    frame: &'a DataFrame,
    /// The rows (from 0) that are left out, ascending.
    unusable: &'a [usize],
    /// What a row of a batch needs beside its bytes in the frame ([`fill_row_bytes`]
    /// without the frame's row).
    row_bytes: u64,
    /// What is left of the memory limit for the rows of a batch, beside everything the
    /// fill holds between batches. It is the same for every batch of a fill.
    left: u64,
}

/// One batch: the next usable rows from a row of the frame on.
struct Batch {
    /// Those rows of the logs frame, in order. Its columns share the frame's buffers.
    frame: DataFrame,
    rows: usize,
    /// The first row of the batch (from 0).
    first: usize,
    /// The row of the frame after the last row of the batch.
    next: usize,
}

/// The outcome of sizing a batch.
enum Fit {
    Fits(Batch),
    /// Even the first row alone needs more than is left: the row (from 0) and what it
    /// needs as a batch of its own.
    TooLarge {
        row: usize,
        need: u64,
    },
}

impl Batches<'_> {
    /// Whether `row` is left out.
    fn is_unusable(&self, row: usize) -> bool {
        self.unusable.binary_search(&row).is_ok()
    }

    /// The next `rows` usable rows from row `at` on, as one frame. The caller knows
    /// that so many are left.
    fn take(&self, at: usize, rows: usize) -> Result<Batch, StoreError> {
        let total = self.frame.height();
        let mut frame: Option<DataFrame> = None;
        let mut first = None;
        let mut row = at;
        let mut wanted = rows;
        while wanted > 0 && row < total {
            // The next row that is left out, at or after `row`.
            let skip = self.unusable.partition_point(|&unusable| unusable < row);
            let stop = self.unusable.get(skip).copied().unwrap_or(total);
            if stop == row {
                row += 1;
                continue;
            }
            let end = stop.min(row + wanted);
            let run = self.frame.slice(row as i64, end - row);
            first.get_or_insert(row);
            match &mut frame {
                None => frame = Some(run),
                Some(frame) => {
                    frame.vstack_mut(&run).map_err(not_logs)?;
                }
            }
            wanted -= end - row;
            row = end;
        }
        Ok(Batch {
            frame: frame.unwrap_or_else(|| self.frame.slice(at as i64, 0)),
            rows: rows - wanted,
            first: first.unwrap_or(at),
            next: row,
        })
    }

    /// What a batch needs of the budget while it is encoded and added: the bytes of its
    /// rows in the frame, and the fixed figure per row.
    fn need(&self, batch: &Batch) -> u64 {
        batch.frame.estimated_size() as u64 + batch.rows as u64 * self.row_bytes
    }

    /// The largest batch of at most `rows` usable rows from row `at` on that fits what
    /// is left: `rows`, halved until it fits, down to one row.
    fn fitting(&self, at: usize, rows: usize) -> Result<Fit, StoreError> {
        let mut rows = rows.max(1);
        loop {
            let batch = self.take(at, rows)?;
            let need = self.need(&batch);
            if need <= self.left {
                return Ok(Fit::Fits(batch));
            }
            if batch.rows <= 1 {
                return Ok(Fit::TooLarge {
                    row: batch.first,
                    need,
                });
            }
            rows = batch.rows / 2;
        }
    }

    /// The first row that does not fit a batch of its own, if there is one: found by
    /// cutting the `usable` rows into batches of at most `batch_rows` as a fill does.
    /// When every row is in a batch that fits, every row fits a batch of its own, since
    /// a batch needs no less than any part of it; so a fill that divides the rows
    /// otherwise (the free memory changed) is not refused by the limit either.
    fn first_too_large(
        &self,
        usable: u64,
        batch_rows: u64,
    ) -> Result<Option<(usize, u64)>, StoreError> {
        let mut at = 0usize;
        let mut done = 0u64;
        while done < usable {
            let rows = batch_rows.min(usable - done) as usize;
            match self.fitting(at, rows)? {
                Fit::Fits(batch) => {
                    at = batch.next;
                    done += batch.rows as u64;
                }
                Fit::TooLarge { row, need } => return Ok(Some((row, need))),
            }
        }
        Ok(None)
    }
}
