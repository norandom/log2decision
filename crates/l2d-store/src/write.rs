//! One add inside the transaction of a fill: the rows checked, the add's own share held
//! of the budget while the rows are written batch by batch, and each row written
//! through the insert and repeat statements; with the longest text of a frame and the
//! refusal of the budget between batches.

use std::path::Path;

use l2d_core::polars::prelude::DataFrame;
use l2d_core::{L2dError, Label, MemoryBudget};
use rusqlite::Statement;

use crate::rows::{check_rows, not_rows};
use crate::{
    ADD_FIXED_BYTES, ADD_ROW_BYTES, ADD_TEXT_FACTOR, AddReport, EMPTY, GROUP, LABEL,
    MAX_TEXT_BYTES, OCCURRENCES, SCHEMA_VERSION, SOURCE, Store, StoreError, TEXT,
    TEXT_LONGER_THAN_INPUT, TRUNCATED, VECTOR, failed, log_id, sqlite,
};

impl Store {
    /// One add inside the open transaction of a fill: everything of
    /// [`Store::add_with`] but the origin, the transaction and the giving back of
    /// SQLite's memory.
    pub(super) fn add_rows(
        &mut self,
        rows: &DataFrame,
        budget: &mut MemoryBudget,
    ) -> Result<AddReport, StoreError> {
        check_rows(rows)?;
        let longest = longest_text(rows)?;
        if longest.bytes > MAX_TEXT_BYTES {
            return Err(StoreError::InvalidRows {
                detail: format!(
                    "row {}: the text has {} bytes; a stored text has at most {MAX_TEXT_BYTES} \
                     bytes, the longest for which the memory of the text index is known",
                    longest.row, longest.bytes
                ),
            });
        }

        // The text index still holds its table for the longest text it indexed on this
        // connection, so that text counts when it is longer than any of this frame.
        let counted = longest.bytes.max(self.indexed_text_bytes);
        let text_share = ADD_TEXT_FACTOR * counted;
        let own = self.add_share_bytes(longest.bytes);
        let left = budget.left_bytes();
        if left < own {
            let which = if counted == longest.bytes {
                format!("{} bytes, row {}", longest.bytes, longest.row)
            } else {
                format!(
                    "{counted} bytes, indexed by an earlier add on this open store, whose \
                     table the text index still holds"
                )
            };
            return Err(StoreError::Memory(L2dError::Refused {
                reason: format!(
                    "adding to a store needs {own} bytes beside the rows: {ADD_FIXED_BYTES} \
                     bytes for the database itself and {text_share} bytes for indexing the \
                     longest text ({which}; {ADD_TEXT_FACTOR} bytes for each of its bytes); \
                     but {left} bytes are left of the memory limit of {} bytes; nothing was \
                     written",
                    budget.limit_bytes()
                ),
            }));
        }
        // What the caller holds already (its frames) stays counted during the add.
        let held = budget.usable_bytes() - left;
        budget.hold(held + own);
        let result = self.write_in_batches(rows, budget, own, longest.bytes);
        budget.hold(held);
        result
    }

    fn write_in_batches(
        &mut self,
        rows: &DataFrame,
        budget: &mut MemoryBudget,
        own: u64,
        longest_text_bytes: u64,
    ) -> Result<AddReport, StoreError> {
        let total = rows.height() as u64;
        let bytes_per_row = (rows.estimated_size() as u64).div_ceil(total.max(1)) + ADD_ROW_BYTES;
        let mut plan = budget
            .plan(total, bytes_per_row)
            .map_err(StoreError::Memory)?;
        let mut report = AddReport {
            rows: total,
            added: 0,
            repeated: 0,
            held_bytes: own,
            longest_text_bytes,
            plan: plan.clone(),
        };
        if total == 0 {
            return Ok(report);
        }
        let path = self.path.clone();
        let fail = |error: rusqlite::Error| failed("adding to the store", &path, error);
        let dimension = usize::from(self.meta.identity.dimension);
        let revision = self.meta.identity.revision.clone();
        // A file of format 1 has no columns for the two flags that format 2 added.
        let with_flags = self.format >= SCHEMA_VERSION;
        // From here on texts are indexed, also by an add that fails later.
        self.indexed_text_bytes = self.indexed_text_bytes.max(longest_text_bytes);
        // A store written before the index over the text lengths existed gets it with
        // its first add; otherwise this does nothing.
        self.connection
            .execute_batch(sqlite::TEXT_BYTES_INDEX_SQL)
            .map_err(fail)?;
        let insert = if with_flags {
            "INSERT INTO logs (id, text, source, occurrences, label, group_key, truncated, \
             vector, encoder_revision, text_longer_than_input, empty) \
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11) \
             ON CONFLICT (id) DO NOTHING"
        } else {
            "INSERT INTO logs (id, text, source, occurrences, label, group_key, truncated, \
             vector, encoder_revision) \
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9) \
             ON CONFLICT (id) DO NOTHING"
        };
        let mut writer = Writer {
            insert: self.connection.prepare(insert).map_err(fail)?,
            repeat: self
                .connection
                .prepare("UPDATE logs SET occurrences = occurrences + ?2 WHERE id = ?1")
                .map_err(fail)?,
            dimension,
            revision: &revision,
            path: &path,
            with_flags,
            blob: Vec::with_capacity(dimension * 4),
        };
        let mut done = 0u64;
        while done < total {
            let batch_rows = budget
                .next_batch_rows(&mut plan, done)
                .map_err(|error| refused_between_batches(error, own, done))?
                .min(total - done);
            let batch = rows.slice(done as i64, batch_rows as usize);
            writer.write(&batch, done, &mut report)?;
            done += batch_rows;
        }
        report.plan = plan;
        Ok(report)
    }
}

/// The longest text of a rows frame.
struct LongestText {
    /// Its length in bytes; 0 for a frame without rows.
    bytes: u64,
    /// Its row, counted from 1 (the first of that length); 0 for a frame without rows.
    row: u64,
}

fn longest_text(rows: &DataFrame) -> Result<LongestText, StoreError> {
    let texts = rows
        .column(TEXT)
        .and_then(|column| column.str())
        .map_err(|error| not_rows(&error))?;
    let mut longest = LongestText { bytes: 0, row: 0 };
    for (index, text) in texts.iter().enumerate() {
        let bytes = text.map_or(0, str::len) as u64;
        if bytes > longest.bytes || longest.row == 0 {
            longest = LongestText {
                bytes,
                row: index as u64 + 1,
            };
        }
    }
    Ok(longest)
}

/// The refusal of the memory budget before a batch that is not the first, in the
/// store's terms: the budget's own text speaks of rows read and held, but what an add
/// holds is its own share, and what it has written so far is rolled back.
fn refused_between_batches(error: L2dError, own: u64, rows_written: u64) -> StoreError {
    StoreError::Memory(match error {
        L2dError::Refused { reason } => L2dError::Refused {
            reason: format!(
                "{}; of what is held, {own} bytes are the store's own share for this add \
                 (the database and the indexing of its longest text) and the rest is what \
                 the caller held before; the {rows_written} rows written so far were rolled \
                 back and the store is as it was",
                reason.replace("is held by the rows read so far", "is held")
            ),
        },
        other => other,
    })
}

/// Writes rows through the two statements of an add.
struct Writer<'a> {
    insert: Statement<'a>,
    repeat: Statement<'a>,
    dimension: usize,
    revision: &'a str,
    path: &'a Path,
    /// Whether the file has the columns `text_longer_than_input` and `empty` (format 2)
    /// and the insert statement takes them.
    with_flags: bool,
    /// The vector of the row being written, as it is stored; reused from row to row.
    blob: Vec<u8>,
}

impl Writer<'_> {
    /// Writes the rows of `batch`, whose first row is row `rows_before + 1` of the
    /// frame.
    fn write(
        &mut self,
        batch: &DataFrame,
        rows_before: u64,
        report: &mut AddReport,
    ) -> Result<(), StoreError> {
        let column = |name: &str| batch.column(name).map_err(|error| not_rows(&error));
        let texts = column(TEXT)?.str().map_err(|e| not_rows(&e))?;
        let sources = column(SOURCE)?.str().map_err(|e| not_rows(&e))?;
        let occurrences = column(OCCURRENCES)?.u32().map_err(|e| not_rows(&e))?;
        let labels = column(LABEL)?.str().map_err(|e| not_rows(&e))?;
        let groups = column(GROUP)?.str().map_err(|e| not_rows(&e))?;
        let truncated = column(TRUNCATED)?.bool().map_err(|e| not_rows(&e))?;
        let longer = column(TEXT_LONGER_THAN_INPUT)?
            .bool()
            .map_err(|e| not_rows(&e))?;
        let empty = column(EMPTY)?.bool().map_err(|e| not_rows(&e))?;
        let vectors = column(VECTOR)?.list().map_err(|e| not_rows(&e))?;

        let flags = truncated.iter().zip(longer.iter()).zip(empty.iter());
        let values = texts
            .iter()
            .zip(sources.iter())
            .zip(occurrences.iter())
            .zip(labels.iter())
            .zip(groups.iter())
            .zip(flags)
            .zip(vectors.amortized_iter());
        for (index, value) in values.enumerate() {
            let row = rows_before + index as u64 + 1;
            let ((((((text, source), occurrences), label), group), flags), vector) = value;
            let ((truncated, longer), empty) = flags;
            let invalid = |what: String| StoreError::InvalidRows {
                detail: format!("row {row}: {what}"),
            };
            let absent = |name: &str| invalid(format!("'{name}' is absent"));
            let text = text.ok_or_else(|| absent(TEXT))?;
            let source = source.ok_or_else(|| absent(SOURCE))?;
            let occurrences = occurrences.ok_or_else(|| absent(OCCURRENCES))?;
            let label = label.ok_or_else(|| absent(LABEL))?;
            let truncated = truncated.ok_or_else(|| absent(TRUNCATED))?;
            let longer = longer.ok_or_else(|| absent(TEXT_LONGER_THAN_INPUT))?;
            let empty = empty.ok_or_else(|| absent(EMPTY))?;
            let vector = vector.ok_or_else(|| absent(VECTOR))?;

            if let Some(at) = text.find('\0') {
                return Err(invalid(format!(
                    "the text holds a NUL character (at byte {}); the text index reads a \
                     text up to its first NUL only, so what follows could not be searched",
                    at + 1
                )));
            }
            if Label::from_name(label).is_none() {
                return Err(invalid(format!(
                    "the label '{label}' is not good, bad or unknown"
                )));
            }
            if occurrences == 0 {
                return Err(invalid(
                    "the occurrence count is 0; a stored log occurred at least once".into(),
                ));
            }
            let vector = vector.as_ref().f32().map_err(|e| not_rows(&e))?;
            if vector.len() != self.dimension {
                return Err(invalid(format!(
                    "the vector has {} values; the store's encoder has the dimension {}",
                    vector.len(),
                    self.dimension
                )));
            }
            self.blob.clear();
            for (position, value) in vector.iter().enumerate() {
                match value {
                    Some(value) if value.is_finite() => {
                        self.blob.extend_from_slice(&value.to_le_bytes());
                    }
                    Some(value) => {
                        return Err(invalid(format!(
                            "value {} of the vector is {value}, not a finite number",
                            position + 1
                        )));
                    }
                    None => {
                        return Err(invalid(format!(
                            "value {} of the vector is absent",
                            position + 1
                        )));
                    }
                }
            }

            let id = log_id(source, text);
            let fail = |error: rusqlite::Error| {
                failed(
                    "adding to the store",
                    self.path,
                    format!("row {row}: {error}"),
                )
            };
            let inserted = if self.with_flags {
                self.insert.execute(rusqlite::params![
                    id,
                    text,
                    source,
                    occurrences,
                    label,
                    group,
                    truncated,
                    self.blob.as_slice(),
                    self.revision,
                    longer,
                    empty,
                ])
            } else {
                // Format 1: the file has no place for the two other flags.
                self.insert.execute(rusqlite::params![
                    id,
                    text,
                    source,
                    occurrences,
                    label,
                    group,
                    truncated,
                    self.blob.as_slice(),
                    self.revision,
                ])
            }
            .map_err(fail)?;
            if inserted == 1 {
                report.added += 1;
                continue;
            }
            let repeated = self
                .repeat
                .execute(rusqlite::params![id, occurrences])
                .map_err(fail)?;
            if repeated != 1 {
                return Err(failed(
                    "adding to the store",
                    self.path,
                    format!("row {row}: the id {id} was neither inserted nor found"),
                ));
            }
            report.repeated += 1;
        }
        Ok(())
    }
}
