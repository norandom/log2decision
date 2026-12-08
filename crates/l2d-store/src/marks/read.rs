//! What marking reads of a store: its content hash, the ids of the logs a phrase finds
//! through the text search, and the logs in batches of `(seq, id, text)`, with their
//! occurrences for the pattern store.

use l2d_core::polars::prelude::DataFrame;
use l2d_core::{L2dError, MemoryBudget};
use sha2::{Digest, Sha256};

use crate::query::{Compiled, Filter, READ_FIXED_BYTES, READ_ROW_BYTES, TEXT_READ_FACTOR};
use crate::{Store, StoreError, failed};

use super::{CONTENT_HASH_SQL, TEXT_BATCH_SQL, TextBatch, hex};

impl Store {
    /// The store's content hash (see the module description), read within `budget`:
    /// the search's fixed share is held while it runs, nothing else.
    pub fn content_sha256_with(&self, budget: &mut MemoryBudget) -> Result<String, StoreError> {
        let filter = Filter::default();
        let compiled = Compiled::new(&filter)?;
        self.search(&compiled, 0, "", budget, |_, _| {
            let read = || -> rusqlite::Result<String> {
                let mut statement = self.connection.prepare(CONTENT_HASH_SQL)?;
                let mut rows = statement.query([])?;
                let mut hasher = Sha256::new();
                while let Some(row) = rows.next()? {
                    hasher.update(row.get_ref(0)?.as_str()?.as_bytes());
                }
                Ok(hex(&hasher.finalize()))
            };
            read().map_err(|error| self.failure(error))
        })
    }

    /// Hands `each` the id of every stored log whose text contains `phrase` byte for
    /// byte, in the order stored, through the store's text search; returns how many.
    /// The matches are counted first and `id_bytes` for each is asked of the budget
    /// beside the search's share: [`StoreError::Memory`] with the figures when that is
    /// not left, before an id is handed out. An empty phrase is
    /// [`StoreError::InvalidQuery`].
    pub fn phrase_ids_with(
        &self,
        phrase: &str,
        id_bytes: u64,
        budget: &mut MemoryBudget,
        mut each: impl FnMut(&str),
    ) -> Result<u64, StoreError> {
        let filter = Filter {
            contains: vec![phrase.to_string()],
            case_exact: true,
            ..Filter::default()
        };
        let compiled = Compiled::new(&filter)?;
        self.search(&compiled, 0, "", budget, |budget, own| {
            let rows = self.measure(&compiled, usize::MAX)?.rows;
            let needed = rows.saturating_mul(id_bytes);
            let left = budget.left_bytes();
            if needed > left {
                return Err(StoreError::Memory(L2dError::Refused {
                    reason: format!(
                        "the ids of the {rows} logs of the store {} that contain the phrase \
                         need {needed} bytes ({id_bytes} each) beside the {own} bytes the \
                         search holds, but {left} bytes are left of the memory limit of {} \
                         bytes; no id was handed out",
                        self.name(),
                        budget.limit_bytes()
                    ),
                }));
            }
            let read = |each: &mut dyn FnMut(&str)| -> rusqlite::Result<u64> {
                let mut statement = self
                    .connection
                    .prepare(&compiled.sql("octet_length(logs.text), logs.text, logs.id"))?;
                let mut cursor = statement.query(compiled.parameters().as_slice())?;
                let mut read = 0u64;
                while let Some(row) = cursor.next()? {
                    if compiled.accepts(row, 0, 1)? {
                        each(row.get_ref(2)?.as_str()?);
                        read += 1;
                    }
                }
                Ok(read)
            };
            let read = read(&mut each).map_err(|error| self.failure(error))?;
            if read != rows {
                return Err(failed(
                    "searching the store",
                    self.path(),
                    format!(
                        "{rows} logs matched when they were counted, {read} when they were read"
                    ),
                ));
            }
            Ok(read)
        })
    }

    /// Hands `each` every stored log in batches (see the module description) and
    /// returns how many logs were read. `beside` is what the caller holds beside the
    /// read before the first batch, and `each` returns what it holds after each batch;
    /// `per_row` is what the caller may take for each row of a batch while it has the
    /// batch. An error of `each` ends the read and is returned as it is (in
    /// [`StoreError::Memory`]). The budget holds afterwards what it held before.
    pub fn text_batches_with(
        &self,
        beside: u64,
        per_row: u64,
        budget: &mut MemoryBudget,
        each: impl FnMut(&DataFrame) -> Result<u64, L2dError>,
    ) -> Result<u64, StoreError> {
        self.pattern_text_batches(false, beside, per_row, budget, each)
    }
    pub(super) fn pattern_text_batches(
        &self,
        counts: bool,
        beside: u64,
        per_row: u64,
        budget: &mut MemoryBudget,
        mut each: impl FnMut(&DataFrame) -> Result<u64, L2dError>,
    ) -> Result<u64, StoreError> {
        let filter = Filter::default();
        let compiled = Compiled::new(&filter)?;
        self.search(&compiled, 0, "", budget, |budget, own| {
            // The maximum and the cursor must belong to the SAME read snapshot.
            // A writer can commit a longer text before BEGIN. Reserve its native
            // reader before preparing or stepping the text query, not afterwards.
            let longest = self.longest_text_bytes()?;
            let reading = TEXT_READ_FACTOR.saturating_mul(longest);
            budget
                .require_whole(
                    reading,
                    "reading stored texts from the same snapshot as the longest-text bound",
                )
                .map_err(StoreError::Memory)?;
            budget.hold(budget.held_bytes().saturating_add(reading));
            let own = own.saturating_add(reading);
            let left = budget.left_bytes();
            let limit = budget.limit_bytes();
            let max_rows = budget.max_batch_rows();
            let row = |text: u64| READ_ROW_BYTES + 2 * text + per_row + if counts { 16 } else { 0 };
            let refused = |beside: u64, done: u64| {
                StoreError::Memory(L2dError::Refused {
                    reason: format!(
                        "reading the store {} in batches needs {} bytes for a batch of one row \
                         of its longest text ({longest} bytes) beside the {beside} bytes held \
                         beside the read and the {own} bytes the read holds, but {left} bytes \
                         are left of the memory limit of {limit} bytes; stopped after {done} \
                         logs",
                        self.name(),
                        READ_FIXED_BYTES + row(longest)
                    ),
                })
            };
            let fail = |error| self.failure(error);
            let mut statement = self
                .connection
                .prepare(if counts {
                    "SELECT seq,id,text,occurrences FROM logs ORDER BY seq"
                } else {
                    TEXT_BATCH_SQL
                })
                .map_err(fail)?;
            let mut cursor = statement.query([]).map_err(fail)?;
            let mut beside = beside;
            let mut done = 0u64;
            let mut batch = TextBatch::new();
            let mut rows = 0u64;
            let mut bytes = READ_FIXED_BYTES;
            loop {
                let room = left.saturating_sub(beside);
                if rows == 0 && bytes + row(longest) > room {
                    return Err(refused(beside, done));
                }
                let full = rows > 0 && (rows == max_rows || bytes + row(longest) > room);
                let next = if full {
                    None
                } else {
                    cursor.next().map_err(fail)?
                };
                if let Some(next) = next {
                    let mut read = || -> rusqlite::Result<u64> {
                        let text = next.get_ref(2)?.as_str()?;
                        batch.seq.push(next.get(0)?);
                        if counts {
                            batch.occurrences.push(next.get(3)?);
                        }
                        batch.id.append_value(next.get_ref(1)?.as_str()?);
                        batch.text.append_value(text);
                        Ok(text.len() as u64)
                    };
                    bytes += row(read().map_err(fail)?);
                    rows += 1;
                    continue;
                }
                if rows == 0 {
                    return Ok(done);
                }
                let frame = std::mem::replace(&mut batch, TextBatch::new())
                    .finish(counts)
                    .map_err(|error| failed("reading the store", self.path(), error))?;
                beside = each(&frame).map_err(StoreError::Memory)?;
                drop(frame);
                done += rows;
                rows = 0;
                bytes = READ_FIXED_BYTES;
            }
        })
    }
}
