//! The batches into the deduplication set: a parsed batch counted in the set, or its
//! rows that the frozen set does not hold written to disk, and the frame of its new
//! texts; deduplication on disk at the end of the read and the frames of the rows on
//! disk; and the growth of the set checked against the budget.

use std::collections::hash_map::Entry;

use polars::prelude::{BooleanChunked, Column, DataFrame, DataType, NewChunkedArray};

use crate::adapters::lines::NO_SEPARATOR;
use crate::error::L2dError;
use crate::input::{
    Accepted, PARSE_BATCH_BYTES, PARSE_EXPANSION, PARSE_ROW_BYTES, combine, csv_field_name,
    frame_error, own_strings, parse_csv_records,
};
use crate::memory::{MemoryBudget, PROCESS_BASELINE_BYTES, exact};
use crate::types::{Label, LogsFrame};
use crate::zip_spill::{Merge, SPILL_HELD_WITHOUT_COUNTS_LEAST};

use super::{ZipInput, text_key};

impl ZipInput {
    /// Has Polars parse the accepted lines of one batch, counts their texts in the
    /// set, and returns the texts that are new, as a logs frame; `None` when none is.
    pub(super) fn merge(
        &mut self,
        accepted: Accepted,
        budget: &MemoryBudget,
        smallest: u64,
    ) -> Result<Option<LogsFrame>, L2dError> {
        let failed = |error| frame_error("reading a batch of the archive", &error);
        let text = parse_csv_records(accepted.raw(), 1, &[0], NO_SEPARATOR, None)?
            .column(&csv_field_name(0))
            .map_err(failed)?
            .clone();
        let rows = text.len();
        let label = Column::new("label".into(), vec![Label::Unknown.as_str(); rows]);
        let group = Column::full_null("group".into(), rows, &DataType::String);
        // One row per distinct text of the batch, in order of first occurrence.
        let batch = combine(accepted.rows(text, label, group)?)?;

        let texts = batch
            .column(LogsFrame::TEXT)
            .and_then(Column::str)
            .map_err(failed)?;
        let occurrences = batch
            .column(LogsFrame::OCCURRENCES)
            .and_then(Column::u32)
            .map_err(failed)?;
        // The keys once (16 bytes a row, within the fixed cost of a row), so that the
        // set grows for the texts that are new and not for every row of the batch.
        let keys: Vec<[u8; 16]> = texts
            .iter()
            .map(|text| text.map(text_key))
            .collect::<Option<_>>()
            .ok_or_else(|| L2dError::Runtime {
                detail: "a batch of the archive holds a row without text".into(),
            })?;
        let new = keys
            .iter()
            .filter(|key| !self.counts.contains_key(*key))
            .count();
        if self.can_freeze() {
            let over_most = self
                .max_set_texts()
                .is_some_and(|most| (self.counts.len() + new) as u64 > most);
            let growth = self.growth_bytes(new as u64);
            let held = self.held_bytes();
            let usable = budget.usable_bytes();
            // The room for buffers made now: what is left beside the smallest batch.
            let between = usable.saturating_sub(held + PARSE_BATCH_BYTES + smallest);
            let freeze = match self.spill {
                // While it grows the old and the new table exist together; after it
                // the smallest batch must still fit.
                Some(_) => (over_most
                    || (growth > 0 && held + growth + PARSE_BATCH_BYTES + smallest > usable))
                    .then_some(between),
                // No directory yet, and this batch was planned without its buffers.
                // While the set can grow it grows, as without a directory, and the
                // freeze waits for the end of the batch ([`ZipInput::require_held`]).
                // When it cannot, the buffers take the room that was kept for its
                // growth by this batch, when the smallest of them fit there; otherwise
                // the growth is refused as without a directory.
                None => {
                    let spare = self.reserved_held.saturating_sub(held);
                    if over_most {
                        Some(between)
                    } else if growth > 0
                        && held + growth > usable
                        && SPILL_HELD_WITHOUT_COUNTS_LEAST <= spare
                    {
                        Some(spare)
                    } else {
                        None
                    }
                }
            };
            if let Some(room) = freeze {
                self.freeze(room)?;
                budget.note_spill();
                // What is held now, the buffers of a directory made now included,
                // must leave the fixed memory of a batch.
                self.require_held(budget, 0)?;
            }
        }
        let (held, records, entries) = (self.held_bytes(), self.records, self.next_entry);
        if let Some(spill) = &mut self.spill
            && spill.frozen()
        {
            // The set takes no new text: the rows it does not hold go to disk. What a
            // partition's set may take when the partitions are deduplicated is what
            // the limit leaves now, or less.
            let room = budget
                .usable_bytes()
                .saturating_sub(held + PARSE_BATCH_BYTES);
            let positions = batch
                .column(LogsFrame::FIRST_POSITION)
                .and_then(Column::u64)
                .map_err(failed)?;
            let rows = keys
                .iter()
                .zip(texts.iter())
                .zip(positions.iter().zip(occurrences.iter()));
            for ((key, text), (position, count)) in rows {
                let (Some(text), Some(position), Some(count)) = (text, position, count) else {
                    return Err(L2dError::Runtime {
                        detail: "a batch of the archive holds a row without text, position or \
                                 count"
                            .into(),
                    });
                };
                match self.counts.get_mut(key) {
                    Some(seen) => *seen = seen.saturating_add(count),
                    None => spill.spill(key, position, count, text)?,
                }
            }
            // The batch is let go: its memory is the room, and a partition whose
            // distinct keys may no longer fit it is counted there.
            drop(keys);
            drop(batch);
            spill.check_partitions(room).map_err(|error| match error {
                L2dError::Refused { reason } => L2dError::Refused {
                    reason: format!(
                        "{reason}; stopped after {records} records of {entries} entries"
                    ),
                },
                other => other,
            })?;
            return Ok(None);
        }
        self.grow_for(new as u64, budget)?;
        let mut is_new = Vec::with_capacity(batch.height());
        for (key, count) in keys.into_iter().zip(occurrences.iter()) {
            let Some(count) = count else {
                return Err(L2dError::Runtime {
                    detail: "a batch of the archive holds a row without a count".into(),
                });
            };
            match self.counts.entry(key) {
                Entry::Occupied(mut seen) => {
                    *seen.get_mut() = seen.get().saturating_add(count);
                    is_new.push(false);
                }
                Entry::Vacant(new) => {
                    // For the counts over the archive, read out in row order later.
                    if let Some(spill) = &mut self.spill {
                        spill.note_key(new.key())?;
                    }
                    new.insert(count);
                    is_new.push(true);
                }
            }
        }
        if !is_new.contains(&true) {
            return Ok(None);
        }
        let new = batch
            .filter(&BooleanChunked::from_slice("new".into(), &is_new))
            .map_err(failed)?;
        let column = |name: &str| new.column(name).cloned().map_err(failed);
        let frame = DataFrame::new(vec![
            column(LogsFrame::TEXT)?,
            Column::new(
                LogsFrame::LABEL.into(),
                vec![Label::Unknown.as_str(); new.height()],
            ),
            Column::full_null(LogsFrame::GROUP.into(), new.height(), &DataType::String),
            column(LogsFrame::FIRST_POSITION)?,
            column(LogsFrame::OCCURRENCES)?,
        ])
        .map_err(failed)?;
        // The texts point into the buffers of the parse; own copies let go of them.
        LogsFrame::new(own_strings(frame)?).map(Some)
    }

    /// Deduplicates the rows on disk, partition by partition, and opens the result
    /// for merging; `None` without a directory for it.
    pub(super) fn deduplicate_on_disk(
        &mut self,
        budget: &mut MemoryBudget,
    ) -> Result<Option<Merge>, L2dError> {
        let held = self.held_bytes();
        budget.hold(held.saturating_add(PARSE_BATCH_BYTES));
        let room = budget.left_bytes();
        match &mut self.spill {
            Some(spill) => {
                spill.deduplicate(room)?;
                spill.merge().map(Some)
            }
            None => Ok(None),
        }
    }

    /// The next frame of the rows on disk, in order of first occurrence, with their
    /// occurrence counts over the archive; `None` at their end.
    ///
    /// A frame is cut like a batch: at most the largest batch of rows, and no more
    /// text than a batch of that text would be allowed to hold.
    pub(super) fn merged_frame(
        &mut self,
        merge: &mut Merge,
        budget: &mut MemoryBudget,
    ) -> Result<Option<LogsFrame>, L2dError> {
        let held = self.require_held(budget, 0)?;
        budget.hold(held.saturating_add(PARSE_BATCH_BYTES));
        let room = budget.left_bytes();
        let max_rows = budget.max_batch_rows().min(room / PARSE_ROW_BYTES);
        let max_bytes = (room as f64 / PARSE_EXPANSION) as u64;
        let Some((texts, positions, counts)) = merge.next_rows(max_rows, max_bytes)? else {
            return Ok(None);
        };
        if let Some(spill) = &mut self.spill {
            spill.note_counts(&counts)?;
        }
        let rows = texts.len();
        let text = Column::new(LogsFrame::TEXT.into(), &texts);
        drop(texts);
        let frame = DataFrame::new(vec![
            text,
            Column::new(LogsFrame::LABEL.into(), vec![Label::Unknown.as_str(); rows]),
            Column::full_null(LogsFrame::GROUP.into(), rows, &DataType::String),
            Column::new(LogsFrame::FIRST_POSITION.into(), positions),
            Column::new(LogsFrame::OCCURRENCES.into(), counts),
        ])
        .map_err(|error| frame_error("reading the rows deduplicated on disk", &error))?;
        LogsFrame::new(frame).map(Some)
    }

    /// Makes room in the set for `rows` more texts.
    ///
    /// The room was taken off what the batch could use before the batch was read
    /// ([`ZipInput::held_with_growth`]); this is the check that it is really there.
    fn grow_for(&mut self, rows: u64, budget: &MemoryBudget) -> Result<(), L2dError> {
        let growth = self.growth_bytes(rows);
        if growth == 0 {
            return Ok(());
        }
        let needed = self.held_bytes() + growth;
        let refused = |this: &Self| L2dError::Refused {
            reason: format!(
                "the deduplication set of {} distinct texts must grow to take {rows} more and \
                 needs {} for that, but the memory limit of {} leaves {} beside the {} kept for \
                 the tool itself; held for the archive: {}; stopped after {} records of {} \
                 entries",
                this.counts.len(),
                exact(needed),
                exact(budget.limit_bytes()),
                exact(budget.usable_bytes()),
                exact(PROCESS_BASELINE_BYTES),
                this.held_parts(rows),
                this.records,
                this.next_entry,
            ),
        };
        if needed > budget.usable_bytes() {
            return Err(refused(self));
        }
        self.counts
            .try_reserve(rows as usize)
            .map_err(|_| refused(self))
    }
}
