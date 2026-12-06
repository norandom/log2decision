//! Reopening, the rows: each retained original pushed to the relation, its states,
//! values and slot put into the blocks of the sets, a block at a time.

use std::sync::atomic::{AtomicBool, Ordering};

use l2d_core::L2dError;

use super::super::allocate::Slot;
use super::super::membership::put_code;
use super::super::tables::BLOCK_ROWS;
use super::super::wire;
use super::{Described, MAX_ROW_BYTES, ReceiptReader, ReopenHeader, Row, Section, damaged};
use crate::scope::{NativeId, RetainedPush};

/// The rows of a receipt as they are fed to the relation a reopen builds.
pub(super) struct RowFeed<'a> {
    /// The reader, at the first row.
    reader: &'a mut ReceiptReader,
    /// The sets whose blocks take the states and values of the rows.
    sets: &'a mut [Described],
    /// The slots of the saved work set, by their index in it, as the rows hold them.
    slots: &'a mut Vec<(usize, Slot)>,
    /// The buffer of a row line.
    line: Vec<u8>,
    /// The rows the preamble counts.
    rows: u64,
    /// The sets that keep values beside their states.
    valued: usize,
    /// The slots of the saved work set.
    slot_count: usize,
    /// Set when the job is cancelled.
    cancel: &'a AtomicBool,
    /// The occurrences of the rows fed so far.
    occurrences: u64,
    /// The rows fed so far.
    read: u64,
}

impl<'a> RowFeed<'a> {
    /// A feed of the rows `header` counts, from `reader` into the blocks of `sets` and
    /// into `slots`, through the row buffer `line`; it stops when `cancel` is set.
    pub(super) fn new(
        header: &ReopenHeader,
        reader: &'a mut ReceiptReader,
        sets: &'a mut [Described],
        slots: &'a mut Vec<(usize, Slot)>,
        line: Vec<u8>,
        cancel: &'a AtomicBool,
    ) -> Self {
        Self {
            reader,
            sets,
            slots,
            line,
            rows: header.rows,
            valued: header.valued,
            slot_count: header.slot_count,
            cancel,
            occurrences: 0,
            read: 0,
        }
    }

    /// The occurrences of the rows fed so far.
    pub(super) fn occurrences(&self) -> u64 {
        self.occurrences
    }

    /// The rows fed so far.
    pub(super) fn rows_read(&self) -> u64 {
        self.read
    }

    /// Feeds every row: its original to the relation through `push`, its states and
    /// values to the blocks of the sets, written to their tables a block at a time, and
    /// its slot to the slots.
    pub(super) fn feed(&mut self, push: RetainedPush<'_>) -> Result<(), L2dError> {
        let mut first = 0u64;
        for row in 0..self.rows {
            if row % BLOCK_ROWS == 0 && self.cancel.load(Ordering::Relaxed) {
                return Err(wire::cancelled());
            }
            if !self
                .reader
                .read_into(Section::Row, &mut self.line, MAX_ROW_BYTES)?
            {
                return Err(damaged("it ends within its rows"));
            }
            let Row {
                r: (id, native, occurrences, codes, values, slot),
            } = serde_json::from_slice(&self.line).map_err(|_| damaged("a row is malformed"))?;
            let position =
                wire::record_position(id).ok_or_else(|| damaged("a row has no record handle"))?;
            let native = NativeId::from_hex(native)
                .ok_or_else(|| damaged("a row has no native identity"))?;
            let occurrences = u32::try_from(occurrences)
                .ok()
                .filter(|count| *count > 0 && *count < u32::MAX)
                .ok_or_else(|| damaged("a row has no usable occurrence count"))?;
            if codes.len() != self.sets.len() || values.len() != 8 * self.valued {
                return Err(damaged(
                    "a row has another number of states or values than sets",
                ));
            }
            push(position, &native.0, occurrences)?;
            self.occurrences += u64::from(occurrences);
            let at = (row % BLOCK_ROWS) as usize;
            if at == 0 && row > 0 {
                flush(self.sets, first, BLOCK_ROWS as usize)?;
                first = row;
            }
            for (set, code) in self.sets.iter_mut().zip(codes.bytes()) {
                let code = code
                    .checked_sub(b'0')
                    .filter(|code| *code <= 3)
                    .ok_or_else(|| damaged("a state code is not 0 to 3"))?;
                put_code(&mut set.code_block, at, code);
                if let Some(index) = set.values {
                    // `get`, not slicing: eight bytes of text that is not ASCII may end
                    // within a character.
                    let bits = values
                        .get(8 * index..8 * index + 8)
                        .and_then(|hex| u32::from_str_radix(hex, 16).ok())
                        .ok_or_else(|| damaged("a value is not 8 hex digits"))?;
                    set.value_block[at * 4..at * 4 + 4].copy_from_slice(&bits.to_le_bytes());
                }
            }
            if let Some((index, pool, rank, outside)) = slot {
                if self.slots.len() >= self.slot_count || outside > 1 {
                    return Err(damaged("a row holds a slot beyond the work set"));
                }
                self.slots.push((
                    index as usize,
                    Slot {
                        row,
                        pool,
                        rank,
                        outside_candidate: outside == 1,
                    },
                ));
            }
            self.read += 1;
        }
        if self.rows > 0 {
            flush(self.sets, first, (self.rows - first) as usize)?;
        }
        Ok(())
    }
}

/// Writes the blocks of every set, `in_block` rows from `first`, to its tables.
fn flush(sets: &mut [Described], first: u64, in_block: usize) -> Result<(), L2dError> {
    for set in sets.iter_mut() {
        set.states
            .as_mut()
            .expect("the tables of every set are made before its rows")
            .write_block(first, &set.code_block, in_block)?;
        if let Some(scores) = &mut set.scores {
            scores.write_block(first, &set.value_block, in_block)?;
        }
    }
    Ok(())
}
