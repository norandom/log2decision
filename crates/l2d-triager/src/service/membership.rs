//! Membership of the originals of one snapshot in a named set: known-in, known-out or
//! not evaluated, and the three-valued expressions over such sets (design.md,
//! "Membership, cost and evidence").

use std::sync::Arc;

use l2d_core::L2dError;
use serde_json::{Value, json};

use super::tables::{BLOCK_ROWS, SetDir, Table};
use super::wire::share;
// `expr` keeps its paths `super::wire::...`: this import makes them resolve here.
use super::wire;

mod expr;

pub(crate) use expr::{Expr, check_names};

/// The membership of one original in one set.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum State {
    Out = 0,
    In = 1,
    /// Not evaluated: outside the producer's scope, or without a usable output.
    Unknown = 2,
}

impl State {
    pub fn name(self) -> &'static str {
        match self {
            State::Out => "out",
            State::In => "in",
            State::Unknown => "not_evaluated",
        }
    }

    /// The state a code of [`States`] stands for.
    pub fn of(bits: u8) -> Self {
        match bits & 3 {
            0 => State::Out,
            1 => State::In,
            _ => State::Unknown,
        }
    }

    pub fn and(self, other: State) -> State {
        match (self, other) {
            (State::Out, _) | (_, State::Out) => State::Out,
            (State::In, State::In) => State::In,
            _ => State::Unknown,
        }
    }

    pub fn or(self, other: State) -> State {
        match (self, other) {
            (State::In, _) | (_, State::In) => State::In,
            (State::Out, State::Out) => State::Out,
            _ => State::Unknown,
        }
    }

    /// The complement within the declared parent; what is unknown stays unknown.
    pub fn not(self) -> State {
        match self {
            State::In => State::Out,
            State::Out => State::In,
            State::Unknown => State::Unknown,
        }
    }
}

/// The code of a row that was not evaluated because its producer abstained on it. It
/// reads as [`State::Unknown`]; only a reason tells it from [`State::Unknown`]'s own
/// code, which stands for a row outside what the producer assessed.
pub(crate) const ABSTAINED: u8 = 3;

/// Two bits per row of a snapshot's relation, in memory or in a file of the work
/// directory: the code of a [`State`], or [`ABSTAINED`].
pub(crate) struct States {
    table: Table,
    rows: u64,
}

impl States {
    /// The bytes of one block of states.
    pub const BLOCK_BYTES: usize = BLOCK_ROWS as usize / 4;

    /// What the states of `rows` rows take, in memory or on disk.
    pub fn bytes_for(rows: u64) -> u64 {
        rows.div_ceil(4).max(1)
    }

    /// Every row in `fill`, in memory. The caller has asked the budget for
    /// [`States::bytes_for`].
    pub fn in_memory(rows: u64, fill: State) -> Self {
        let pattern = (fill as u8) * 0b0101_0101;
        Self {
            table: Table::in_memory(Self::bytes_for(rows), pattern),
            rows,
        }
    }

    /// A file for the states of `rows` rows, every row out, to be written block by
    /// block.
    pub fn on_disk(dir: &Arc<SetDir>, rows: u64) -> Result<Self, L2dError> {
        Ok(Self {
            table: Table::on_disk(dir, "states.bin", Self::bytes_for(rows))?,
            rows,
        })
    }

    pub fn rows(&self) -> u64 {
        self.rows
    }

    pub fn is_on_disk(&self) -> bool {
        self.table.is_on_disk()
    }

    pub fn held_bytes(&self) -> u64 {
        self.table.held_bytes()
    }

    pub fn disk_bytes(&self) -> u64 {
        self.table.disk_bytes()
    }

    /// The table, for a move to disk ([`Table::move_to_disk`]).
    pub fn table(&self) -> &Table {
        &self.table
    }

    /// The code of `row`: one cell read, without a buffer.
    pub fn code(&self, row: u64) -> Result<u8, L2dError> {
        let mut byte = [0u8];
        self.table.read(row / 4, &mut byte)?;
        Ok((byte[0] >> ((row % 4) * 2)) & 3)
    }

    pub fn get(&self, row: u64) -> Result<State, L2dError> {
        self.code(row).map(State::of)
    }

    pub fn set(&mut self, row: u64, code: u8) -> Result<(), L2dError> {
        let mut byte = [0u8];
        self.table.read(row / 4, &mut byte)?;
        let shift = (row % 4) * 2;
        byte[0] = (byte[0] & !(3 << shift)) | ((code & 3) << shift);
        self.table.write(row / 4, &byte)
    }

    /// Reads the codes of the block that starts at `first`, a multiple of
    /// [`BLOCK_ROWS`], into `out`, which holds [`States::BLOCK_BYTES`], and returns how
    /// many rows the block has. [`code_in`] reads one of them.
    pub fn read_block(&self, first: u64, out: &mut [u8]) -> Result<usize, L2dError> {
        debug_assert!(first.is_multiple_of(BLOCK_ROWS));
        let rows = BLOCK_ROWS.min(self.rows.saturating_sub(first)) as usize;
        self.table.read(first / 4, &mut out[..rows.div_ceil(4)])?;
        Ok(rows)
    }

    /// Writes the first `rows` codes of `block` as the block that starts at `first`.
    pub fn write_block(&mut self, first: u64, block: &[u8], rows: usize) -> Result<(), L2dError> {
        debug_assert!(first.is_multiple_of(BLOCK_ROWS));
        self.table.write(first / 4, &block[..rows.div_ceil(4)])
    }
}

/// The code at `at` of a block read with [`States::read_block`].
pub(crate) fn code_in(block: &[u8], at: usize) -> u8 {
    (block[at / 4] >> ((at % 4) * 2)) & 3
}

/// Sets the code at `at` of a block to be written with [`States::write_block`].
pub(crate) fn put_code(block: &mut [u8], at: usize, code: u8) {
    let shift = (at % 4) * 2;
    block[at / 4] = (block[at / 4] & !(3 << shift)) | ((code & 3) << shift);
}

/// Originals and occurrences by state, within one parent population.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct Tally {
    pub originals: [u64; 3],
    pub occurrences: [u64; 3],
    /// Of what is unknown: the originals and occurrences the producer abstained on.
    pub abstained: (u64, u64),
}

impl Tally {
    pub fn add(&mut self, state: State, occurrences: u64) {
        self.originals[state as usize] += 1;
        self.occurrences[state as usize] += occurrences;
    }

    /// Adds a row by its code: as [`Tally::add`], with an abstention counted apart.
    pub fn add_code(&mut self, code: u8, occurrences: u64) {
        self.add(State::of(code), occurrences);
        if code == ABSTAINED {
            self.abstained.0 += 1;
            self.abstained.1 += occurrences;
        }
    }

    pub fn parent(&self) -> (u64, u64) {
        (self.originals.iter().sum(), self.occurrences.iter().sum())
    }

    pub fn of(&self, state: State) -> (u64, u64) {
        (
            self.originals[state as usize],
            self.occurrences[state as usize],
        )
    }

    /// The reduction receipt of one unit: parent, in, out, unknown and the retained
    /// share, whose denominator is the parent.
    fn unit(&self, unit: &str, counts: &[u64; 3]) -> Value {
        let parent: u64 = counts.iter().sum();
        json!({
            "unit": unit,
            "parent": parent,
            "in": counts[State::In as usize],
            "out": counts[State::Out as usize],
            "unknown": counts[State::Unknown as usize],
            "retained_share": share(counts[State::In as usize], parent),
        })
    }

    pub fn counts(&self) -> Value {
        self.unit("distinct_originals", &self.originals)
    }

    pub fn occurrence_counts(&self) -> Value {
        self.unit("occurrences", &self.occurrences)
    }
}

#[cfg(test)]
mod tests;
