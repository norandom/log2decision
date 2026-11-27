//! The scores of a selection: one `f32` a row, in memory or on disk.

use std::sync::Arc;

use l2d_core::L2dError;

use super::{BLOCK_ROWS, Backing, SetDir, Table};

/// The score of every original of a snapshot under one frozen scorer: four bytes a
/// row, not a number where the scorer gave none or was not asked.
pub(crate) struct Scores {
    table: Table,
    rows: u64,
}

impl Scores {
    /// The bytes of one block of scores.
    pub const BLOCK_BYTES: usize = BLOCK_ROWS as usize * 4;

    pub fn bytes_for(rows: u64) -> u64 {
        rows.saturating_mul(4).max(4)
    }

    /// No score for any row, in memory. The caller has asked the budget for
    /// [`Scores::bytes_for`].
    pub fn in_memory(rows: u64) -> Self {
        let mut table = Table::in_memory(Self::bytes_for(rows), 0);
        if let Backing::Memory(bytes) = table.backing_mut() {
            for cell in bytes.as_chunks_mut::<4>().0 {
                *cell = f32::NAN.to_le_bytes();
            }
        }
        Self { table, rows }
    }

    /// A file for the scores of `rows` rows, to be written block by block.
    pub fn on_disk(dir: &Arc<SetDir>, rows: u64) -> Result<Self, L2dError> {
        Ok(Self {
            table: Table::on_disk(dir, "scores.bin", Self::bytes_for(rows))?,
            rows,
        })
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

    pub fn get(&self, row: u64) -> Result<f32, L2dError> {
        let mut cell = [0u8; 4];
        self.table.read(row * 4, &mut cell)?;
        Ok(f32::from_le_bytes(cell))
    }

    pub fn set(&mut self, row: u64, score: f32) -> Result<(), L2dError> {
        self.table.write(row * 4, &score.to_le_bytes())
    }

    /// Reads the scores of the block that starts at `first` into `out`, which holds
    /// [`Scores::BLOCK_BYTES`], and returns how many rows the block has.
    pub fn read_block(&self, first: u64, out: &mut [u8]) -> Result<usize, L2dError> {
        let rows = BLOCK_ROWS.min(self.rows.saturating_sub(first)) as usize;
        self.table.read(first * 4, &mut out[..rows * 4])?;
        Ok(rows)
    }

    /// Writes the first `rows` scores of `block` as the block that starts at `first`.
    pub fn write_block(&mut self, first: u64, block: &[u8], rows: usize) -> Result<(), L2dError> {
        self.table.write(first * 4, &block[..rows * 4])
    }
}

/// The score at `at` of a block read with [`Scores::read_block`].
pub(crate) fn score_in(block: &[u8], at: usize) -> f32 {
    f32::from_le_bytes(block[at * 4..at * 4 + 4].try_into().expect("4 bytes"))
}
