//! Saving, the blocks every pass reads the retained originals through, and the first
//! pass, which counts them.

use std::sync::Arc;

use l2d_core::L2dError;

use super::super::ops::Worker;
use super::super::state::Set;
use super::super::tables::{BLOCK_ROWS, score_in};
use super::super::wire::Fault;
use super::{JudgedSource, MAX_JUDGED, MAX_JUDGED_LINE_BYTES, MAX_ORIGINALS, retained_at};
use crate::scope::RowBlock;

/// An issued-batch set of the lineage, whose judgments the receipt keeps beside its
/// states.
pub(super) struct JudgedSet<'a> {
    /// Its place in the lineage.
    pub(super) at: usize,
    /// Where its judgments come from.
    pub(super) source: JudgedSource<'a>,
    /// Where its values are among the value blocks, when it keeps values.
    pub(super) value_at: Option<usize>,
}

/// The blocks a save reads the retained originals through, a pass at a time: a block
/// of states of every set of the lineage, a block of values of every set that keeps
/// them, and what decides which of their rows are retained.
pub(super) struct SaveBlocks<'a> {
    /// The saved set.
    pub(super) set: &'a Arc<Set>,
    /// Every set after what it was made from, the saved one among them.
    pub(super) lineage: &'a [Arc<Set>],
    /// The originals of the saved set's snapshot: the rows every pass goes over.
    pub(super) rows: u64,
    /// Where the saved set is in the lineage.
    pub(super) saved_at: usize,
    /// The places in the lineage of the sets that keep values beside their states.
    pub(super) valued: Vec<usize>,
    /// The places in the lineage of the operands of the saved allocation; none for a
    /// candidate.
    pub(super) operand_at: Vec<usize>,
    /// The issued-batch sets of the lineage.
    pub(super) judged_sets: Vec<JudgedSet<'a>>,
    /// A block of states of every set of the lineage, in its order.
    pub(super) codes: Vec<Vec<u8>>,
    /// A block of values of every valued set, in the order of `valued`.
    pub(super) values: Vec<Vec<u8>>,
}

impl SaveBlocks<'_> {
    /// Loads the blocks of the rows from `first`; returns how many rows they hold.
    pub(super) fn load(&mut self, first: u64) -> Result<usize, L2dError> {
        let mut rows_in = 0;
        for (set, block) in self.lineage.iter().zip(self.codes.iter_mut()) {
            rows_in = set.states.read_block(first, block)?;
        }
        for (at, block) in self.valued.iter().zip(self.values.iter_mut()) {
            self.lineage[*at]
                .scores
                .as_ref()
                .expect("a valued set has values")
                .read_block(first, block)?;
        }
        Ok(rows_in)
    }

    /// The state blocks of the operands of the saved allocation, in its order.
    pub(super) fn operand_codes(&self) -> Vec<&[u8]> {
        self.operand_at
            .iter()
            .map(|at| self.codes[*at].as_slice())
            .collect()
    }

    /// Whether row `at` of the blocks is retained; `operand_codes` are
    /// [`SaveBlocks::operand_codes`].
    pub(super) fn retained(&self, operand_codes: &[&[u8]], at: usize) -> bool {
        retained_at(self.set, operand_codes, &self.codes[self.saved_at], at)
    }
}

/// What the first pass of a save counted of the retained originals; the passes that
/// write them must find the same.
pub(super) struct SaveCounts {
    /// A bit per archive entry: whether a retained original is in it.
    pub(super) named_entries: Vec<u8>,
    /// The retained originals.
    pub(super) retained: u64,
    /// Their occurrences.
    pub(super) retained_occurrences: u64,
    /// The judged records of every issued-batch set, in the order of
    /// [`SaveBlocks::judged_sets`].
    pub(super) judged: Vec<u64>,
    /// The bytes of their details.
    pub(super) judged_bytes: u64,
    /// The judged records of all of them.
    pub(super) judged_total: u64,
    /// The archive entries the retained originals are in.
    pub(super) entry_count: u64,
}

impl SaveCounts {
    /// One pass over `blocks` to count what is retained, which entries it names and
    /// what the issued-batch sets judged of it; `run` takes the rows of the relation.
    ///
    /// # Errors
    ///
    /// A refusal when an issued-batch set judged more than a run issues or more
    /// originals are retained than a receipt retains.
    pub(super) fn count(
        worker: &Worker<'_>,
        blocks: &mut SaveBlocks<'_>,
        run: &mut RowBlock,
    ) -> Result<Self, Fault> {
        let set = blocks.set;
        let snapshot = &set.snapshot;
        let entries = snapshot.summary.entries.len() as u64;
        let mut named_entries = vec![0u8; entries.div_ceil(8) as usize];
        let (mut retained, mut retained_occurrences) = (0u64, 0u64);
        // The judged records of every issued-batch set and the bytes of their details.
        let mut judged = vec![0u64; blocks.judged_sets.len()];
        let mut judged_bytes = 0u64;
        let mut first = 0;
        let (mut run_start, mut run_end) = (0u64, 0u64);
        while first < blocks.rows {
            worker.check_cancel()?;
            let in_block = blocks.load(first)?;
            let operand_codes = blocks.operand_codes();
            for at in 0..in_block {
                if !blocks.retained(&operand_codes, at) {
                    continue;
                }
                let row = first + at as u64;
                if !(run_start..run_end).contains(&row) {
                    run_start = row;
                    run_end = row + snapshot.scope.rows(row, true, run)?;
                }
                retained += 1;
                retained_occurrences += run.occurrences(row);
                let position = run.position(row);
                let entry = l2d_core::ArchivePosition::unpack(position).entry as usize;
                if let Some(byte) = named_entries.get_mut(entry / 8) {
                    *byte |= 1 << (entry % 8);
                }
                for (count, judged_set) in judged.iter_mut().zip(&blocks.judged_sets) {
                    let value = judged_set
                        .value_at
                        .map_or(f32::NAN, |value_at| score_in(&blocks.values[value_at], at));
                    if let Some(detail) = judged_set.source.detail(position, value) {
                        if detail.len() > MAX_JUDGED_LINE_BYTES - 64 {
                            return Err(Fault::runtime(
                                "the judgments of one record are longer than a receipt line",
                            ));
                        }
                        *count += 1;
                        judged_bytes += detail.len() as u64;
                    }
                }
            }
            first += BLOCK_ROWS;
        }
        if judged.iter().any(|count| *count > MAX_JUDGED) {
            return Err(Fault::refused(format!(
                "an issued-batch set judged more than {MAX_JUDGED} of the retained originals, \
                 more than a run issues; nothing was saved"
            )));
        }
        let judged_total: u64 = judged.iter().sum();
        if retained > MAX_ORIGINALS {
            return Err(Fault::refused(format!(
                "the saved set retains {retained} originals, and a receipt retains at most \
                 {MAX_ORIGINALS}; reduce it further and save the reduction"
            )));
        }
        let entry_count: u64 = named_entries
            .iter()
            .map(|byte| u64::from(byte.count_ones()))
            .sum();
        Ok(Self {
            named_entries,
            retained,
            retained_occurrences,
            judged,
            judged_bytes,
            judged_total,
            entry_count,
        })
    }
}
