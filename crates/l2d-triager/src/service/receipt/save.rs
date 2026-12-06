//! Saving a set as a receipt: what it holds, asked for first, and the originals it
//! retains, counted ([`super::SaveCounts`]) through the blocks of every pass
//! ([`super::SaveBlocks`]).

use std::fs;
use std::sync::Arc;

use l2d_core::L2dError;

use super::super::membership::States;
use super::super::ops::{ARTIFACT_FIXED_BYTES, Done, Worker};
use super::super::state::Set;
use super::super::tables::{Scores, require_disk};
use super::super::wire::Fault;
use super::{
    IO_BYTES, Job, JudgedSet, JudgedSource, MAX_ENTRY_LINE_BYTES, MAX_JUDGED_LINE_BYTES,
    MAX_ROW_BYTES, PARSE_FACTOR, SaveBlocks, SaveCounts, io,
};
use crate::scope::RowBlock;

// --- Saving ----------------------------------------------------------------------------

pub(crate) struct SaveTask {
    pub set: Arc<Set>,
    /// Every set after what it was made from, the saved one among them.
    pub lineage: Vec<Arc<Set>>,
    /// The sets the request named beside the saved one, by name and handle.
    pub named: Vec<(String, String)>,
    pub parent_receipt: Option<String>,
}

/// Saves the set of `task` as a receipt in the host's receipt directory.
pub(crate) fn save(worker: &mut Worker<'_>, task: &SaveTask) -> Result<Done, Fault> {
    let mut job = Job::start(worker, task);
    let config = job.config();
    let root = config.receipts.clone().ok_or_else(|| {
        Fault::new(
            "receipts_not_configured",
            "the host configured no receipt directory",
        )
    })?;
    let set = &task.set;
    let snapshot = &set.snapshot;
    let rows = snapshot.scope.originals();
    let lineage = &task.lineage;
    let saved_at = lineage
        .iter()
        .position(|known| Arc::ptr_eq(known, set))
        .ok_or_else(|| Fault::runtime("the saved set is not in its own lineage"))?;
    let valued: Vec<usize> = (0..lineage.len())
        .filter(|at| lineage[*at].scores.is_some())
        .collect();
    // The operands of an allocation, by their place in the lineage.
    let operand_at: Vec<usize> = set.allocation.as_ref().map_or_else(Vec::new, |allocation| {
        allocation
            .operands
            .iter()
            .map(|operand| {
                lineage
                    .iter()
                    .position(|known| Arc::ptr_eq(known, operand))
                    .expect("an operand of the allocation is in the lineage")
            })
            .collect()
    });
    // The issued-batch sets, whose judgments the receipt keeps beside their states:
    // their place in the lineage, where the judgments come from and where their values
    // are among the blocks.
    let judged_sets: Vec<JudgedSet<'_>> = lineage
        .iter()
        .enumerate()
        .filter_map(|(at, set)| {
            JudgedSource::of(set).map(|source| JudgedSet {
                at,
                source,
                value_at: valued.iter().position(|valued| *valued == at),
            })
        })
        .collect();
    // Everything the save holds, asked for before any of it is allocated.
    let entries = snapshot.summary.entries.len() as u64;
    let header_estimate: u64 = 64 * 1024
        + lineage
            .iter()
            .map(|set| set.producer.held_bytes() + 2 * set.result.len() as u64 + 8 * 1024)
            .sum::<u64>();
    let fixed = (lineage.len() as u64 + 1) * States::BLOCK_BYTES as u64
        + valued.len() as u64 * Scores::BLOCK_BYTES as u64
        + RowBlock::BYTES
        + IO_BYTES
        + 2 * MAX_ROW_BYTES as u64
        + entries.div_ceil(8)
        + PARSE_FACTOR * header_estimate
        // The detail of one judged record as it is made and written.
        + if judged_sets.is_empty() { 0 } else { PARSE_FACTOR * MAX_JUDGED_LINE_BYTES as u64 }
        + ARTIFACT_FIXED_BYTES;
    job.worker.budget.hold(job.worker.base);
    job.worker.budget.require_whole(
        fixed,
        "saving a receipt: a block of every retained set, the header and the buffer the \
         receipt is written through,",
    )?;
    job.worker
        .budget
        .hold(job.worker.base.saturating_add(fixed));

    // The blocks of every pass: every set of the lineage, the values of the sets that
    // keep them, and a run of rows of the relation.
    let mut blocks = SaveBlocks {
        codes: lineage
            .iter()
            .map(|_| vec![0u8; States::BLOCK_BYTES])
            .collect(),
        values: valued
            .iter()
            .map(|_| vec![0u8; Scores::BLOCK_BYTES])
            .collect(),
        set,
        lineage,
        rows,
        saved_at,
        valued,
        operand_at,
        judged_sets,
    };
    let mut run = RowBlock::new();
    // One pass to count what is retained and which entries it names.
    let counts = SaveCounts::count(job.worker, &mut blocks, &mut run)?;
    fs::create_dir_all(&root).map_err(|error| io("preparing the directory of", &error))?;
    let needed = counts.retained * MAX_ROW_BYTES as u64
        + counts.entry_count * MAX_ENTRY_LINE_BYTES as u64
        + counts.judged_bytes
        + counts.judged_total * 64
        + header_estimate;
    match require_disk(&root, needed, config.free_disk_bytes, "writing a receipt") {
        Ok(()) => {}
        // The figures without the directory: where the host keeps receipts is its own.
        Err(L2dError::Refused { .. }) => {
            return Err(Fault::refused(format!(
                "writing a receipt of {} originals needs at most {needed} bytes in the \
                 receipt directory, and its disk has less free; nothing was saved",
                counts.retained
            )));
        }
        Err(error) => return Err(error.into()),
    }

    blocks.publish_receipt(&mut job, root, counts)
}
