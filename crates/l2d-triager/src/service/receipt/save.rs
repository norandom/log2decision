//! Saving a set as a receipt: what it holds, asked for first, and the originals it
//! retains, counted.

use std::fs;
use std::sync::Arc;
use std::time::Instant;

use l2d_core::L2dError;

use super::super::membership::States;
use super::super::ops::{ARTIFACT_FIXED_BYTES, Done, Worker};
use super::super::state::Set;
use super::super::tables::{BLOCK_ROWS, Scores, require_disk, score_in};
use super::super::wire::Fault;
use super::{
    IO_BYTES, JudgedSource, MAX_ENTRY_LINE_BYTES, MAX_JUDGED, MAX_JUDGED_LINE_BYTES, MAX_ORIGINALS,
    MAX_ROW_BYTES, PARSE_FACTOR, io, retained_at, save_publish,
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
    let started = Instant::now();
    let shared = worker.shared;
    let config = &shared.config;
    let root = config.receipts.clone().ok_or_else(|| {
        Fault::new(
            "receipts_not_configured",
            "the host configured no receipt directory",
        )
    })?;
    let set = &task.set;
    let snapshot = set.snapshot.clone();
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
    let judged_sets: Vec<(usize, JudgedSource<'_>, Option<usize>)> = lineage
        .iter()
        .enumerate()
        .filter_map(|(at, set)| {
            JudgedSource::of(set)
                .map(|source| (at, source, valued.iter().position(|valued| *valued == at)))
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
    worker.budget.hold(worker.base);
    worker.budget.require_whole(
        fixed,
        "saving a receipt: a block of every retained set, the header and the buffer the \
         receipt is written through,",
    )?;
    worker.budget.hold(worker.base.saturating_add(fixed));

    // The blocks of every pass: every set of the lineage, the values of the sets that
    // keep them, and a run of rows of the relation.
    let mut codes: Vec<Vec<u8>> = lineage
        .iter()
        .map(|_| vec![0u8; States::BLOCK_BYTES])
        .collect();
    let mut values: Vec<Vec<u8>> = valued
        .iter()
        .map(|_| vec![0u8; Scores::BLOCK_BYTES])
        .collect();
    let mut run = RowBlock::new();
    let load = |first: u64,
                codes: &mut Vec<Vec<u8>>,
                values: &mut Vec<Vec<u8>>|
     -> Result<usize, L2dError> {
        let mut rows_in = 0;
        for (set, block) in lineage.iter().zip(codes.iter_mut()) {
            rows_in = set.states.read_block(first, block)?;
        }
        for (at, block) in valued.iter().zip(values.iter_mut()) {
            lineage[*at]
                .scores
                .as_ref()
                .expect("a valued set has values")
                .read_block(first, block)?;
        }
        Ok(rows_in)
    };
    // One pass to count what is retained and which entries it names.
    let mut named_entries = vec![0u8; entries.div_ceil(8) as usize];
    let (mut retained, mut retained_occurrences) = (0u64, 0u64);
    // The judged records of every issued-batch set and the bytes of their details.
    let mut judged = vec![0u64; judged_sets.len()];
    let mut judged_bytes = 0u64;
    let mut first = 0;
    let (mut run_start, mut run_end) = (0u64, 0u64);
    while first < rows {
        worker.check_cancel()?;
        let in_block = load(first, &mut codes, &mut values)?;
        let operand_codes: Vec<&[u8]> = operand_at.iter().map(|at| codes[*at].as_slice()).collect();
        for at in 0..in_block {
            if !retained_at(set, &operand_codes, &codes[saved_at], at) {
                continue;
            }
            let row = first + at as u64;
            if !(run_start..run_end).contains(&row) {
                run_start = row;
                run_end = row + snapshot.scope.rows(row, true, &mut run)?;
            }
            retained += 1;
            retained_occurrences += run.occurrences(row);
            let position = run.position(row);
            let entry = l2d_core::ArchivePosition::unpack(position).entry as usize;
            if let Some(byte) = named_entries.get_mut(entry / 8) {
                *byte |= 1 << (entry % 8);
            }
            for (count, (_, source, value_at)) in judged.iter_mut().zip(&judged_sets) {
                let value = value_at.map_or(f32::NAN, |value_at| score_in(&values[value_at], at));
                if let Some(detail) = source.detail(position, value) {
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
    fs::create_dir_all(&root).map_err(|error| io("preparing the directory of", &error))?;
    let needed = retained * MAX_ROW_BYTES as u64
        + entry_count * MAX_ENTRY_LINE_BYTES as u64
        + judged_bytes
        + judged_total * 64
        + header_estimate;
    match require_disk(&root, needed, config.free_disk_bytes, "writing a receipt") {
        Ok(()) => {}
        // The figures without the directory: where the host keeps receipts is its own.
        Err(L2dError::Refused { .. }) => {
            return Err(Fault::refused(format!(
                "writing a receipt of {retained} originals needs at most {needed} bytes in the \
                 receipt directory, and its disk has less free; nothing was saved"
            )));
        }
        Err(error) => return Err(error.into()),
    }

    save_publish(
        worker,
        task,
        started,
        shared,
        config,
        root,
        set,
        snapshot,
        rows,
        lineage,
        saved_at,
        &valued,
        operand_at,
        judged_sets,
        codes,
        values,
        load,
        named_entries,
        retained,
        retained_occurrences,
        judged,
        judged_bytes,
        judged_total,
        entry_count,
    )
}
