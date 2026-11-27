//! A pass over the relation: the candidates of a pool and their keys, the filler that
//! takes them into slots, and the blocks it reads.

use std::collections::BinaryHeap;

use l2d_core::L2dError;

use super::super::membership::{State, States, code_in};
use super::super::state::Snapshot;
use super::super::tables::Scores;
use super::{AllocateTask, MAX_KEYS, OrderKey, Slot};
use crate::scope::RowBlock;

/// A candidate of a pool: its sort keys, the smaller the better, and its row. The
/// greatest is the worst, so that a heap of the best keeps the worst on top.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(super) struct Candidate {
    pub(super) keys: [u64; MAX_KEYS],
    pub(super) row: u64,
}

const CANDIDATE_BYTES: u64 = std::mem::size_of::<Candidate>() as u64;

/// A score as a key that sorts the highest score first and no score last.
pub(super) fn score_key(score: f32) -> u64 {
    if !score.is_finite() {
        return u64::MAX;
    }
    let bits = score.to_bits();
    // The order of `f32::total_cmp`, as an unsigned number.
    let ordered = if bits & 0x8000_0000 != 0 {
        !bits
    } else {
        bits | 0x8000_0000
    };
    u64::from(u32::MAX - ordered)
}

/// The record handle of `position`, written into `out` without an allocation.
pub(crate) fn record_id_into(position: u64, out: &mut [u8; 18]) -> &str {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    out[0] = b'r';
    out[1] = b'-';
    for at in 0..16 {
        out[2 + at] = HEX[((position >> (60 - 4 * at)) & 0xf) as usize];
    }
    std::str::from_utf8(out).expect("ASCII")
}

/// What fills the pools: the candidates of the pool being filled, the slots of the
/// whole budget and the rows taken so far. [`Filler::share`] is what it holds at
/// most, asked for before it is made.
pub(super) struct Filler {
    heap: BinaryHeap<Candidate>,
    slots: Vec<Slot>,
    taken: Vec<u64>,
    limit: u64,
}

impl Filler {
    /// What a filler for a budget of `total` slots whose widest pool has `widest`
    /// takes at most: the candidates of one pool, the slots, the rows taken, and the
    /// slots by row that [`Filler::finish`] makes.
    pub(super) fn share(total: u64, widest: u64) -> u64 {
        widest
            .saturating_mul(CANDIDATE_BYTES)
            .saturating_add(total.saturating_mul(
                (std::mem::size_of::<Slot>()
                    + std::mem::size_of::<u64>()
                    + std::mem::size_of::<(u64, u32)>()) as u64,
            ))
    }

    pub(super) fn new(total: u64, widest: u64) -> Self {
        Self {
            heap: BinaryHeap::with_capacity(widest as usize),
            slots: Vec::with_capacity(total as usize),
            taken: Vec::with_capacity(total as usize),
            limit: 0,
        }
    }

    pub(super) fn begin(&mut self, limit: u64) {
        self.heap.clear();
        self.limit = limit;
    }

    pub(super) fn is_taken(&self, row: u64) -> bool {
        self.taken.binary_search(&row).is_ok()
    }

    pub(super) fn offer(&mut self, candidate: Candidate) {
        if (self.heap.len() as u64) < self.limit {
            self.heap.push(candidate);
        } else if self.heap.peek().is_some_and(|worst| candidate < *worst) {
            self.heap.pop();
            self.heap.push(candidate);
        }
    }

    /// The best of the pool take its slots, best first; the heap's room is kept for
    /// the next pool.
    pub(super) fn end(&mut self, pool: u32) {
        let chosen = std::mem::take(&mut self.heap).into_sorted_vec();
        for (rank, candidate) in chosen.iter().enumerate() {
            self.slots.push(Slot {
                row: candidate.row,
                pool,
                rank: rank as u32 + 1,
                outside_candidate: false,
            });
            self.taken.push(candidate.row);
        }
        self.taken.sort_unstable();
        self.heap = BinaryHeap::from(chosen);
        self.heap.clear();
    }

    /// The slots in the order of the work set, and by row.
    pub(super) fn finish(self) -> (Vec<Slot>, Vec<(u64, u32)>) {
        let Filler {
            heap, slots, taken, ..
        } = self;
        drop(heap);
        drop(taken);
        let mut by_row: Vec<(u64, u32)> = Vec::with_capacity(slots.len());
        by_row.extend(
            slots
                .iter()
                .enumerate()
                .map(|(index, slot)| (slot.row, index as u32)),
        );
        by_row.sort_unstable();
        (slots, by_row)
    }
}

/// The keys of `row` under `order`.
pub(super) fn keys_of(
    order: &[OrderKey],
    seed: Option<u64>,
    position: u64,
    scores: &[f32],
) -> [u64; MAX_KEYS] {
    let mut keys = [0u64; MAX_KEYS];
    for (at, key) in order.iter().enumerate() {
        keys[at] = match key {
            OrderKey::ScoreDesc(index) => score_key(scores[*index]),
            OrderKey::SeededHash => {
                let mut id = [0u8; 18];
                l2d_decide::policy::audit_key(record_id_into(position, &mut id), seed.unwrap_or(0))
            }
            OrderKey::RecordIdAscending => position,
        };
    }
    keys
}

/// The blocks a pass over the relation reads at a time.
pub(super) struct Blocks {
    pub(super) within: Vec<u8>,
    codes: Vec<Vec<u8>>,
    pub(super) values: Vec<Vec<u8>>,
    run: RowBlock,
    run_start: u64,
    run_end: u64,
}

impl Blocks {
    pub(super) fn bytes(sets: usize, scores: usize) -> u64 {
        (sets as u64 + 1) * States::BLOCK_BYTES as u64
            + scores as u64 * Scores::BLOCK_BYTES as u64
            + RowBlock::BYTES
            + (sets + scores) as u64 * std::mem::size_of::<Vec<u8>>() as u64
    }

    pub(super) fn new(sets: usize, scores: usize) -> Self {
        Self {
            within: vec![0u8; States::BLOCK_BYTES],
            codes: (0..sets).map(|_| vec![0u8; States::BLOCK_BYTES]).collect(),
            values: (0..scores)
                .map(|_| vec![0u8; Scores::BLOCK_BYTES])
                .collect(),
            run: RowBlock::new(),
            run_start: 0,
            run_end: 0,
        }
    }

    pub(super) fn load(&mut self, task: &AllocateTask, first: u64) -> Result<usize, L2dError> {
        let rows = task.scope.read_block(first, &mut self.within)?;
        for ((_, set), codes) in task.sets.iter().zip(&mut self.codes) {
            set.states.read_block(first, codes)?;
        }
        for (set, values) in task.scores.iter().zip(&mut self.values) {
            if let Some(scores) = &set.scores {
                scores.read_block(first, values)?;
            }
        }
        Ok(rows)
    }

    /// The record ID and the occurrences of `row`.
    pub(super) fn row(&mut self, snapshot: &Snapshot, row: u64) -> Result<(u64, u64), L2dError> {
        if !(self.run_start..self.run_end).contains(&row) {
            let rows = snapshot.scope.rows(row, true, &mut self.run)?;
            self.run_start = row;
            self.run_end = row + rows;
        }
        Ok((self.run.position(row), self.run.occurrences(row)))
    }

    pub(super) fn state(&self, at: usize) -> impl Fn(usize) -> State + '_ {
        move |index| State::of(code_in(&self.codes[index], at))
    }
}
