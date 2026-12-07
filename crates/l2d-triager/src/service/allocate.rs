//! One review budget allocated once (`triager_compose` with `mode=allocate`,
//! requirements 3.1 and 3.2; interface.md, "The final call identifies the three
//! populations explicitly").
//!
//! A request names a candidate expression and a budget of named pools. Each pool has
//! a population (`from`, an expression over the same named sets, which may reach
//! beyond the candidate expression), a limit and an order. The pools are filled in
//! the order they are stated; an original that an earlier pool took is not taken
//! again (`first_pool_wins`), and a pool whose population runs short leaves its slots
//! unused (`leave_unfilled`). These are the semantics of the parent policy's rule
//! `reserved-no-reassignment-general-priority-fnv1a-audit` over named pools instead
//! of fixed routes: reserved pools first, no reassignment, no silent spill-over, and
//! the audit sample ordered by the policy's own seeded FNV-1a key
//! ([`l2d_decide::policy::audit_key`]) over the record handle with the handle as the
//! tie-breaker. The rule this allocation states is [`ALLOCATION_RULE`].
//!
//! The result is a final work set: its members are the selected originals in the
//! order of the work set (pool by pool, each in its order), and it keeps why each
//! slot was filled. A deferred original, one in the candidate expression or in a
//! pool's population that no slot took, is explained when it is inspected: the pools
//! whose population held it were full.
//!
//! # Memory
//!
//! The allocation asks the budget before it reads: a block of every operand, of the
//! parent, of the final set and of every score table it orders by; a run of rows of
//! the relation; the candidates of the widest pool; the slots of the whole budget
//! twice (in the order of the work set and by row); the result. The final set keeps
//! its states (in memory or on disk, as every set) and the slots.

use std::sync::Arc;

use serde_json::Value;

use super::membership::Expr;
use super::state::{Population, Set, Snapshot};

mod budget;
mod candidates;
mod describe;
mod fill;
mod rules;

use candidates::{Blocks, Candidate, Filler, keys_of};
use describe::key_name;

pub(crate) use budget::{canonical, describe_request, keeps_scores, parse_budget};
pub(crate) use candidates::record_id_into;
pub(crate) use fill::{allocate, final_result};
pub(crate) use rules::{Refusal, Resolve, ScoreKey, read_budget};

/// The rule an allocation states: named pools filled in their order, an original
/// taken once, unused slots left unused, the seeded audit key of the parent policy.
pub(crate) const ALLOCATION_RULE: &str =
    "named-pools-first-pool-wins-leave-unfilled-fnv1a-audit-v1";
/// The most review slots of one budget, and the most pools.
pub(crate) const MAX_SLOTS: u64 = 10_000;
pub(crate) const MAX_POOLS: usize = 8;
/// The most order keys of one pool.
const MAX_KEYS: usize = 3;

/// One key of a pool's order. Every order ends with the record ID, so it is total.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum OrderKey {
    /// The score of a score set, highest first, an original without one last; the
    /// index is into the allocation's score sets.
    ScoreDesc(usize),
    /// The policy's seeded FNV-1a key over the record handle, lowest first.
    SeededHash,
    RecordIdAscending,
}

/// A pool as a request states it, resolved.
#[derive(Debug, Clone)]
pub(crate) struct Pool {
    pub name: String,
    pub limit: u64,
    pub from: Expr,
    pub order: Vec<OrderKey>,
    pub seed: Option<u64>,
}

/// An allocation request with every handle resolved before it was scheduled.
pub(crate) struct AllocateTask {
    pub snapshot: Arc<Snapshot>,
    pub scope: Population,
    /// The named sets, in the order the expressions index them.
    pub sets: Vec<(String, Arc<Set>)>,
    pub expr: Expr,
    pub total: u64,
    pub pools: Vec<Pool>,
    /// The sets whose scores a `score_desc` key reads.
    pub scores: Vec<Arc<Set>>,
}

/// One filled slot of a final work set.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Slot {
    pub row: u64,
    pub pool: u32,
    /// 1-based within its pool.
    pub rank: u32,
    /// Drawn from a pool's population outside the candidate expression.
    pub outside_candidate: bool,
}

/// What one pool did.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct PoolOutcome {
    pub name: String,
    pub limit: u64,
    pub selected: u64,
    /// Its population within the parent: distinct originals and occurrences.
    pub eligible: (u64, u64),
    /// Of its population, what another pool took.
    pub taken_elsewhere: u64,
    /// Of its population, what no slot took.
    pub deferred: (u64, u64),
    pub outside_candidate: u64,
}

/// A final work set's allocation: the request, the slots and the counts.
pub(crate) struct Allocation {
    /// The canonical request, every name replaced by its handle.
    pub spec: Value,
    pub total: u64,
    pub names: Vec<String>,
    pub operands: Vec<Arc<Set>>,
    pub expr: Expr,
    pub pools: Vec<Pool>,
    pub outcomes: Vec<PoolOutcome>,
    /// In the order of the work set.
    pub slots: Vec<Slot>,
    /// Row and index into `slots`, by row.
    pub by_row: Vec<(u64, u32)>,
    /// The candidate expression within the parent: in, and not evaluated.
    pub candidate: (u64, u64),
    pub candidate_unknown: (u64, u64),
    /// In the candidate expression or a pool's population, and in no slot.
    pub deferred: (u64, u64),
}

#[cfg(test)]
mod tests;
