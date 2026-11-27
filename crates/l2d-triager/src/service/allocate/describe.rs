//! What an allocation holds and states: its bytes, the slot of a row, the explanation
//! of a record and its description.

use l2d_core::L2dError;
use serde_json::{Value, json};

use super::super::membership::State;
use super::{ALLOCATION_RULE, Allocation, OrderKey, PoolOutcome, Slot};

impl Allocation {
    /// What the allocation keeps in memory beside the final set's states.
    pub fn held_bytes(&self) -> u64 {
        (self.slots.capacity() * std::mem::size_of::<Slot>()
            + self.by_row.capacity() * std::mem::size_of::<(u64, u32)>()
            + self.names.iter().map(String::capacity).sum::<usize>()
            + self
                .pools
                .iter()
                .map(|pool| pool.name.capacity() + 256)
                .sum::<usize>()
            + self.outcomes.capacity() * std::mem::size_of::<PoolOutcome>()) as u64
            + 16 * self.spec.to_string().len() as u64
            + 64 * 64
    }

    /// The slot that holds `row`, if any.
    pub fn slot_of(&self, row: u64) -> Option<(usize, &Slot)> {
        let at = self.by_row.binary_search_by_key(&row, |(of, _)| *of).ok()?;
        let index = self.by_row[at].1 as usize;
        Some((index, &self.slots[index]))
    }

    /// Why `row` has a slot or none: the pool, the slot and the order, or the pools
    /// whose population held it and were full.
    pub fn explain(&self, row: u64) -> Result<Value, L2dError> {
        if let Some((index, slot)) = self.slot_of(row) {
            let pool = &self.pools[slot.pool as usize];
            let order: Vec<Value> = pool.order.iter().map(|key| key_name(*key)).collect();
            let mut reason = format!(
                "fills slot {} of the work set: rank {} of the pool `{}` by {}",
                index + 1,
                slot.rank,
                pool.name,
                order
                    .iter()
                    .map(|key| key.as_str().unwrap_or("score_desc").to_string())
                    .collect::<Vec<_>>()
                    .join(", ")
            );
            if slot.outside_candidate {
                reason.push_str(
                    "; drawn from the pool's population outside the candidate expression",
                );
            }
            return Ok(json!({
                "allocation": pool.name,
                "slot": index + 1,
                "pool_rank": slot.rank,
                "outside_candidate": slot.outside_candidate,
                "seed": pool.seed,
                "reason": reason,
            }));
        }
        let code = |index: usize| -> State {
            self.operands[index]
                .states
                .code(row)
                .map(State::of)
                .unwrap_or(State::Unknown)
        };
        let candidate = self.expr.eval(&code);
        let full: Vec<&str> = self
            .pools
            .iter()
            .filter(|pool| pool.from.eval(&code) == State::In)
            .map(|pool| pool.name.as_str())
            .collect();
        let (deferred, reason) = match (full.is_empty(), candidate) {
            (false, _) => (
                true,
                format!(
                    "deferred: every pool whose population holds it was full ({}); its slots \
                     went to originals before it in the pool's order",
                    full.iter()
                        .map(|name| format!("`{name}`"))
                        .collect::<Vec<_>>()
                        .join(", ")
                ),
            ),
            (true, State::In) => (
                true,
                "deferred: in the candidate expression and in no pool's population".to_string(),
            ),
            (true, State::Unknown) => (
                false,
                "not eligible: the candidate expression is not evaluated for it and no pool's \
                 population holds it"
                    .to_string(),
            ),
            (true, State::Out) => (
                false,
                "not eligible: outside the candidate expression and every pool's population"
                    .to_string(),
            ),
        };
        Ok(json!({
            "allocation": Value::Null,
            "deferred": deferred,
            "eligible_for": full,
            "candidate": candidate.name(),
            "reason": reason,
        }))
    }

    /// The allocation block of a result or a receipt: the budget, the pools and the
    /// counts in both units.
    pub fn describe(&self) -> Value {
        let selected = self.slots.len() as u64;
        let outside: u64 = self
            .outcomes
            .iter()
            .map(|pool| pool.outside_candidate)
            .sum();
        json!({
            "rule": ALLOCATION_RULE,
            "audit_key": "l2d_decide::policy::audit_key: FNV-1a 64-bit over the record handle, \
                          offset basis XOR seed, the handle breaks a tie",
            "duplicate_rule": "first_pool_wins",
            "shortfall": "leave_unfilled",
            "capacity": self.total,
            "selected": selected,
            "unused": self.total - selected,
            "pools": self.outcomes.iter().zip(&self.pools).map(|(outcome, pool)| json!({
                "name": outcome.name,
                "limit": outcome.limit,
                "selected": outcome.selected,
                "unused": outcome.limit - outcome.selected,
                "order": pool.order.iter().map(|key| key_name(*key)).collect::<Vec<_>>(),
                "seed": pool.seed,
                "eligible": {"distinct_originals": outcome.eligible.0,
                             "occurrences": outcome.eligible.1},
                "taken_by_other_pools": outcome.taken_elsewhere,
                "deferred": {"distinct_originals": outcome.deferred.0,
                             "occurrences": outcome.deferred.1},
                "outside_candidate": outcome.outside_candidate,
            })).collect::<Vec<_>>(),
            "candidate": {
                "distinct_originals": self.candidate.0,
                "occurrences": self.candidate.1,
                "not_evaluated": {"distinct_originals": self.candidate_unknown.0,
                                  "occurrences": self.candidate_unknown.1},
            },
            "deferred": {"distinct_originals": self.deferred.0, "occurrences": self.deferred.1},
            "outside_candidate": {
                "distinct_originals": outside,
                "reason": "drawn by a pool whose population reaches beyond the candidate \
                           expression",
            },
        })
    }
}

/// An order key as a request and a result state it; a score key names its set by
/// position in the allocation's score sets, which the canonical form replaces.
pub(super) fn key_name(key: OrderKey) -> Value {
    match key {
        OrderKey::ScoreDesc(_) => json!("score_desc"),
        OrderKey::SeededHash => json!("seeded_hash"),
        OrderKey::RecordIdAscending => json!("record_id_ascending"),
    }
}
