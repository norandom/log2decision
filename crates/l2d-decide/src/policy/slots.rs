//! The allocation of review slots: the priority of a route, the seeded FNV-1a key of
//! the audit, and `allocate`, which orders the decisions by priority, actionable ratio
//! and ID (the tie-break), then fills the unsupported reservation, the unknown/conflict
//! reservation, the general pool and the low-priority audit in that order.

use super::{Allocated, Allocation, PolicyDecision, Queue, Reason, TriagePolicy, count};

fn priority(reason: Reason) -> u8 {
    match reason {
        Reason::HighCorroborated => 0,
        Reason::Disagreement => 1,
        Reason::Unsupported => 2,
        Reason::Uncertain => 3,
        Reason::LowCorroborated => 4,
    }
}

/// The seeded FNV-1a key the low-priority audit is ordered by: 64-bit, the offset
/// basis XOR `seed`, over the bytes of `id`; the ID breaks a tie. A reproducible
/// sample, not a cryptographic or statistical randomness claim. The triager's
/// `seeded_hash` pool order is this key over the record handle.
pub fn audit_key(id: &str, seed: u64) -> u64 {
    id.as_bytes()
        .iter()
        .fold(0xcbf29ce484222325 ^ seed, |h, b| {
            (h ^ u64::from(*b)).wrapping_mul(0x100000001b3)
        })
}

pub(super) fn allocate(rows: &mut [PolicyDecision], policy: &TriagePolicy) -> Allocated {
    let mut order: Vec<usize> = (0..rows.len()).collect();
    order.sort_by(|a, b| {
        priority(rows[*a].reason)
            .cmp(&priority(rows[*b].reason))
            .then_with(|| {
                rows[*b]
                    .score
                    .actionable_ratio
                    .unwrap_or(-1.0)
                    .total_cmp(&rows[*a].score.actionable_ratio.unwrap_or(-1.0))
            })
            .then_with(|| rows[*a].input.id.cmp(&rows[*b].input.id))
    });
    let mut unsupported = 0;
    if let Some(slots) = policy.unsupported_slots {
        for &i in &order {
            if unsupported < slots && rows[i].reason == Reason::Unsupported {
                rows[i].allocation = Some(Allocation::Unsupported);
                unsupported += 1;
            }
        }
    }
    let mut unknown = 0;
    for &i in &order {
        // With a separate unsupported reservation these slots are for disagreements.
        let eligible = match policy.unsupported_slots {
            None => matches!(rows[i].reason, Reason::Unsupported | Reason::Disagreement),
            Some(_) => rows[i].reason == Reason::Disagreement,
        };
        if unknown < policy.unknown_slots && eligible {
            rows[i].allocation = Some(Allocation::UnknownConflict);
            unknown += 1;
        }
    }
    let general_capacity = policy.review_budget
        - policy.unknown_slots
        - policy.audit_slots
        - policy.unsupported_slots.unwrap_or(0);
    let mut general = 0;
    for &i in &order {
        if general < general_capacity
            && rows[i].allocation.is_none()
            && rows[i].queue != Queue::LowPriority
        {
            rows[i].allocation = Some(Allocation::General);
            general += 1;
        }
    }
    order.sort_by_key(|&i| {
        (
            audit_key(&rows[i].input.id, policy.audit_seed),
            &rows[i].input.id,
        )
    });
    let mut audit = 0;
    for i in order {
        if audit < policy.audit_slots && rows[i].queue == Queue::LowPriority {
            rows[i].allocation = Some(Allocation::LowPriorityAudit);
            audit += 1;
        }
    }
    Allocated {
        unsupported: policy.unsupported_slots.map(|n| count(n, unsupported)),
        unknown: count(policy.unknown_slots, unknown),
        general: count(general_capacity, general),
        audit: count(policy.audit_slots, audit),
        deferred: rows.len() - unsupported - unknown - general - audit,
    }
}
