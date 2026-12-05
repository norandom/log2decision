//! The digest writer, the memory a dataset holds, the score and audit orders of
//! records, and the allocation of a final work set from its parent view.

use std::cmp::Ordering;
use std::io::{self, Write};
use std::mem::size_of;

use super::{Budget, Dataset, Member, Occurrence, Pool, Recommendation, Record, View};
use sha2::{Digest, Sha256};

pub(super) struct HashWriter(pub(super) Sha256);
impl Write for HashWriter {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        self.0.update(bytes);
        Ok(bytes.len())
    }
    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

pub(super) fn dataset_bytes(data: &Dataset) -> u64 {
    let mut bytes = data.title.capacity()
        + data.provenance.capacity()
        + data.source_revision.capacity()
        + data.records.capacity() * size_of::<Record>();
    for record in &data.records {
        bytes += record.id.capacity()
            + record.text.capacity()
            + record.reason.capacity()
            + record.occurrences.capacity() * size_of::<Occurrence>();
        for group in &record.occurrences {
            bytes += group.host.as_ref().map_or(0, String::capacity)
                + group.time.as_ref().map_or(0, String::capacity);
        }
    }
    bytes as u64
}

pub(super) fn score_order(a: &Record, b: &Record) -> Ordering {
    b.score
        .partial_cmp(&a.score)
        .expect("validated finite score")
        .then_with(|| a.id.cmp(&b.id))
}

/// The audit order of the parent policy and of the service's `seeded_hash` pools
/// (requirement 5.4): FNV-1a 64-bit over the record ID, offset basis XOR seed.
fn audit_key(seed: u64, id: &str) -> u64 {
    l2d_decide::policy::audit_key(id, seed)
}

pub(super) fn allocate(
    data: &Dataset,
    parent: &View,
    budget: &Budget,
) -> Result<Vec<Member>, String> {
    let total = budget
        .general
        .checked_add(budget.unfamiliar)
        .and_then(|n| n.checked_add(budget.audit))
        .ok_or("allocation capacity overflows")?;
    let mut selected = Vec::with_capacity(total.min(parent.members.len()));
    for (pool, state, limit) in [
        (Pool::General, Recommendation::In, budget.general),
        (Pool::Unfamiliar, Recommendation::Unknown, budget.unfamiliar),
        (Pool::Audit, Recommendation::Out, budget.audit),
    ] {
        if limit == 0 {
            continue;
        }
        let mut eligible: Vec<_> = parent
            .members
            .iter()
            .copied()
            .filter(|member| data.records[member.record].recommendation == state)
            .collect();
        // Each state has its own pool. Empty reserves intentionally remain unfilled.
        match pool {
            Pool::General => eligible.sort_unstable_by(|a, b| {
                score_order(&data.records[a.record], &data.records[b.record])
            }),
            Pool::Unfamiliar => eligible
                .sort_unstable_by(|a, b| data.records[a.record].id.cmp(&data.records[b.record].id)),
            Pool::Audit => eligible.sort_by_cached_key(|m| {
                (
                    audit_key(budget.seed, &data.records[m.record].id),
                    data.records[m.record].id.as_str(),
                )
            }),
        }
        selected.extend(eligible.into_iter().take(limit).map(|member| Member {
            allocation: Some(pool),
            ..member
        }));
    }
    Ok(selected)
}
