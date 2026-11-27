//! Counting a new selection, stating it and keeping it.

use std::sync::Arc;

use l2d_core::L2dError;
use serde_json::{Map, Value, json};
use sha2::{Digest, Sha256};

use super::super::membership::{State, States, Tally, code_in};
use super::super::state::{Population, Producer, Set, SetKind, Snapshot};
use super::super::tables::{BLOCK_ROWS, Scores};
use super::super::wire::{self, Fault, VERSION};
use super::{ARTIFACT_FIXED_BYTES, Cost, Worker, require_fit};
use crate::scope::RowBlock;

/// What counting the members of a set reads at a time: a block of its codes, a block
/// of its parent's and a run of rows of the relation.
pub(crate) const TALLY_BYTES: u64 = 2 * States::BLOCK_BYTES as u64 + RowBlock::BYTES;

/// Counts the members of `parent` by their state in `states`, in both units, and
/// digests the membership. Also returns what lies outside the parent. The caller
/// holds [`TALLY_BYTES`] for the blocks this reads.
pub(crate) fn tally(
    snapshot: &Snapshot,
    parent: &Population,
    states: &States,
) -> Result<(Tally, String, (u64, u64)), L2dError> {
    let mut tally = Tally::default();
    let mut outside = (0u64, 0u64);
    let mut sum = 0u128;
    let mut codes = vec![0u8; States::BLOCK_BYTES];
    let mut within = vec![0u8; States::BLOCK_BYTES];
    let mut block = RowBlock::new();
    let mut first = 0;
    while first < states.rows() {
        let rows = states.read_block(first, &mut codes)?;
        parent.read_block(first, &mut within)?;
        let mut at = 0;
        while at < rows {
            let run = snapshot.scope.rows(first + at as u64, true, &mut block)? as usize;
            for at in at..(at + run).min(rows) {
                let row = first + at as u64;
                let code = code_in(&codes, at);
                let occurrences = block.occurrences(row);
                if code_in(&within, at) == State::In as u8 {
                    tally.add_code(code, occurrences);
                } else {
                    outside.0 += 1;
                    outside.1 += occurrences;
                }
                let state = State::of(code);
                if state != State::Out {
                    // Order does not matter to a sum, so the digest is the same
                    // however the source handed its originals out.
                    let mut hash = Sha256::new();
                    hash.update(block.position(row).to_le_bytes());
                    hash.update([state as u8]);
                    let mut part = [0u8; 16];
                    part.copy_from_slice(&hash.finalize()[..16]);
                    sum = sum.wrapping_add(u128::from_le_bytes(part));
                }
            }
            at += run;
        }
        first += BLOCK_ROWS;
    }
    Ok((tally, format!("{sum:032x}"), outside))
}

/// The coverage block of a reduction: what was evaluated and what was not, with the
/// reasons. What a producer abstained on is told apart from what it did not assess.
pub(crate) fn coverage(tally: &Tally, reason: &str) -> Value {
    let (unknown, unknown_occurrences) = tally.of(State::Unknown);
    let (parent, _) = tally.parent();
    let mut reasons = Vec::new();
    let (abstained, abstained_occurrences) = tally.abstained;
    if abstained > 0 {
        reasons.push(
            json!({"reason": "abstained", "distinct_originals": abstained,
                            "occurrences": abstained_occurrences}),
        );
    }
    if unknown > abstained {
        reasons.push(
            json!({"reason": reason, "distinct_originals": unknown - abstained,
                            "occurrences": unknown_occurrences - abstained_occurrences}),
        );
    }
    json!({
        "unit": "distinct_originals",
        "evaluated": parent - unknown,
        "not_evaluated": unknown,
        "reasons": reasons,
    })
}

/// A new selection whose states are known: what is left is to count it, state it and
/// keep it.
pub(crate) struct Sealed<'a> {
    pub scope: &'a Population,
    pub handle: String,
    pub described: Value,
    pub producer: Producer,
    pub states: States,
    pub scores: Option<Arc<Scores>>,
    pub owns_scores: bool,
    pub cost: Cost,
    /// Why a member of the scope the producer gave no state is not evaluated.
    pub reason: &'static str,
    /// What the producer adds to the result of the call.
    pub extra: Map<String, Value>,
}

/// Counts a new selection within its scope, builds the result of the call that made
/// it and returns both; the caller commits the set. The caller holds [`TALLY_BYTES`]
/// and what the set keeps.
pub(crate) fn seal(
    worker: &mut Worker<'_>,
    sealed: Sealed<'_>,
) -> Result<(String, Arc<Set>), Fault> {
    let Sealed {
        scope,
        handle,
        described,
        producer,
        states,
        scores,
        owns_scores,
        mut cost,
        reason,
        extra,
    } = sealed;
    let snapshot = scope.snapshot().clone();
    let (tally, revision, outside) = tally(&snapshot, scope, &states)?;
    let (parent_originals, parent_occurrences) = tally.parent();
    if (parent_originals, parent_occurrences) != scope.size() {
        return Err(Fault::runtime(
            "the members of a selection's parent do not add up to the parent",
        ));
    }
    let disk_bytes = states.disk_bytes()
        + scores
            .as_ref()
            .filter(|_| owns_scores)
            .map_or(0, |scores| scores.disk_bytes());
    let peak = cost.fields["disk_peak_bytes"].as_u64().unwrap_or(0);
    cost.set("candidates", parent_originals)
        .set("output", tally.of(State::In).0)
        .set("tables_on_disk", states.is_on_disk())
        .set("disk_bytes", disk_bytes)
        .set("disk_peak_bytes", peak.max(disk_bytes));
    let coverage = coverage(&tally, reason);
    let mut result = json!({
        "v": VERSION,
        "status": "ready",
        "set": handle,
        "snapshot": snapshot.handle,
        "scope": scope.handle(),
        "producer": described,
        "revision": revision,
        "counts": tally.counts(),
        "occurrence_counts": tally.occurrence_counts(),
        "coverage": coverage,
        "outside_scope": {
            "distinct_originals": outside.0,
            "occurrences": outside.1,
            "state": State::Unknown.name(),
            "reason": "outside_producer_scope",
        },
        "complete": tally.of(State::Unknown).0 == 0 && snapshot.scope.completeness().complete,
        "evidence": {
            "tool": "triager_inspect",
            "handle": handle,
            "views": ["records", "evidence"],
        },
        "cost": cost.finish(worker),
    });
    if let Some(fields) = result.as_object_mut() {
        fields.extend(extra);
    }
    let result = wire::with_response_bytes(result);
    require_fit(&result)?;
    let kept = states
        .held_bytes()
        .saturating_add(
            scores
                .as_ref()
                .filter(|_| owns_scores)
                .map_or(0, |scores| scores.held_bytes()),
        )
        .saturating_add(producer.held_bytes())
        .saturating_add(2 * result.len() as u64 + handle.capacity() as u64)
        .saturating_add(ARTIFACT_FIXED_BYTES);
    let set = Set {
        handle,
        kind: SetKind::Selection,
        parent: scope.as_set().cloned(),
        snapshot,
        states,
        scores,
        owns_scores,
        producer,
        tally,
        revision,
        result: result.clone(),
        held: kept,
        inputs: Vec::new(),
        allocation: None,
    };
    Ok((result, Arc::new(set)))
}
