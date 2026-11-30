//! The evidence task, the record it names, and why the record has its state in each
//! named set: its rank, its route, its batch.

use std::sync::Arc;

use l2d_core::L2dError;
use serde_json::{Value, json};

use super::super::membership::{ABSTAINED, State, States, code_in};
use super::super::state::{Origin, Population, Producer, Set};
use super::super::tables::{BLOCK_ROWS, Scores, score_in};
use super::super::wire::{self, Fault};
use super::Named;

/// The fields of an evidence result.
pub(crate) const EVIDENCE_FIELDS: [&str; 6] = [
    "id",
    "locator",
    "occurrences",
    "membership",
    "explanation",
    "excerpt",
];
/// What an evidence result holds when the request names no projection: what the
/// service keeps, without a read of the source.
pub(crate) const EVIDENCE_DEFAULT: [&str; 5] =
    ["id", "locator", "occurrences", "membership", "explanation"];

/// The evidence of one record, with every handle resolved and the record found in
/// the scope it was asked in.
pub(crate) struct EvidenceTask {
    pub population: Population,
    pub sets: Named,
    pub projection: Vec<&'static str>,
    pub row: u64,
    /// The snapshot's occurrence projection and the population's occurrence filter,
    /// when the snapshot is projected: every occurrence of the record is listed.
    pub occurrences: Option<(Arc<super::project::Projection>, super::project::Filter)>,
}

impl EvidenceTask {
    pub fn wants_excerpt(&self) -> bool {
        self.projection.contains(&"excerpt")
    }
}

/// Finds the record a request names in the population it names.
pub(crate) fn find_record(population: &Population, record: &str) -> Result<u64, Fault> {
    let position = wire::record_position(record).ok_or_else(|| {
        Fault::invalid(
            "`record` is a record handle as the records view returns it in `id` \
             (`r-` and 16 hexadecimal digits)",
        )
    })?;
    let row = population
        .snapshot()
        .scope
        .row_of(position)?
        .ok_or_else(|| {
            Fault::new(
                "record_not_in_scope",
                format!("`{record}` names no original of the snapshot"),
            )
        })?;
    let state = population.state(row)?;
    if state != State::In {
        return Err(Fault::new(
            "record_not_in_scope",
            format!(
                "`{record}` is {} in `{}`; evidence is read under a scope that holds the \
                 record",
                state.name(),
                population.handle()
            ),
        ));
    }
    Ok(row)
}

/// The rank of `row` among the scored originals of a score set's parent: one more
/// than those that come before it, by score descending and record ID ascending. The
/// rows are in the order of the record IDs, and a table of scores a set shares may
/// hold scores outside its parent, which do not count.
fn rank(set: &Set, scores: &Scores, row: u64) -> Result<u64, L2dError> {
    let score = scores.get(row)?;
    let mut before = 0u64;
    let mut values = vec![0u8; Scores::BLOCK_BYTES];
    let mut within = vec![0u8; States::BLOCK_BYTES];
    let mut first = 0;
    while first < set.states.rows() {
        let in_block = scores.read_block(first, &mut values)?;
        if let Some(parent) = &set.parent {
            parent.states.read_block(first, &mut within)?;
        }
        for at in 0..in_block {
            let other = first + at as u64;
            let other_score = score_in(&values, at);
            if !other_score.is_finite()
                || other == row
                || (set.parent.is_some() && code_in(&within, at) != State::In as u8)
            {
                continue;
            }
            match other_score.total_cmp(&score) {
                std::cmp::Ordering::Greater => before += 1,
                std::cmp::Ordering::Equal if other < row => before += 1,
                _ => {}
            }
        }
        first += BLOCK_ROWS;
    }
    Ok(before + 1)
}

/// Why `row` has the state it has in `set`. `read` grows by the rows of the index
/// that were read for it: a rank reads the score of every original.
pub(super) fn explain(name: &str, set: &Set, row: u64, read: &mut u64) -> Result<Value, Fault> {
    let code = set.states.code(row)?;
    let state = State::of(code);
    let mut explained = json!({
        "set": name,
        "handle": set.handle,
        "producer": set.producer.describe(),
        "state": state.name(),
    });
    let outside = match &set.parent {
        Some(parent) => parent.states.get(row)? != State::In,
        None => false,
    };
    // What kind of producer made the set, also for one a receipt retained.
    let origin = Origin::of(&set.producer);
    if state == State::Unknown {
        explained["reason"] = json!(match (&origin, outside) {
            (Origin::Expression | Origin::Allocation, _) => "operand_not_evaluated",
            (_, true) => "outside_producer_scope",
            (Origin::Neighbours, false) if code == ABSTAINED => "not_represented",
            (_, false) if code == ABSTAINED => "abstained",
            (
                Origin::Membership
                | Origin::Pattern { .. }
                | Origin::Neighbours
                | Origin::Venn { .. }
                | Origin::Issued,
                false,
            ) => "outside_producer_coverage",
            (_, false) => "missing_model_output",
        });
    }
    if let Some(allocation) = &set.allocation
        && !outside
    {
        // Why a slot holds the original, or why none does.
        explained["allocation"] = allocation.explain(row)?;
        return Ok(explained);
    }
    if let Producer::Retained { .. } = &set.producer {
        explained["retained"] = json!(true);
        match (&origin, &set.scores) {
            (Origin::Venn { .. }, Some(scores)) if !outside && state != State::Unknown => {
                if let Some(detail) = super::recommend::venn_detail(scores.get(row)?) {
                    explained["venn"] = detail;
                }
            }
            (Origin::Neighbours, Some(scores)) if state == State::In => {
                explained["distance"] = json!(scores.get(row)?);
            }
            (Origin::Pattern { pattern }, _) if state != State::Unknown => {
                explained["pattern"] = json!(pattern);
                explained["matched"] = json!(state == State::In);
            }
            (Origin::Score { .. }, Some(scores)) if !outside => {
                let score = scores.get(row)?;
                if score.is_finite() {
                    explained["score"] = json!(score);
                    // Among the originals the receipt retained, not the whole snapshot.
                    explained["rank"] = json!(rank(set, scores, row)?);
                    *read += set.states.rows();
                    explained["ranked_among"] =
                        json!(set.tally.parent().0 - set.tally.of(State::Unknown).0);
                    explained["ranked_within"] = json!("the originals the receipt retained");
                }
            }
            (Origin::Filter | Origin::Occurrence, _) if state != State::Unknown => {
                explained["matched"] = json!(state == State::In);
            }
            (Origin::Issued, _) if !outside => {
                // The judgments as they were when the receipt was saved, and the run's
                // caller-reported model and prompt revision.
                if let Producer::Retained {
                    judged: Some(judged),
                    ..
                } = &set.producer
                {
                    let position = set.snapshot.scope.row(row)?.id.0;
                    let mut detail = match judged.detail(position) {
                        Some(text) => serde_json::from_str(text).unwrap_or(Value::Null),
                        None => json!({
                            "outcome": "not_issued",
                            "judgments": [],
                            "kind": "model suggestion; not a reviewed outcome",
                        }),
                    };
                    detail["run"] = json!({
                        "name": judged.run["name"],
                        "model": judged.run["model"],
                        "prompt_revision": judged.run["prompt_revision"],
                        "model_identity": judged.run["model_identity"],
                        "submissions": judged.run["submissions"],
                    });
                    explained["recommendation"] = detail;
                }
            }
            _ => {}
        }
        return Ok(explained);
    }
    match (&set.producer, &set.scores) {
        (Producer::Venn { .. }, Some(scores)) if !outside && state != State::Unknown => {
            // The route, the reason and the allocation the saved policy gave.
            if let Some(detail) = super::recommend::venn_detail(scores.get(row)?) {
                explained["venn"] = detail;
            }
        }
        (
            Producer::Issued {
                run, upto, batches, ..
            },
            Some(scores),
        ) if !outside => {
            let position = set.snapshot.scope.row(row)?.id.0;
            explained["recommendation"] =
                super::recommend::issued_detail(run, (*upto, *batches), position, scores.get(row)?);
        }
        (Producer::Neighbours { .. }, Some(scores)) if state == State::In => {
            explained["distance"] = json!(scores.get(row)?);
        }
        (Producer::Pattern { pattern, .. }, _) if state != State::Unknown => {
            explained["pattern"] = json!(pattern);
            explained["matched"] = json!(state == State::In);
        }
        (Producer::Score { .. }, Some(scores)) if !outside => {
            let score = scores.get(row)?;
            if score.is_finite() {
                explained["score"] = json!(score);
                explained["rank"] = json!(rank(set, scores, row)?);
                *read += set.states.rows();
                explained["ranked_among"] =
                    json!(set.tally.parent().0 - set.tally.of(State::Unknown).0);
            }
        }
        (Producer::Filter { .. }, _) if state != State::Unknown => {
            explained["matched"] = json!(state == State::In);
        }
        (Producer::Occurrence { filter, .. }, _) if state != State::Unknown => {
            // In when at least one of its occurrences passes every drill of the view.
            explained["matched"] = json!(state == State::In);
            explained["occurrence_filter"] = filter.describe();
        }
        _ => {}
    }
    Ok(explained)
}
