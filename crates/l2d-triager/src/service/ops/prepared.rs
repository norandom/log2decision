//! A selection derived from a prepared set, without reading the source.

use std::sync::Arc;

use serde_json::{Value, json};

use super::super::membership::{State, States, code_in, put_code};
use super::super::state::{Population, Producer, Set, Snapshot};
use super::super::tables::{BLOCK_ROWS, Scores, score_in};
use super::super::wire::{self, Fault};
use super::{Best, Cost, Kept, Rule, SelectProducer, SelectTask, Worker, registry};

/// A prepared set a new selection can be derived from without reading the source.
pub(super) enum Prepared {
    /// A set that keeps the scores of the same scorer revision for the population.
    Scores(Arc<Set>),
    /// The same filter or membership over the whole snapshot.
    Membership(Arc<Set>),
}

impl Prepared {
    fn set(&self) -> &Arc<Set> {
        match self {
            Prepared::Scores(set) | Prepared::Membership(set) => set,
        }
    }

    fn kind(&self) -> &'static str {
        match self {
            Prepared::Scores(_) => "scores",
            Prepared::Membership(_) => "membership",
        }
    }
}

pub(super) fn prepared(
    worker: &Worker<'_>,
    snapshot: &Snapshot,
    scope: &Population,
    producer: &Producer,
    described: &Value,
) -> Option<Prepared> {
    let registry = registry(worker.shared);
    match producer {
        Producer::Score { model, scorer, .. } => registry
            .sets()
            .filter(|set| {
                set.snapshot.handle == snapshot.handle
                    && set.scores.is_some()
                    && matches!(&set.producer, Producer::Score { model: other, scorer: revision, .. }
                        if other == model && revision == scorer)
                    && match (&set.parent, scope) {
                        (None, _) => true,
                        (Some(parent), Population::Of(scope)) => parent.handle == scope.handle,
                        (Some(_), Population::All(_)) => false,
                    }
            })
            // The set over the whole snapshot first, the one that made the scores
            // before one that shares them, then by handle: the same choice whatever
            // order the registry keeps its sets in.
            .min_by_key(|set| (set.parent.is_some(), !set.owns_scores, set.handle.clone()))
            .cloned()
            .map(Prepared::Scores),
        Producer::Filter { .. } | Producer::Membership { .. } => {
            scope.as_set()?;
            let whole = wire::handle(
                "set",
                &worker.shared.config.project,
                &[&snapshot.handle, &snapshot.handle, &described.to_string()],
            );
            registry.set(&whole).map(Prepared::Membership)
        }
        // A view is composed, and a producer that names its records is fed them
        // again: neither is derived from another set.
        _ => None,
    }
}

/// Derives the selection's states, and its scores, from a prepared set instead of the producer.
pub(super) fn derive_from(
    worker: &Worker<'_>,
    task: &SelectTask,
    reused: &Prepared,
    rows: u64,
    mut states: States,
    best: &mut Best,
    cost: &mut Cost,
) -> Result<(States, Option<Arc<Scores>>), Fault> {
    let source = reused.set();
    let mut within = vec![0u8; States::BLOCK_BYTES];
    let mut known = vec![0u8; States::BLOCK_BYTES];
    let mut codes = vec![0u8; States::BLOCK_BYTES];
    let mut values = vec![0u8; Scores::BLOCK_BYTES];
    let mut first = 0;
    while first < rows {
        worker.check_cancel()?;
        let in_block = task.scope.read_block(first, &mut within)?;
        match reused {
            Prepared::Membership(_) => {
                source.states.read_block(first, &mut known)?;
            }
            Prepared::Scores(_) => {
                let scores = source.scores.as_ref().expect("a set with scores");
                scores.read_block(first, &mut values)?;
            }
        }
        for at in 0..in_block {
            let code = if code_in(&within, at) != State::In as u8 {
                // Outside the population the producer does not evaluate.
                State::Unknown as u8
            } else if let Prepared::Membership(_) = reused {
                code_in(&known, at)
            } else {
                let score = score_in(&values, at);
                if !score.is_finite() {
                    State::Unknown as u8
                } else {
                    match &task.producer {
                        SelectProducer::Score {
                            rule: Rule::Threshold(threshold),
                            ..
                        } => u8::from(f64::from(score) >= *threshold),
                        _ => {
                            // Rows are in the order of the record IDs.
                            let row = first + at as u64;
                            best.offer(Kept {
                                score,
                                position: row,
                                row,
                            });
                            State::Out as u8
                        }
                    }
                }
            };
            put_code(&mut codes, at, code);
        }
        states.write_block(first, &codes, in_block)?;
        first += BLOCK_ROWS;
    }
    cost.set(
        "reused",
        json!({"kind": reused.kind(), "set": source.handle}),
    )
    .set("index_rows_read", rows);
    let scores = match reused {
        Prepared::Scores(_) => source.scores.clone(),
        Prepared::Membership(_) => None,
    };
    Ok((states, scores))
}
