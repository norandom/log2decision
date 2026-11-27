//! Composing a view of sets.

use std::sync::Arc;
use std::time::Instant;

use serde_json::{Value, json};

use super::super::membership::{Expr, State, States, code_in, put_code};
use super::super::state::{Population, Producer, Set, SetKind, Snapshot};
use super::super::tables::BLOCK_ROWS;
use super::super::wire::{self, Fault, VERSION};
use super::{
    ARTIFACT_FIXED_BYTES, COMPOSE_FIXED_BYTES, Commit, Cost, Done, Worker, coverage, registry,
    require_fit, set_dir, share_of, tables_on_disk, tally,
};

// --- Compose -------------------------------------------------------------------------------

pub(crate) struct ComposeTask {
    pub snapshot: Arc<Snapshot>,
    pub scope: Population,
    /// The named operands, in the order the expression indexes them.
    pub sets: Vec<(String, Arc<Set>)>,
    pub expr: Expr,
}

pub(crate) fn compose(worker: &mut Worker<'_>, task: &ComposeTask) -> Result<Done, Fault> {
    let started = Instant::now();
    let snapshot = &task.snapshot;
    let rows = snapshot.scope.originals();
    let canonical = task
        .expr
        .describe(&|index| json!(task.sets[index].1.handle));
    let handle = wire::handle(
        "view",
        &worker.shared.config.project,
        &[
            &snapshot.handle,
            task.scope.handle(),
            &canonical.to_string(),
        ],
    );
    if let Some(known) = registry(worker.shared).set(&handle) {
        return Ok(Done {
            result: known.result.clone(),
            commit: None,
        });
    }
    let producer = Producer::Expression {
        expr: canonical.clone(),
    };
    // A block of every operand, of the parent and of the view at a time, whether the
    // sets are in memory or on disk.
    let blocks = (task.sets.len() as u64 + 2) * States::BLOCK_BYTES as u64;
    let fixed = blocks
        .saturating_add(COMPOSE_FIXED_BYTES + ARTIFACT_FIXED_BYTES)
        .saturating_add(producer.held_bytes());
    worker.budget.hold(worker.base);
    worker.budget.require_whole(
        fixed,
        "composing a view: a block of every operand at a time,",
    )?;
    worker.budget.hold(worker.base.saturating_add(fixed));
    let on_disk = tables_on_disk(worker, States::bytes_for(rows));
    if !on_disk {
        worker
            .budget
            .hold(worker.base.saturating_add(fixed + States::bytes_for(rows)));
    }
    // The view is its parent and the expression: outside the parent nothing is in.
    let mut states = if on_disk {
        let dir = set_dir(
            worker,
            States::bytes_for(rows),
            "placing the membership of a view on disk",
        )?;
        States::on_disk(&dir, rows)?
    } else {
        States::in_memory(rows, State::Out)
    };
    let mut within = vec![0u8; States::BLOCK_BYTES];
    let mut codes = vec![0u8; States::BLOCK_BYTES];
    let mut operands: Vec<Vec<u8>> = task
        .sets
        .iter()
        .map(|_| vec![0u8; States::BLOCK_BYTES])
        .collect();
    let mut first = 0;
    while first < rows {
        worker.check_cancel()?;
        let in_block = task.scope.read_block(first, &mut within)?;
        for ((_, set), block) in task.sets.iter().zip(&mut operands) {
            set.states.read_block(first, block)?;
        }
        for at in 0..in_block {
            let parent = State::of(code_in(&within, at));
            let state = if parent == State::Out {
                State::Out
            } else {
                // Among the members of the parent the view's state is the
                // expression's.
                parent.and(
                    task.expr
                        .eval(&|index| State::of(code_in(&operands[index], at))),
                )
            };
            put_code(&mut codes, at, state as u8);
        }
        states.write_block(first, &codes, in_block)?;
        first += BLOCK_ROWS;
    }
    drop(operands);
    let (tally, revision, _) = tally(snapshot, &task.scope, &states)?;
    let (parent_originals, parent_occurrences) = tally.parent();
    if (parent_originals, parent_occurrences) != task.scope.size() {
        return Err(Fault::runtime(
            "the members of a view's parent do not add up to the parent",
        ));
    }
    let named: serde_json::Map<String, Value> = task
        .sets
        .iter()
        .map(|(name, set)| (name.clone(), json!(set.handle)))
        .collect();
    let (kept_originals, kept_occurrences) = tally.of(State::In);
    let mut cost = Cost::new(started);
    cost.set("index_rows_read", rows)
        .set("candidates", parent_originals)
        .set("output", kept_originals)
        .set("tables_on_disk", on_disk)
        .set("disk_bytes", states.disk_bytes())
        .set("disk_peak_bytes", states.disk_bytes());
    let result = wire::with_response_bytes(json!({
        "v": VERSION,
        "status": "ready",
        "view": handle,
        "snapshot": snapshot.handle,
        "parent": task.scope.handle(),
        "operation": {"mode": "view", "expr": canonical, "sets": named},
        "revision": revision,
        "counts": tally.counts(),
        "occurrence_counts": tally.occurrence_counts(),
        "coverage": coverage(&tally, "operand_not_evaluated"),
        "complete": tally.of(State::Unknown).0 == 0 && snapshot.scope.completeness().complete,
        "root": {
            "snapshot": snapshot.handle,
            "distinct_originals": snapshot.scope.originals(),
            "occurrences": snapshot.scope.occurrences(),
            "retained_share": share_of(kept_originals, snapshot.scope.originals()),
            "occurrence_retained_share": share_of(kept_occurrences, snapshot.scope.occurrences()),
        },
        "cost": cost.finish(worker),
    }));
    require_fit(&result)?;
    let kept = states
        .held_bytes()
        .saturating_add(producer.held_bytes())
        .saturating_add(2 * result.len() as u64 + handle.capacity() as u64)
        .saturating_add(ARTIFACT_FIXED_BYTES);
    let set = Set {
        handle,
        kind: SetKind::View,
        parent: task.scope.as_set().cloned(),
        snapshot: snapshot.clone(),
        states,
        scores: None,
        owns_scores: false,
        producer,
        tally,
        revision,
        result: result.clone(),
        held: kept,
        inputs: task.sets.iter().map(|(_, set)| set.clone()).collect(),
        allocation: None,
    };
    worker.budget.hold(worker.base.saturating_add(kept));
    Ok(Done {
        result,
        commit: Some(Commit::Set(Arc::new(set))),
    })
}
