//! Allocating a budget once, and the result of the final work set.

use std::sync::Arc;
use std::time::Instant;

use serde_json::{Map, Value, json};

use super::super::membership::{State, States, Tally, code_in, put_code};
use super::super::ops::{
    self, ARTIFACT_FIXED_BYTES, COMPOSE_FIXED_BYTES, Commit, Cost, Done, Worker, registry,
};
use super::super::state::{Population, Producer, Set, SetKind, Snapshot};
use super::super::tables::{BLOCK_ROWS, score_in};
use super::super::wire::{self, Fault, VERSION};
use super::{AllocateTask, Allocation, Blocks, Candidate, Filler, PoolOutcome, canonical, keys_of};

/// Allocates the budget of `task` once and returns the final work set.
pub(crate) fn allocate(worker: &mut Worker<'_>, task: &AllocateTask) -> Result<Done, Fault> {
    let started = Instant::now();
    let snapshot = &task.snapshot;
    let rows = snapshot.scope.originals();
    let spec = canonical(task);
    let handle = wire::handle(
        "final",
        &worker.shared.config.project,
        &[&snapshot.handle, task.scope.handle(), &spec.to_string()],
    );
    if let Some(known) = registry(worker.shared).set(&handle) {
        return Ok(Done {
            result: known.result.clone(),
            commit: None,
        });
    }
    let producer = Producer::Allocation { spec: spec.clone() };
    // Everything the allocation holds, asked for before any of it is allocated.
    let widest = task.pools.iter().map(|pool| pool.limit).max().unwrap_or(0);
    let fixed = Blocks::bytes(task.sets.len() + 1, task.scores.len())
        .saturating_add(Filler::share(task.total, widest))
        .saturating_add(task.scores.len() as u64 * 4)
        .saturating_add(COMPOSE_FIXED_BYTES + ARTIFACT_FIXED_BYTES)
        // The canonical request three times: here, in the producer and in the
        // allocation the final set keeps.
        .saturating_add(3 * producer.held_bytes())
        .saturating_add(64 * 1024);
    worker.budget.hold(worker.base);
    worker.budget.require_whole(
        fixed,
        "allocating a review budget: a block of every operand, the candidates of the widest \
         pool and the slots of the budget,",
    )?;
    worker.budget.hold(worker.base.saturating_add(fixed));
    let on_disk = ops::tables_on_disk(worker, States::bytes_for(rows));
    if !on_disk {
        worker
            .budget
            .hold(worker.base.saturating_add(fixed + States::bytes_for(rows)));
    }
    let mut states = if on_disk {
        let dir = ops::set_dir(
            worker,
            States::bytes_for(rows),
            "placing the membership of a final work set on disk",
        )?;
        States::on_disk(&dir, rows)?
    } else {
        States::in_memory(rows, State::Out)
    };

    let mut blocks = Blocks::new(task.sets.len(), task.scores.len());
    let mut scores = vec![f32::NAN; task.scores.len()];
    let mut filler = Filler::new(task.total, widest);
    for (index, pool) in task.pools.iter().enumerate() {
        filler.begin(pool.limit);
        let mut first = 0;
        while first < rows {
            worker.check_cancel()?;
            let in_block = blocks.load(task, first)?;
            for at in 0..in_block {
                if code_in(&blocks.within, at) != State::In as u8 {
                    continue;
                }
                let row = first + at as u64;
                if pool.from.eval(&blocks.state(at)) != State::In || filler.is_taken(row) {
                    continue;
                }
                for (score, values) in scores.iter_mut().zip(&blocks.values) {
                    *score = score_in(values, at);
                }
                let (position, _) = blocks.row(snapshot, row)?;
                filler.offer(Candidate {
                    keys: keys_of(&pool.order, pool.seed, position, &scores),
                    row,
                });
            }
            first += BLOCK_ROWS;
        }
        filler.end(index as u32);
    }
    let (mut slots, by_row) = filler.finish();

    // One more pass: the states of the final set and the counts of every pool.
    let mut outcomes: Vec<PoolOutcome> = task
        .pools
        .iter()
        .map(|pool| PoolOutcome {
            name: pool.name.clone(),
            limit: pool.limit,
            selected: 0,
            eligible: (0, 0),
            taken_elsewhere: 0,
            deferred: (0, 0),
            outside_candidate: 0,
        })
        .collect();
    let (mut candidate, mut candidate_unknown, mut deferred) = ((0, 0), (0, 0), (0, 0));
    let mut codes = vec![0u8; States::BLOCK_BYTES];
    let mut first = 0;
    while first < rows {
        worker.check_cancel()?;
        let in_block = blocks.load(task, first)?;
        codes[..in_block.div_ceil(4)].fill(0);
        for at in 0..in_block {
            if code_in(&blocks.within, at) != State::In as u8 {
                continue;
            }
            let row = first + at as u64;
            let (_, occurrences) = blocks.row(snapshot, row)?;
            let state = blocks.state(at);
            let wanted = task.expr.eval(&state);
            match wanted {
                State::In => {
                    candidate.0 += 1;
                    candidate.1 += occurrences;
                }
                State::Unknown => {
                    candidate_unknown.0 += 1;
                    candidate_unknown.1 += occurrences;
                }
                State::Out => {}
            }
            let slot = by_row
                .binary_search_by_key(&row, |(of, _)| *of)
                .ok()
                .map(|at| by_row[at].1 as usize);
            let mut eligible = wanted == State::In;
            for (index, pool) in task.pools.iter().enumerate() {
                if pool.from.eval(&state) != State::In {
                    continue;
                }
                eligible = true;
                let outcome = &mut outcomes[index];
                outcome.eligible.0 += 1;
                outcome.eligible.1 += occurrences;
                match slot {
                    Some(slot) if slots[slot].pool as usize == index => {}
                    Some(_) => outcome.taken_elsewhere += 1,
                    None => {
                        outcome.deferred.0 += 1;
                        outcome.deferred.1 += occurrences;
                    }
                }
            }
            match slot {
                Some(slot) => {
                    put_code(&mut codes, at, State::In as u8);
                    let filled = &mut slots[slot];
                    let outcome = &mut outcomes[filled.pool as usize];
                    outcome.selected += 1;
                    if wanted != State::In {
                        filled.outside_candidate = true;
                        outcome.outside_candidate += 1;
                    }
                }
                None if eligible => {
                    deferred.0 += 1;
                    deferred.1 += occurrences;
                }
                None => {}
            }
        }
        states.write_block(first, &codes, in_block)?;
        first += BLOCK_ROWS;
    }
    drop(blocks);
    let (tally, revision, _) = ops::tally(snapshot, &task.scope, &states)?;
    if tally.parent() != task.scope.size() || tally.of(State::In).0 != slots.len() as u64 {
        return Err(Fault::runtime(
            "the members of a final work set do not add up to its parent and its slots",
        ));
    }
    let names: Vec<String> = task.sets.iter().map(|(name, _)| name.clone()).collect();
    let mut inputs: Vec<Arc<Set>> = task.sets.iter().map(|(_, set)| set.clone()).collect();
    for set in &task.scores {
        if !inputs.iter().any(|known| Arc::ptr_eq(known, set)) {
            inputs.push(set.clone());
        }
    }
    let allocation = Allocation {
        spec,
        total: task.total,
        names,
        operands: task.sets.iter().map(|(_, set)| set.clone()).collect(),
        expr: task.expr.clone(),
        pools: task.pools.clone(),
        outcomes,
        slots,
        by_row,
        candidate,
        candidate_unknown,
        deferred,
    };
    let mut cost = Cost::new(started);
    cost.set("index_rows_read", rows * (task.pools.len() as u64 + 1))
        .set("candidates", tally.parent().0)
        .set("output", allocation.slots.len() as u64)
        .set("tables_on_disk", on_disk)
        .set("disk_bytes", states.disk_bytes())
        .set("disk_peak_bytes", states.disk_bytes());
    let result = final_result(
        &handle,
        snapshot,
        &task.scope,
        &task.sets,
        &allocation,
        &tally,
        &revision,
        cost.finish(worker),
        None,
    );
    ops::require_fit(&result)?;
    let kept = states
        .held_bytes()
        .saturating_add(producer.held_bytes())
        .saturating_add(allocation.held_bytes())
        .saturating_add(2 * result.len() as u64 + handle.capacity() as u64)
        .saturating_add(ARTIFACT_FIXED_BYTES);
    let set = Set {
        handle,
        kind: SetKind::Final,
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
        inputs,
        allocation: Some(Arc::new(allocation)),
    };
    worker.budget.hold(worker.base.saturating_add(kept));
    Ok(Done {
        result,
        commit: Some(Commit::Set(Arc::new(set))),
    })
}

/// The result of a final work set, as `triager_compose` returns it and its overview
/// splices it in.
#[allow(clippy::too_many_arguments)]
pub(crate) fn final_result(
    handle: &str,
    snapshot: &Snapshot,
    scope: &Population,
    sets: &[(String, Arc<Set>)],
    allocation: &Allocation,
    tally: &Tally,
    revision: &str,
    cost: Value,
    retained: Option<Value>,
) -> String {
    let named: Map<String, Value> = sets
        .iter()
        .map(|(name, set)| (name.clone(), json!(set.handle)))
        .collect();
    let mut operation = allocation.spec.clone();
    operation["sets"] = Value::Object(named);
    let selected = allocation.slots.len() as u64;
    let mut result = json!({
        "v": VERSION,
        "status": "ready",
        "set": handle,
        "kind": "final",
        "snapshot": snapshot.handle,
        "parent": scope.handle(),
        "operation": operation,
        "revision": revision,
        "capacity": allocation.total,
        "selected": selected,
        "allocation": allocation.describe(),
        "counts": tally.counts(),
        "occurrence_counts": tally.occurrence_counts(),
        "suggestion_only": "an allocation orders review; it creates no analyst mark",
        "evidence": {
            "tool": "triager_inspect",
            "handle": handle,
            "views": ["records", "evidence"],
            "order": "allocation",
        },
        "cost": cost,
    });
    if let Some(retained) = retained {
        result["retained_from"] = retained;
    }
    wire::with_response_bytes(result)
}
