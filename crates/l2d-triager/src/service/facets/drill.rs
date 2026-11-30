//! Drilling into a field value or a time bucket: the child view on the same snapshot.

use std::sync::Arc;
use std::time::Instant;

use serde_json::{Value, json};

use super::super::membership::{State, States, code_in, put_code};
use super::super::ops::{
    ARTIFACT_FIXED_BYTES, COMPOSE_FIXED_BYTES, Commit, Cost, Done, TALLY_BYTES, Worker, coverage,
    registry, require_fit, set_dir, share_of, tables_on_disk, tally,
};
use super::super::project::{Clause, Filter, MAX_CLAUSES, Occurrence, Projection, Reader, resolve};
use super::super::state::{Population, Producer, Set, SetKind};
use super::super::tables::BLOCK_ROWS;
use super::super::wire::{self, Fault};
use super::{WALK_BYTES, charge};

// --- Drilling into a field value or a time bucket ----------------------------------------

pub(crate) struct DrillTask {
    pub population: Population,
    pub projection: Arc<Projection>,
    pub clause: Clause,
}

/// The child view of `task`: the members of the population with at least one counted
/// occurrence that passes the clause, on the same snapshot. Its counts are of whole
/// originals in both units, as every view's; `matching_occurrences` counts the
/// occurrences that pass, with the population's counted occurrences as the parent.
pub(crate) fn drill(worker: &mut Worker<'_>, task: &DrillTask) -> Result<Done, Fault> {
    let started = Instant::now();
    let population = &task.population;
    let snapshot = population.snapshot().clone();
    let projection = &task.projection;
    let rows = snapshot.scope.originals();
    let action = task.clause.describe();
    let handle = wire::handle(
        "view",
        &worker.shared.config.project,
        &[
            &snapshot.handle,
            population.handle(),
            &json!({"refine": action}).to_string(),
        ],
    );
    if let Some(known) = registry(worker.shared).set(&handle) {
        return Ok(Done {
            result: known.result.clone(),
            commit: None,
        });
    }
    let parent_filter = Filter::of(population);
    let mut filter = parent_filter.clone();
    filter.clauses.push(task.clause.clone());
    if filter.clauses.len() > MAX_CLAUSES {
        return Err(Fault::invalid(format!(
            "a field or time view is at most {MAX_CLAUSES} drills deep; compose a view of this \
             one and drill into that"
        )));
    }
    let parent_resolved = resolve(&parent_filter, projection)?;
    let resolved = resolve(&filter, projection)?;
    let producer = Producer::Occurrence {
        described: json!({
            "kind": "occurrence",
            "action": action,
            "occurrence_filter": filter.describe(),
            "projection": projection.handle,
            "projection_revision": projection.revision,
        }),
        filter: Arc::new(filter),
    };
    let fixed = (WALK_BYTES + 2 * States::BLOCK_BYTES as u64 + BLOCK_ROWS / 8)
        .saturating_add(TALLY_BYTES + COMPOSE_FIXED_BYTES + ARTIFACT_FIXED_BYTES)
        .saturating_add(producer.held_bytes());
    let base = worker.base;
    let held = charge(
        worker,
        base,
        fixed,
        "drilling into a field value or a time bucket: a block of the table, of the \
         population and of the view at a time,",
    )?;
    let on_disk = tables_on_disk(worker, States::bytes_for(rows));
    if !on_disk {
        worker
            .budget
            .hold(held.saturating_add(States::bytes_for(rows)));
    }
    let mut states = if on_disk {
        let dir = set_dir(
            worker,
            States::bytes_for(rows),
            "placing the membership of a field or time view on disk",
        )?;
        States::on_disk(&dir, rows)?
    } else {
        States::in_memory(rows, State::Out)
    };
    let mut reader = Reader::new(projection, 0);
    let mut pending: Option<Occurrence> = None;
    let mut within = vec![0u8; States::BLOCK_BYTES];
    let mut codes = vec![0u8; States::BLOCK_BYTES];
    let mut matched = vec![0u64; (BLOCK_ROWS / 64) as usize];
    let (mut parent_occurrences, mut kept_occurrences) = (0u64, 0u64);
    let mut first = 0;
    while first < rows {
        worker.check_cancel()?;
        let in_block = population.read_block(first, &mut within)?;
        matched.fill(0);
        loop {
            let occurrence = match pending.take() {
                Some(occurrence) => occurrence,
                None => match reader.next()? {
                    Some(occurrence) => occurrence,
                    None => break,
                },
            };
            if occurrence.row >= first + BLOCK_ROWS {
                pending = Some(occurrence);
                break;
            }
            let at = (occurrence.row - first) as usize;
            if code_in(&within, at) != State::In as u8 || !parent_resolved.passes(&occurrence) {
                continue;
            }
            parent_occurrences += 1;
            if resolved.passes(&occurrence) {
                kept_occurrences += 1;
                matched[at / 64] |= 1 << (at % 64);
            }
        }
        for at in 0..in_block {
            let member = code_in(&within, at) == State::In as u8;
            let state = if member && matched[at / 64] & (1 << (at % 64)) != 0 {
                State::In
            } else {
                State::Out
            };
            put_code(&mut codes, at, state as u8);
        }
        states.write_block(first, &codes, in_block)?;
        first += BLOCK_ROWS;
    }
    let records_read = reader.read;
    drop(reader);
    let (tally, revision, _) = tally(&snapshot, population, &states)?;
    let (parent_originals, parent_all) = tally.parent();
    if (parent_originals, parent_all) != population.size() {
        return Err(Fault::runtime(
            "the members of a field or time view's parent do not add up to the parent",
        ));
    }
    let (kept_originals, kept_all) = tally.of(State::In);
    let mut cost = Cost::new(started);
    cost.set("index_rows_read", rows + records_read)
        .set("occurrence_records_read", records_read)
        .set("candidates", parent_originals)
        .set("output", kept_originals)
        .set("tables_on_disk", on_disk)
        .set("disk_bytes", states.disk_bytes())
        .set("disk_peak_bytes", states.disk_bytes());
    let result = wire::with_response_bytes(json!({
        "v": wire::VERSION,
        "status": "ready",
        "view": handle,
        "snapshot": snapshot.handle,
        "parent": population.handle(),
        "operation": {"mode": "refine", "action": action,
                      "projection": projection.handle,
                      "projection_revision": projection.revision},
        "revision": revision,
        "counts": tally.counts(),
        "occurrence_counts": tally.occurrence_counts(),
        "occurrence_counts_meaning": "every occurrence of the originals in each state, as set \
                                      algebra, regions and allocation count them",
        "matching_occurrences": {
            "unit": "occurrences",
            "parent": parent_occurrences,
            "in": kept_occurrences,
            "out": parent_occurrences - kept_occurrences,
            "retained_share": share_of(kept_occurrences, parent_occurrences),
            "meaning": "the parent's counted occurrences that pass the drill; the in-originals \
                        are their distinct originals",
        },
        "occurrence_filter": match &producer {
            Producer::Occurrence { filter, .. } => filter.describe(),
            _ => Value::Null,
        },
        "coverage": coverage(&tally, "not_evaluated"),
        "complete": snapshot.scope.completeness().complete,
        "root": {
            "snapshot": snapshot.handle,
            "distinct_originals": snapshot.scope.originals(),
            "occurrences": snapshot.scope.occurrences(),
            "retained_share": share_of(kept_originals, snapshot.scope.originals()),
            "occurrence_retained_share": share_of(kept_all, snapshot.scope.occurrences()),
        },
        "cost": cost.finish(worker),
    }));
    require_fit(&result)?;
    let mut result = result;
    result.shrink_to_fit();
    let kept = states
        .held_bytes()
        .saturating_add(producer.held_bytes())
        .saturating_add(2 * result.len() as u64 + handle.capacity() as u64)
        .saturating_add(ARTIFACT_FIXED_BYTES);
    let set = Set {
        handle,
        kind: SetKind::View,
        parent: population.as_set().cloned(),
        snapshot: snapshot.clone(),
        states,
        scores: None,
        owns_scores: false,
        producer,
        tally,
        revision,
        result: result.clone(),
        held: kept,
        inputs: Vec::new(),
        allocation: None,
    };
    worker.budget.hold(worker.base.saturating_add(kept));
    Ok(Done {
        result,
        commit: Some(Commit::Set(Arc::new(set))),
    })
}
