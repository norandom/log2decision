//! Selecting a set by a score, a filter or a registered membership.

use std::cmp::Reverse;
use std::sync::Arc;
use std::sync::atomic::Ordering;
use std::time::Instant;

use l2d_core::L2dError;
use serde_json::Map;

use super::super::membership::{State, States};
use super::super::state::Producer;
use super::super::wire::{self, Fault};
use super::{
    ARTIFACT_FIXED_BYTES, Best, Commit, Cost, DERIVE_BYTES, Done, KEPT_BYTES, Kept, Ready, Rule,
    SCAN_FIXED_BYTES, Sealed, SelectProducer, SelectTask, Sink, TALLY_BYTES, Worker, derive_from,
    drift, failed, prepared, read_membership, ready_producer, registry, rows_of, scan, seal,
    set_dir, tables_on_disk,
};
use crate::scope::RowBlock;

pub(crate) fn select(worker: &mut Worker<'_>, task: &SelectTask) -> Result<Done, Fault> {
    let started = Instant::now();
    let snapshot = task.scope.snapshot().clone();
    let rows = snapshot.scope.originals();
    let project = worker.shared.config.project.clone();
    worker.budget.hold(worker.base);

    // The producer is made ready first: its revision is part of the set's identity.
    let mut membership_hashed = 0u64;
    let (ready, producer, producer_bytes) =
        ready_producer(worker, &snapshot, task, &mut membership_hashed)?;
    // The loaded scorer or the compiled pattern is alive from here on, so it is held
    // from here on: its loader asked the budget for it, and nothing kept it.
    worker
        .budget
        .hold(worker.base.saturating_add(producer_bytes));
    let described = producer.describe();
    let handle = wire::handle(
        "set",
        &project,
        &[
            &snapshot.handle,
            task.scope.handle(),
            &described.to_string(),
        ],
    );
    if let Some(known) = registry(worker.shared).set(&handle) {
        // The same producer revision over the same population is the same set.
        return Ok(Done {
            result: known.result.clone(),
            commit: None,
        });
    }

    let (parent_size, _) = task.scope.size();
    let kept_candidates = match &task.producer {
        SelectProducer::Score {
            rule: Rule::TopK(k),
            ..
        } => (*k).min(parent_size),
        _ => 0,
    };
    let is_score = matches!(ready, Ready::Score(_));
    let mut cost = Cost::new(started);
    let reused = prepared(worker, &snapshot, &task.scope, &producer, &described);
    let mut scored = 0u64;
    let mut best;
    let (mut states, scores, owns_scores, on_disk) = if let Some(reused) = &reused {
        // Derived from a prepared set: the source is not read and nothing is scored.
        drop(ready);
        worker.budget.hold(worker.base);
        let fixed = DERIVE_BYTES
            .saturating_add(TALLY_BYTES)
            .saturating_add(kept_candidates.saturating_mul(KEPT_BYTES))
            .saturating_add(ARTIFACT_FIXED_BYTES + 64 * 1024)
            .saturating_add(producer.held_bytes());
        worker.budget.require_whole(
            fixed,
            "deriving a selection from a prepared set: the blocks it reads and writes at a \
             time and the kept candidates of a top-k,",
        )?;
        worker.budget.hold(worker.base.saturating_add(fixed));
        let on_disk = tables_on_disk(worker, States::bytes_for(rows));
        let held = worker
            .base
            .saturating_add(fixed)
            .saturating_add(if on_disk { 0 } else { States::bytes_for(rows) });
        worker.budget.hold(held);
        let states = if on_disk {
            let dir = set_dir(
                worker,
                States::bytes_for(rows),
                "placing the membership of a selection on disk",
            )?;
            States::on_disk(&dir, rows)?
        } else {
            States::in_memory(rows, State::Out)
        };
        best = Best::new(kept_candidates);
        let (states, scores) =
            derive_from(worker, task, reused, rows, states, &mut best, &mut cost)?;
        (states, scores, false, on_disk)
    } else {
        // Everything the selection holds, asked for before any of it is allocated.
        let batch_scores_bytes = if is_score {
            worker.budget.max_batch_rows().saturating_mul(4)
        } else {
            0
        };
        let fixed = batch_scores_bytes
            .saturating_add(kept_candidates.saturating_mul(KEPT_BYTES))
            .saturating_add(SCAN_FIXED_BYTES + ARTIFACT_FIXED_BYTES + TALLY_BYTES)
            // The run of rows the originals of the source are found in.
            .saturating_add(RowBlock::BYTES)
            .saturating_add(producer.held_bytes());
        // Beside the producer, which is held already: when that alone is more than
        // the limit leaves, nothing is left for these and the refusal names what is
        // held.
        worker.budget.require_whole(
            fixed,
            "selecting a set: one read of the source, the scores of a batch and the kept \
             candidates of a top-k, beside the producer,",
        )?;
        let fixed_held = worker
            .base
            .saturating_add(producer_bytes)
            .saturating_add(fixed);
        worker.budget.hold(fixed_held);
        const ON_DISK: &str = "placing the states and scores of every original on disk: the \
                               spool's buffer and the memory its rows are sorted in,";
        let (tables, mut on_disk, sort_bytes) = Sink::plan(worker, rows, is_score);
        worker.budget.require_whole(
            tables,
            if on_disk {
                ON_DISK
            } else {
                "keeping the states and scores of every original,"
            },
        )?;
        let mut held = fixed_held.saturating_add(tables);
        worker.budget.hold(held);

        let mut sink = Sink::create(worker, rows, is_score, on_disk, sort_bytes)?;
        best = Best::new(kept_candidates);
        let parent = task.scope.clone();
        let scope = &snapshot.scope;
        let mut near = RowBlock::new();
        match &ready {
            Ready::Membership => {
                let SelectProducer::Membership { path, name } = &task.producer else {
                    return Err(Fault::runtime("a membership without its file"));
                };
                worker
                    .shared
                    .activity
                    .membership_reads
                    .fetch_add(1, Ordering::Relaxed);
                let Producer::Membership {
                    content_sha256,
                    bytes,
                    ..
                } = &producer
                else {
                    return Err(Fault::runtime("a membership without its identity"));
                };
                let read = read_membership(path, name, &mut |line, position, code| {
                    let refused = |what: String| L2dError::Refused {
                        reason: format!(
                            "line {line} of the membership `{name}` {what}; nothing was committed"
                        ),
                    };
                    let row = scope.row_near(position, &mut near)?.ok_or_else(|| {
                        refused(format!(
                            "names the record {}, which is no original of the snapshot",
                            wire::record_id(position)
                        ))
                    })?;
                    if parent.state(row)? != State::In {
                        // A judgment outside the population fills no coverage: there
                        // the set is not evaluated, as `outside_scope` states.
                        return Ok(());
                    }
                    match sink.code(row)? {
                        Some(before) if before != State::Unknown as u8 && before != code => {
                            return Err(refused(format!(
                                "gives the record {} another state than a line before it",
                                wire::record_id(position)
                            )));
                        }
                        Some(before) if before != State::Unknown as u8 => return Ok(()),
                        _ => {}
                    }
                    sink.put(row, code, line as u32)
                })?;
                if read != (content_sha256.clone(), *bytes) {
                    return Err(Fault::refused(format!(
                        "the file of the membership `{name}` changed while it was read; \
                         nothing was committed"
                    )));
                }
                // Read a second time, line by line.
                membership_hashed += *bytes;
            }
            Ready::Score(_) | Ready::Filter(_) => {
                let mut batch_scores: Vec<f32> = Vec::new();
                if is_score {
                    batch_scores.reserve_exact(worker.budget.max_batch_rows() as usize);
                }
                let mut placed_again = false;
                let mut scored_before = 0u64;
                let scan_cost = loop {
                    let read = scan(worker, &snapshot, held, &mut |logs| {
                        if let Ready::Score(scorer) = &ready {
                            batch_scores.clear();
                            if logs.len() > batch_scores.capacity() {
                                return Err(failed("a batch has more rows than the largest batch"));
                            }
                            scorer.score(logs, &mut batch_scores)?;
                            if batch_scores.len() != logs.len() {
                                return Err(failed(
                                    "the scorer gave another number of scores than rows",
                                ));
                            }
                            scored += logs.len() as u64;
                        }
                        for (at, (text, position)) in rows_of(logs)?.enumerate() {
                            let row = scope.row_near(position, &mut near)?.ok_or_else(|| {
                                drift(format!("the position {position} names no original"))
                            })?;
                            // Outside the population the producer does not evaluate: it
                            // stays unknown.
                            if parent.state(row)? != State::In {
                                continue;
                            }
                            match &ready {
                                Ready::Filter(matcher) => {
                                    sink.put(row, u8::from(matcher.is_match(text)), 0)?;
                                }
                                _ => {
                                    let score = batch_scores[at];
                                    // A score that is no number is no evaluation.
                                    let code = if !score.is_finite() {
                                        State::Unknown as u8
                                    } else {
                                        match &task.producer {
                                            SelectProducer::Score {
                                                rule: Rule::Threshold(threshold),
                                                ..
                                            } => u8::from(f64::from(score) >= *threshold),
                                            _ => {
                                                best.offer(Kept {
                                                    score,
                                                    position,
                                                    row,
                                                });
                                                State::Out as u8
                                            }
                                        }
                                    };
                                    sink.put(row, code, score.to_bits())?;
                                }
                            }
                        }
                        Ok(true)
                    });
                    // What was scored was scored, also by a read that did not end.
                    worker
                        .shared
                        .activity
                        .rows_scored
                        .fetch_add(scored, Ordering::Relaxed);
                    match read {
                        Err(L2dError::Refused { reason })
                            if !on_disk && !worker.cancel.load(Ordering::Relaxed) =>
                        {
                            // With the tables in memory the read of the source was
                            // refused. On disk they leave it more: the tables are let
                            // go, and the source is read again into a spool. When that
                            // does not fit either, the first refusal stands.
                            let nothing = Sink::Direct {
                                states: States::in_memory(0, State::Out),
                                scores: None,
                            };
                            drop(std::mem::replace(&mut sink, nothing));
                            worker.budget.hold(fixed_held);
                            let sort_bytes = Sink::least_sort_bytes(rows);
                            let share = Sink::spool_share(sort_bytes);
                            if worker.budget.require_whole(share, ON_DISK).is_err() {
                                return Err(Fault::refused(reason));
                            }
                            held = fixed_held.saturating_add(share);
                            worker.budget.hold(held);
                            sink = Sink::create(worker, rows, is_score, true, sort_bytes)?;
                            // The candidates and the run of rows are part of the
                            // fixed share, which is charged once: they are emptied
                            // and used again, not made a second time.
                            best.clear();
                            scored_before += scored;
                            scored = 0;
                            on_disk = true;
                            placed_again = true;
                        }
                        read => {
                            break read?.ok_or_else(|| {
                                Fault::runtime("a read for a selection ended early")
                            })?;
                        }
                    }
                };
                cost.set("read_again_for_disk", placed_again);
                cost.scanned(&scan_cost)
                    .set("rows_scored", scored_before + scored)
                    .set("index_rows_read", rows);
                if placed_again {
                    // The read that was refused started too: both reads are counted
                    // in every counter, as the server's work counters count them.
                    cost.set("archive_scans", 2)
                        .set("bytes_unpacked", 2 * scan_cost.unpacked);
                }
            }
        }
        drop(ready);
        worker.check_cancel()?;
        let named = match &task.producer {
            SelectProducer::Membership { name, .. } => name.as_str(),
            _ => "",
        };
        let (states, scores) = sink.finish(&|first, second| L2dError::Refused {
            reason: format!(
                "line {} of the membership `{named}` gives a record another state than line \
                 {}; nothing was committed",
                first.max(second),
                first.min(second)
            ),
        })?;
        if on_disk {
            let spilled = cost.fields["spilled_bytes"].as_u64().unwrap_or(0);
            cost.set(
                "disk_peak_bytes",
                Sink::disk_peak(rows, is_score).saturating_add(spilled),
            );
        }
        (states, scores.map(Arc::new), is_score, on_disk)
    };
    for Reverse(kept) in best.kept.drain() {
        states.set(kept.row, State::In as u8)?;
    }
    drop(best);
    if membership_hashed > 0 {
        // Every byte of the file that was read: once to bind its content, and once
        // more when its lines were read.
        cost.set("membership_bytes_read", membership_hashed);
    }
    worker.check_cancel()?;
    debug_assert_eq!(on_disk, states.is_on_disk());
    let reason = match &producer {
        Producer::Membership { .. } => "outside_producer_coverage",
        _ => "missing_model_output",
    };
    let (result, set) = seal(
        worker,
        Sealed {
            scope: &task.scope,
            handle,
            described,
            producer,
            states,
            scores,
            owns_scores,
            cost,
            reason,
            extra: Map::new(),
        },
    )?;
    worker.budget.hold(worker.base.saturating_add(set.held));
    Ok(Done {
        result,
        commit: Some(Commit::Set(set)),
    })
}
