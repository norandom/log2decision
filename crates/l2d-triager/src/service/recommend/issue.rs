//! Issued batches: the names and digests of a run, what its batches and submissions
//! take, and the job that issues the next batch.

use std::sync::Arc;
use std::sync::atomic::Ordering;
use std::time::Instant;

use serde_json::json;
use sha2::{Digest, Sha256};

use super::super::membership::{State, States, code_in};
use super::super::ops::{
    ARTIFACT_FIXED_BYTES, Commit, Cost, Done, Worker, registry, rows_of, scan,
};
use super::super::state::{
    Batch, Judgment, MAX_BATCH_SUBMISSIONS, MAX_BATCHES, OUTCOMES, Run, RunState, Set, Submission,
    disclosable,
};
use super::super::tables::BLOCK_ROWS;
use super::super::wire::{self, Fault, MAX_EXCERPT_BYTES, VERSION};
use super::{
    JUDGMENT_BYTES, MAX_MODEL_BYTES, MAX_PROMPT_BYTES, MAX_REASON_BYTES, Submitted, assemble,
    making_share,
};

// --- Issued batches ------------------------------------------------------------------------

pub(super) fn outcome_name(code: u8) -> &'static str {
    OUTCOMES
        .iter()
        .find(|(_, known)| *known == code)
        .map_or("abstain", |(name, _)| name)
}

/// The digest that names the first `upto` submissions of a run.
pub(super) fn manifest(state: &RunState, upto: usize, pending: Option<&Submitted>) -> String {
    let mut hash = Sha256::new();
    for digest in state.submissions[..upto]
        .iter()
        .map(|submission| &submission.digest)
        .chain(pending.map(|pending| &pending.digest))
    {
        hash.update(digest.as_bytes());
    }
    format!("{:x}", hash.finalize())
}

/// What a batch keeps in memory.
pub(super) fn batch_bytes(batch: &Batch) -> u64 {
    (std::mem::size_of::<Batch>()
        + batch.handle.capacity()
        + batch.positions.capacity() * 8
        + batch.input_sha256.capacity()) as u64
        // Its place in the registry, under its own handle.
        + batch.handle.len() as u64
        + 64
}

/// What a submission keeps in memory.
pub(super) fn submission_bytes(digest: &str, judgments: &[Judgment]) -> u64 {
    std::mem::size_of::<Submission>() as u64
        + digest.len() as u64
        + judgments
            .iter()
            .map(|judgment| JUDGMENT_BYTES + judgment.reason.capacity() as u64)
            .sum::<u64>()
}

/// What a new run keeps before its first batch.
fn run_bytes(name: &str, handle: &str) -> u64 {
    (std::mem::size_of::<Run>() + name.len() + 2 * handle.len()) as u64 + ARTIFACT_FIXED_BYTES
}

pub(super) fn issue(
    worker: &mut Worker<'_>,
    scope: &Arc<Set>,
    name: &str,
    limit: usize,
    excerpts: bool,
    started: Instant,
) -> Result<Done, Fault> {
    let shared = worker.shared;
    let snapshot = scope.snapshot.clone();
    // Found here, on the worker: a run an earlier job of the queue started is known.
    let run_handle = wire::handle("run", &shared.config.project, &[&scope.handle, name]);
    let known = registry(shared).run(&run_handle);
    let known = known.as_ref();
    // Before anything is read: whether this session may be issued this source at all.
    let left = shared.remaining_evidence().unwrap_or(u64::MAX);
    disclosable(
        shared.config.profile,
        snapshot.public,
        left,
        u64::from(excerpts),
    )?;
    let project = &shared.config.project;
    let run = match known {
        Some(run) => run.clone(),
        None => Arc::new(Run {
            handle: run_handle,
            name: name.to_string(),
            scope: scope.clone(),
            excerpts,
            state: Default::default(),
        }),
    };
    if run.excerpts != excerpts {
        return Err(Fault::invalid(
            "the run was started with another `projection`; a run issues one projection, so \
             that its coverage has one input",
        ));
    }
    let (index, first_row) = {
        let state = run.state();
        (state.batches.len(), state.next_row)
    };
    if index >= MAX_BATCHES {
        return Err(Fault::refused(format!(
            "the run has issued {MAX_BATCHES} batches, the most of one run; collect it and \
             start another run"
        )));
    }
    // Everything the batch holds while it is made, and what it keeps.
    let making = making_share(limit, excerpts);
    let base = worker.base;
    worker.budget.hold(base);
    worker.budget.require_whole(
        making,
        "issuing a batch: its records, their excerpts and the result,",
    )?;
    let held = base.saturating_add(making);
    worker.budget.hold(held);

    // The next members of the scope after the last record issued, by record ID.
    let rows = snapshot.scope.originals();
    let mut wanted: Vec<(u64, u64)> = Vec::with_capacity(limit);
    let mut within = vec![0u8; States::BLOCK_BYTES];
    let mut first = first_row - first_row % BLOCK_ROWS;
    'blocks: while first < rows {
        let in_block = scope.states.read_block(first, &mut within)?;
        for at in (first_row.saturating_sub(first) as usize)..in_block {
            if code_in(&within, at) == State::In as u8 {
                let row = first + at as u64;
                wanted.push((snapshot.scope.row(row)?.id.0, row));
                if wanted.len() == limit {
                    break 'blocks;
                }
            }
        }
        first += BLOCK_ROWS;
    }
    if wanted.is_empty() {
        return Err(Fault::new(
            "run_exhausted",
            "every member of the scope was issued in an earlier batch of this run; collect \
             the run",
        ));
    }
    // Rows are in the order of the record IDs, so `wanted` is sorted by position.
    let mut texts: Vec<Option<(String, bool)>> = Vec::new();
    let mut cost = Cost::new(started);
    if excerpts {
        texts.resize_with(wanted.len(), || None);
        let mut missing = wanted.len();
        let ended = scan(worker, &snapshot, held, &mut |logs| {
            for (text, position) in rows_of(logs)? {
                if let Ok(at) = wanted.binary_search_by_key(&position, |(position, _)| *position)
                    && texts[at].is_none()
                {
                    texts[at] = Some(wire::display(text, MAX_EXCERPT_BYTES));
                    missing -= 1;
                    if missing == 0 {
                        return Ok(false);
                    }
                }
            }
            Ok(true)
        });
        worker.budget.hold(held);
        ended?;
        if missing > 0 {
            return Err(Fault::refused(
                "a record of the batch was not found when its source was read again; the \
                 source no longer reads as the snapshot bound it, open it again",
            ));
        }
        cost.set("archive_scans", 1);
    }

    // Records are added while the result fits the response limit and the allowance.
    let batch_handle = wire::handle("batch", project, &[&run.handle, &index.to_string()]);
    let mut frame = json!({
        "v": VERSION,
        "status": "ready",
        "batch": batch_handle,
        "revision": 1,
        "run": {"name": run.name, "handle": run.handle},
        "scope": scope.handle,
        "snapshot": snapshot.handle,
        "projection": if excerpts { json!(["id", "excerpt"]) } else { json!(["id"]) },
        "outcomes": ["recommend", "pass", "abstain"],
        "limits": {"reason_bytes": MAX_REASON_BYTES, "model_bytes": MAX_MODEL_BYTES,
                   "prompt_revision_bytes": MAX_PROMPT_BYTES,
                   "submissions_per_batch": MAX_BATCH_SUBMISSIONS, "batches_per_run": MAX_BATCHES},
        "suggestion_only": "a judgment is a suggestion; only an analyst review is a reviewed label",
    });
    // The whole result is built, and found to fit, before anything is counted, spent
    // or kept: a batch is issued whole or not at all.
    let (members, _) = scope.tally.of(State::In);
    let issued_before: u64 = run
        .state()
        .batches
        .iter()
        .map(|batch| batch.positions.len() as u64)
        .sum();
    cost.set("candidates", members);
    frame["cost"] = cost.finish(worker);
    frame["disclosure"] = shared.disclosure(&snapshot);
    frame["batch_index"] = json!(index);
    let allowance = shared.remaining_evidence();
    let assembled = assemble(frame, &wanted, &texts, allowance, issued_before, members)
        .ok_or_else(|| {
            Fault::new(
                "disclosure_refused",
                format!(
                    "the next record of the run does not fit: the evidence allowance of this \
                     session has {left} bytes left; collect what was issued"
                ),
            )
        })?;
    let batch = Batch {
        handle: batch_handle,
        positions: assembled.positions,
        input_sha256: assembled.input_sha256,
        revision: 1,
    };
    let grown = batch_bytes(&batch)
        + if known.is_none() {
            run_bytes(name, &run.handle)
        } else {
            0
        };
    worker.budget.require_whole(
        grown,
        "keeping an issued batch for the submissions it may take",
    )?;
    // The last step that can refuse; nothing after it fails.
    shared.disclose(&snapshot, assembled.disclosed)?;
    shared
        .activity
        .genai_rows_issued
        .fetch_add(batch.positions.len() as u64, Ordering::Relaxed);
    let mut handles = vec![batch.handle.clone()];
    if known.is_none() {
        handles.push(run.handle.clone());
    }
    {
        let mut state = run.state();
        state.batches.push(batch);
        state.next_row = assembled.last_row + 1;
        state.excerpt_bytes += assembled.disclosed;
    }
    worker.budget.hold(base.saturating_add(grown));
    Ok(Done {
        result: assembled.result,
        commit: Some(Commit::Run {
            run,
            handles,
            grown,
            set: None,
        }),
    })
}
