//! Submissions: what the judgments of a run say of every judged record, the selection
//! collected from them, and the job that takes a submission.

use std::collections::BTreeMap;
use std::sync::Arc;
use std::sync::atomic::Ordering;
use std::time::Instant;

use serde_json::{Map, Value, json};
use sha2::{Digest, Sha256};

use super::super::membership::State;
use super::super::ops::{Commit, Cost, Done, Listed, Worker, select_listed};
use super::super::state::{
    Judgment, MAX_BATCH_SUBMISSIONS, Population, Producer, Run, RunState, Set, Submission,
};
use super::super::wire::{self, Fault};
use super::{
    COLLECT_BYTES, CONFLICT, MAX_MODEL_BYTES, MAX_PROMPT_BYTES, Submitted, manifest,
    submission_bytes,
};

/// What the judgments of the first `upto` submissions of a run, and of `pending`
/// beside them, say of every judged record: its code, and beside it the outcome or
/// [`CONFLICT`] when two submissions judged it differently.
pub(super) fn judged(
    state: &RunState,
    upto: usize,
    pending: Option<&Submitted>,
) -> BTreeMap<u64, (u8, f32)> {
    let mut judged: BTreeMap<u64, (u8, f32)> = BTreeMap::new();
    let all = state.submissions[..upto]
        .iter()
        .flat_map(|submission| &submission.judgments)
        .chain(pending.iter().flat_map(|pending| &pending.judgments));
    for judgment in all {
        let value = match judgment.code {
            code if code == State::In as u8 => 1.0,
            code if code == State::Out as u8 => 2.0,
            _ => 3.0,
        };
        judged
            .entry(judgment.position)
            .and_modify(|known| {
                if known.0 != judgment.code || known.1 == CONFLICT {
                    *known = (State::Unknown as u8, CONFLICT);
                }
            })
            .or_insert((judgment.code, value));
    }
    judged
}

/// The selection collected from the first `upto` submissions of `run`, and `pending`
/// beside them.
pub(super) fn collected(
    worker: &mut Worker<'_>,
    run: &Arc<Run>,
    (upto, over): (usize, Option<usize>),
    pending: Option<&Submitted>,
    mut extra: Map<String, Value>,
    held: u64,
    started: Instant,
) -> Result<(String, Option<Arc<Set>>), Fault> {
    worker.budget.hold(worker.base.saturating_add(held));
    worker
        .budget
        .require_whole(COLLECT_BYTES, "collecting the submissions of a run")?;
    let held = held.saturating_add(COLLECT_BYTES);
    worker.budget.hold(worker.base.saturating_add(held));
    let (judged, described, coverage, over) = {
        let state = run.state();
        let model = pending
            .map(|pending| (&pending.model, &pending.prompt_revision))
            .or(state.model.as_ref().map(|(model, prompt)| (model, prompt)));
        let Some((model, prompt)) = model else {
            return Err(Fault::refused(
                "the run has no submission yet, so there is nothing to collect; submit \
                 judgments for an issued batch first",
            ));
        };
        let judged = judged(&state, upto, pending);
        let mut inputs = Sha256::new();
        let mut issued = 0u64;
        let over = over.unwrap_or(state.batches.len());
        for batch in &state.batches[..over] {
            inputs.update(batch.input_sha256.as_bytes());
            issued += batch.positions.len() as u64;
        }
        let total = upto + usize::from(pending.is_some());
        let mut by_outcome = [0u64; 4];
        for (_, value) in judged.values() {
            by_outcome[*value as usize - 1] += 1;
        }
        let (members, _) = run.scope.tally.of(State::In);
        let coverage = json!({
            "scope_members": members,
            "issued": issued,
            "judged": judged.len(),
            "recommend": by_outcome[0],
            "pass": by_outcome[1],
            "abstain": by_outcome[2],
            "conflicting": by_outcome[3],
            "omitted": issued - judged.len() as u64,
            "not_issued": members - issued,
        });
        let described = json!({
            "kind": "recommend",
            "version": 1,
            "method": "issued_batch",
            "run": run.name,
            "run_handle": run.handle,
            "model": {"name": wire::display(model, MAX_MODEL_BYTES).0,
                      "identity": "caller_reported"},
            "prompt_revision": wire::display(prompt, MAX_PROMPT_BYTES).0,
            "projection": if run.excerpts { json!(["id", "excerpt"]) } else { json!(["id"]) },
            "input_sha256": format!("{:x}", inputs.finalize()),
            "batches": over,
            "submissions": total,
            "submissions_ref": manifest(&state, upto, pending),
            "membership": "recommend",
            "predicate": "recommend is in, pass is out; abstained, omitted, not issued and \
                          conflicting are not evaluated",
        });
        (judged, described, coverage, over)
    };
    extra.insert("run_coverage".into(), coverage);
    extra.insert(
        "suggestion_only".into(),
        json!("a judgment is a suggestion; no analyst mark is created"),
    );
    let total = upto + usize::from(pending.is_some());
    let listed = Listed {
        scope: &Population::Of(run.scope.clone()),
        producer: Producer::Issued {
            run: run.clone(),
            upto: total,
            batches: over,
            described,
        },
        with_values: true,
        reason: "outside_producer_coverage",
        extra,
        held,
        cost: Cost::new(started),
    };
    select_listed(worker, listed, &mut |put| {
        judged
            .iter()
            .try_for_each(|(position, (code, value))| put(*position, *code, *value))
    })
}

pub(super) fn submit(
    worker: &mut Worker<'_>,
    run: &Arc<Run>,
    submitted: &Submitted,
    started: Instant,
) -> Result<Done, Fault> {
    let (upto, at, retry, over) = {
        let state = run.state();
        let at = state
            .batches
            .iter()
            .position(|batch| batch.handle == submitted.batch)
            .ok_or_else(|| Fault::runtime("a batch left its run"))?;
        let retry = state
            .submissions
            .iter()
            .position(|known| known.batch == at && known.digest == submitted.digest);
        if retry.is_none() {
            let batch = &state.batches[at];
            if let Some(foreign) = submitted
                .judgments
                .iter()
                .find(|judgment| batch.positions.binary_search(&judgment.position).is_err())
            {
                return Err(Fault::new(
                    "foreign_item",
                    format!(
                        "`{}` was not issued in this batch; a submission names only records \
                         of its batch, so nothing of it was taken",
                        wire::record_id(foreign.position)
                    ),
                ));
            }
            if batch.revision != submitted.expected_revision {
                return Err(Fault::new(
                    "stale_revision",
                    format!(
                        "the batch is at revision {} and the submission expects {}; nothing \
                         of it was taken",
                        batch.revision, submitted.expected_revision
                    ),
                ));
            }
            if batch.revision > MAX_BATCH_SUBMISSIONS {
                return Err(Fault::refused(format!(
                    "the batch took {MAX_BATCH_SUBMISSIONS} submissions, the most of one batch"
                )));
            }
            if let Some((model, prompt)) = &state.model
                && (model != &submitted.model || prompt != &submitted.prompt_revision)
            {
                return Err(Fault::new(
                    "run_mismatch",
                    "the submission reports another model or prompt revision than the first \
                     submission of the run; one coverage revision has one model and one \
                     prompt, so nothing of it was taken",
                ));
            }
        }
        let retry = retry.map(|retry| (retry, state.submissions[retry].batches_then));
        (state.submissions.len(), at, retry, state.batches.len())
    };
    let mut extra = Map::new();
    extra.insert("batch".into(), json!(submitted.batch));
    if let Some((retry, then)) = retry {
        // The same payload again: the selection collected when it was taken.
        extra.insert("retry".into(), json!(true));
        let (result, set) = collected(
            worker,
            run,
            (retry + 1, Some(then)),
            None,
            extra,
            0,
            started,
        )?;
        return Ok(Done {
            result,
            commit: set.map(Commit::Set),
        });
    }
    let grown = submission_bytes(&submitted.digest, &submitted.judgments);
    worker.budget.hold(worker.base);
    worker.budget.require_whole(
        grown,
        "keeping a submission: a judgment and its reason for every record,",
    )?;
    extra.insert(
        "accepted".into(),
        json!({"items": submitted.judgments.len(), "batch_revision": submitted.expected_revision + 1}),
    );
    let (result, set) = collected(
        worker,
        run,
        (upto, Some(over)),
        Some(submitted),
        extra,
        grown,
        started,
    )?;
    // Taken whole, now that what is collected from it is made.
    {
        let mut state = run.state();
        state.submissions.push(Submission {
            batch: at,
            digest: submitted.digest.clone(),
            batches_then: over,
            judgments: submitted
                .judgments
                .iter()
                .map(|judgment| Judgment {
                    position: judgment.position,
                    code: judgment.code,
                    reason: judgment.reason.clone(),
                })
                .collect(),
        });
        state.batches[at].revision += 1;
        if state.model.is_none() {
            state.model = Some((submitted.model.clone(), submitted.prompt_revision.clone()));
        }
    }
    worker
        .shared
        .activity
        .genai_rows_submitted
        .fetch_add(submitted.judgments.len() as u64, Ordering::Relaxed);
    let kept = grown.saturating_add(set.as_ref().map_or(0, |set| set.held));
    worker.budget.hold(worker.base.saturating_add(kept));
    Ok(Done {
        result,
        commit: Some(Commit::Run {
            run: run.clone(),
            handles: Vec::new(),
            grown,
            set,
        }),
    })
}
