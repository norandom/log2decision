//! Recommendation producers for C (triager task 2.1, requirements 2.2, 3.2, 4.4 and
//! 6.2): the routes of a saved Venn policy report, and the judgments a model client
//! submits for issued batches.
//!
//! # The Venn policy
//!
//! The policy is not run here. The host registers a report `l2d triage` saved; the
//! service reads it as the terminal does (`PolicyReport` with `validate_saved`), joins
//! its decisions to the snapshot with `Scope::join_policy` and keeps, beside the state
//! of every decided original, its route, its reason, its allocation and whether its
//! ratio was actionable. The scorer, history and profile revisions the policy
//! depended on are part of the producer.
//!
//! # Issued batches
//!
//! A run over one candidate scope issues bounded batches of its members in the order
//! of the record IDs, with an excerpt when the run projects one, counted against the
//! session's evidence allowance. A model client submits judgments for the records of
//! one batch under the batch revision it saw. A submission is taken whole or not at
//! all: an ID that was not issued in the batch, an ID named twice, an unknown outcome,
//! another model or prompt than the run's first submission reported, or a revision
//! that is no longer the batch's refuses it. The same payload again is a retry and
//! changes nothing. What is collected is one selection: `recommend` is in, `pass` is
//! out, an abstention, an omitted record, a record not yet issued and a record two
//! submissions judged differently are not evaluated. A suggestion is never a review:
//! the service keeps no analyst mark, and every result says so.
//!
//! Under the public-development profile only a source the host declared a public
//! fixture is issued; nothing of a private source reaches a batch. The service calls
//! no model and no network: the client that holds the batch does the inference.
//!
//! # Memory
//!
//! A run keeps its batches (the positions issued) and its submissions (a judgment per
//! record with a reason of at most [`MAX_REASON_BYTES`]). Every batch and submission
//! is asked of the budget before it is kept and held from then on; a run is bounded by
//! [`MAX_BATCHES`] batches of at most [`MAX_ROWS`] records and
//! [`MAX_BATCH_SUBMISSIONS`](crate::service::state::MAX_BATCH_SUBMISSIONS) submissions a batch.

use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

use serde_json::{Map, Value, json};

use super::ops::{Commit, Done, Worker};
use super::state::{Judgment, MAX_BATCHES, Population, Run, Set};
use super::wire::{self, Fault, MAX_ROWS};

mod assemble;
mod issue;
mod submit;
mod venn;

use assemble::{assemble, making_share};
use issue::{issue, manifest, outcome_name, submission_bytes};
use submit::{collected, submit};
use venn::venn;

pub(crate) use venn::venn_detail;

/// The most bytes of a saved policy report: the limit of the terminal's loader.
const MAX_POLICY_BYTES: u64 = 16 * 1024 * 1024;
/// The most bytes of the reason of one judgment.
pub(crate) const MAX_REASON_BYTES: usize = 200;
/// The most bytes of a model identity and of a prompt revision.
pub(crate) const MAX_MODEL_BYTES: usize = 128;
pub(crate) const MAX_PROMPT_BYTES: usize = 64;
/// What collecting a run holds: the state of every issued record on its way to the
/// tables, and the digests of the run.
const COLLECT_BYTES: u64 = (MAX_BATCHES * MAX_ROWS * 64) as u64 + 16 * 1024;
/// What a judgment and an issued record take beside their text.
const JUDGMENT_BYTES: u64 = std::mem::size_of::<Judgment>() as u64;
/// The values kept beside the records of a collected set.
const CONFLICT: f32 = 4.0;

/// Which routes of a policy are in C.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum VennMembership {
    /// Investigate and Review are in, unsupported cases sent to Review included.
    InvestigateOrReview,
    Investigate,
}

impl VennMembership {
    pub fn name(self) -> &'static str {
        match self {
            VennMembership::InvestigateOrReview => "investigate_or_review",
            VennMembership::Investigate => "investigate",
        }
    }
}

/// A submission as the request gave it, validated in itself.
pub(crate) struct Submitted {
    pub batch: String,
    pub expected_revision: u64,
    pub model: String,
    pub prompt_revision: String,
    /// By position ascending, no position twice.
    pub judgments: Vec<Judgment>,
    pub digest: String,
}

pub(crate) enum RecommendTask {
    Venn {
        scope: Population,
        name: String,
        path: PathBuf,
        membership: VennMembership,
    },
    Issue {
        scope: Arc<Set>,
        /// The name of the run within the scope.
        name: String,
        limit: usize,
        excerpts: bool,
    },
    Submit {
        run: Arc<Run>,
        submitted: Submitted,
    },
    Collect {
        run: Arc<Run>,
        submissions_ref: Option<String>,
    },
}

impl RecommendTask {
    /// Whether the task reads a source: a batch with excerpts does.
    pub fn reads_source(&self) -> bool {
        matches!(self, RecommendTask::Issue { excerpts: true, .. })
    }
}

/// What a collected set says of one record: its outcome and every judgment the
/// submissions it covers gave it.
pub(crate) fn issued_detail(
    run: &Run,
    (upto, batches): (usize, usize),
    position: u64,
    value: f32,
) -> Value {
    let state = run.state();
    let mut judgments = Vec::new();
    for (index, submission) in state.submissions.iter().take(upto).enumerate() {
        if let Ok(at) = submission
            .judgments
            .binary_search_by_key(&position, |judgment| judgment.position)
        {
            let judgment = &submission.judgments[at];
            judgments.push(json!({
                "batch": state.batches[submission.batch].handle,
                "submission": index + 1,
                "outcome": outcome_name(judgment.code),
                "reason": wire::display(&judgment.reason, MAX_REASON_BYTES).0,
            }));
        }
    }
    let issued = state
        .batches
        .iter()
        .take(batches)
        .any(|batch| batch.positions.binary_search(&position).is_ok());
    json!({
        "outcome": if value == 1.0 {
            "recommend"
        } else if value == 2.0 {
            "pass"
        } else if value == 3.0 {
            "abstain"
        } else if value == CONFLICT {
            "conflicting_submissions"
        } else if issued {
            "omitted"
        } else {
            "not_issued"
        },
        "judgments": judgments,
        "kind": "model suggestion; not a reviewed outcome",
    })
}

pub(crate) fn run(worker: &mut Worker<'_>, task: &RecommendTask) -> Result<Done, Fault> {
    let started = Instant::now();
    match task {
        RecommendTask::Venn {
            scope,
            name,
            path,
            membership,
        } => venn(worker, scope, name, path, *membership, started),
        RecommendTask::Issue {
            scope,
            name,
            limit,
            excerpts,
        } => issue(worker, scope, name, *limit, *excerpts, started),
        RecommendTask::Submit { run, submitted } => submit(worker, run, submitted, started),
        RecommendTask::Collect {
            run,
            submissions_ref,
        } => {
            let (upto, current) = {
                let state = run.state();
                let upto = state.submissions.len();
                (upto, manifest(&state, upto, None))
            };
            if let Some(expected) = submissions_ref
                && *expected != current
            {
                return Err(Fault::new(
                    "stale_revision",
                    format!(
                        "`submissions_ref` names another set of submissions than the run \
                         holds now (`{current}`); nothing was collected"
                    ),
                ));
            }
            let (result, set) = collected(worker, run, (upto, None), None, Map::new(), 0, started)?;
            Ok(Done {
                result,
                commit: set.map(Commit::Set),
            })
        }
    }
}

#[cfg(test)]
mod tests;
