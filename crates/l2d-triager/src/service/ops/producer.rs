//! The task of a selection, and its producer made ready: a loaded scorer, a
//! compiled pattern or a hashed membership file.

use std::path::PathBuf;
use std::sync::atomic::Ordering;

use l2d_core::marks::REGEX_HELD_BYTES;
use l2d_core::selections::{SearchQuery, compile};

use super::super::FrozenScorer;
use super::super::state::{Population, Producer, Snapshot};
use super::super::wire::Fault;
use super::{MEMBERSHIP_READ_BYTES, Worker, hash_membership};

// --- Select --------------------------------------------------------------------------------

pub(crate) enum Rule {
    TopK(u64),
    Threshold(f64),
}

pub(crate) enum SelectProducer {
    Score {
        model: String,
        rule: Rule,
    },
    Filter {
        syntax: &'static str,
        query: SearchQuery,
    },
    /// A membership file the host registered under `name`.
    Membership {
        name: String,
        path: PathBuf,
    },
}

pub(crate) struct SelectTask {
    pub scope: Population,
    pub producer: SelectProducer,
}

/// A selection's producer made ready to run: a loaded scorer, a compiled matcher or a membership.
pub(super) enum Ready {
    Score(Box<dyn FrozenScorer>),
    Filter(regex::Regex),
    Membership,
}

/// Makes the task's producer ready; returns it, its record for the set and the bytes it holds.
pub(super) fn ready_producer(
    worker: &mut Worker<'_>,
    snapshot: &Snapshot,
    task: &SelectTask,
    membership_hashed: &mut u64,
) -> Result<(Ready, Producer, u64), Fault> {
    let (ready, producer, producer_bytes) = match &task.producer {
        SelectProducer::Score { model, rule } => {
            let scorer = worker.scorers.load(model, worker.budget)?;
            worker
                .shared
                .activity
                .scorer_loads
                .fetch_add(1, Ordering::Relaxed);
            let bytes = scorer
                .held_bytes()
                .saturating_add(scorer.scoring_bytes(snapshot.zip.max_record_bytes));
            let (top_k, threshold) = match rule {
                Rule::TopK(k) => (Some(*k), None),
                Rule::Threshold(threshold) => (None, Some(*threshold)),
            };
            let producer = Producer::Score {
                model: model.clone(),
                scorer: scorer.identity(),
                top_k,
                threshold,
            };
            (Ready::Score(scorer), producer, bytes)
        }
        SelectProducer::Filter { syntax, query } => {
            let matcher = compile(query, worker.budget)?;
            let (text, case_insensitive) = match query {
                SearchQuery::Literal { text, insensitive } => (text, *insensitive),
                SearchQuery::Glob {
                    pattern,
                    insensitive,
                }
                | SearchQuery::Regex {
                    pattern,
                    insensitive,
                } => (pattern, *insensitive),
                SearchQuery::Fts5Trigram { expression } => (expression, true),
            };
            let producer = Producer::Filter {
                syntax,
                query: text.clone(),
                case_insensitive,
            };
            let bytes = REGEX_HELD_BYTES.saturating_add(16 * text.len() as u64);
            (Ready::Filter(matcher), producer, bytes)
        }
        SelectProducer::Membership { name, path } => {
            worker.budget.require_whole(
                MEMBERSHIP_READ_BYTES,
                "reading a registered membership file",
            )?;
            worker
                .budget
                .hold(worker.base.saturating_add(MEMBERSHIP_READ_BYTES));
            let (content_sha256, bytes) = hash_membership(path, name)?;
            // The file is read whole to bind its content, also when the selection is
            // then derived from a prepared set.
            *membership_hashed = bytes;
            let producer = Producer::Membership {
                name: name.clone(),
                content_sha256,
                bytes,
            };
            (Ready::Membership, producer, MEMBERSHIP_READ_BYTES)
        }
    };
    Ok((ready, producer, producer_bytes))
}
