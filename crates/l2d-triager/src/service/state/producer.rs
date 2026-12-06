//! What made a set: its producer, the origin of a view, and the judgments of a
//! recommendation.

use std::sync::Arc;

use serde_json::{Value, json};

use super::super::ScorerIdentity;
use super::Run;

/// The most bytes of a filter's query that a result shows.
const MAX_QUERY_SHOWN_BYTES: usize = 512;

/// What made a set, with the revisions it is bound to.
pub(crate) enum Producer {
    Score {
        model: String,
        scorer: ScorerIdentity,
        top_k: Option<u64>,
        threshold: Option<f64>,
    },
    Filter {
        syntax: &'static str,
        query: String,
        case_insensitive: bool,
    },
    Expression {
        expr: Value,
    },
    /// A membership file the host registered, bound to its content.
    Membership {
        name: String,
        content_sha256: String,
        bytes: u64,
    },
    /// The exact members of one pattern of a refinement revision.
    Pattern {
        refinement: String,
        revision: String,
        pattern: u64,
    },
    /// The nearest neighbours of an exemplar among the members of a refinement,
    /// and of a wider one when the request named it as target.
    Neighbours {
        /// The request as results state it, with the revisions it is bound to.
        described: Value,
    },
    /// The routes of a saved Venn policy report the host registered.
    Venn {
        /// The report as results state it: name, content hash, policy, scorer,
        /// history and profile revisions, calibration and the membership rule.
        described: Value,
        /// The revision of the scorer the policy scored with.
        scorer_revision: String,
    },
    /// The judgments a model client submitted for the issued batches of a run.
    Issued {
        run: Arc<Run>,
        /// The submissions of the run the set covers: the first `upto`.
        upto: usize,
        /// The batches of the run the set was collected over: the first `batches`.
        /// What the run issues later is no part of the set.
        batches: usize,
        described: Value,
    },
    /// One review budget allocated once over named pools (`mode=allocate`): the
    /// canonical request with every name replaced by its handle.
    Allocation {
        spec: Value,
    },
    /// A field or time view (task 3.1): the members of its parent with at least one
    /// occurrence that passes `filter`, the clauses of every drill that made it.
    Occurrence {
        described: Value,
        filter: Arc<crate::service::project::Filter>,
    },
    /// A set reopened from a receipt: the producer as the receipt states it, and what
    /// kind of producer that was.
    Retained {
        described: Value,
        origin: Origin,
        /// For an issued-batch set: the judgments the receipt retained.
        judged: Option<Arc<Judged>>,
    },
}

/// The judgments a receipt retained of an issued-batch set: the run as it states it
/// (name, caller-reported model and prompt revision, the batches with their revisions
/// and input digests, the submissions covered) and, per retained record by record ID
/// ascending, what the set's explanation said of it, as JSON text.
pub(crate) struct Judged {
    pub run: Value,
    pub records: Vec<(u64, Box<str>)>,
}

impl Judged {
    /// What the judgments keep in memory: the list, the text of every detail and the
    /// parsed run block (a parsed value takes several times its text).
    pub fn held_bytes(&self) -> u64 {
        (self.records.capacity() * std::mem::size_of::<(u64, Box<str>)>()
            + self
                .records
                .iter()
                .map(|(_, detail)| detail.len())
                .sum::<usize>()) as u64
            + 16 * self.run.to_string().len() as u64
    }

    /// The detail of the record with the record ID `position`.
    pub fn detail(&self, position: u64) -> Option<&str> {
        self.records
            .binary_search_by_key(&position, |(at, _)| *at)
            .ok()
            .map(|at| &*self.records[at].1)
    }
}

/// What kind of producer made a set a receipt retained: what its explanation reads.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum Origin {
    Score {
        scorer_revision: String,
    },
    Filter,
    Membership,
    Pattern {
        pattern: u64,
    },
    Neighbours,
    Venn {
        scorer_revision: String,
    },
    Issued,
    Expression,
    Allocation,
    /// A field or time view.
    Occurrence,
}

impl Origin {
    /// The kind of the producer a receipt names, and what of it the explanation reads.
    pub fn of(producer: &Producer) -> Self {
        match producer {
            Producer::Score { scorer, .. } => Origin::Score {
                scorer_revision: scorer.revision.clone(),
            },
            Producer::Filter { .. } => Origin::Filter,
            Producer::Membership { .. } => Origin::Membership,
            Producer::Pattern { pattern, .. } => Origin::Pattern { pattern: *pattern },
            Producer::Neighbours { .. } => Origin::Neighbours,
            Producer::Venn {
                scorer_revision, ..
            } => Origin::Venn {
                scorer_revision: scorer_revision.clone(),
            },
            Producer::Issued { .. } => Origin::Issued,
            Producer::Expression { .. } => Origin::Expression,
            Producer::Allocation { .. } => Origin::Allocation,
            Producer::Occurrence { .. } => Origin::Occurrence,
            Producer::Retained { origin, .. } => origin.clone(),
        }
    }

    pub fn name(&self) -> &'static str {
        match self {
            Origin::Score { .. } => "score",
            Origin::Filter => "filter",
            Origin::Membership => "membership",
            Origin::Pattern { .. } => "pattern",
            Origin::Neighbours => "neighbours",
            Origin::Venn { .. } => "venn",
            Origin::Issued => "issued_batch",
            Origin::Expression => "expression",
            Origin::Allocation => "allocation",
            Origin::Occurrence => "occurrence",
        }
    }

    /// The kind as a receipt writes it, with what the explanation reads.
    pub fn describe(&self) -> Value {
        match self {
            Origin::Score { scorer_revision } | Origin::Venn { scorer_revision } => {
                json!({"kind": self.name(), "scorer_revision": scorer_revision})
            }
            Origin::Pattern { pattern } => json!({"kind": self.name(), "pattern": pattern}),
            _ => json!({"kind": self.name()}),
        }
    }

    /// The kind a receipt names; `None` for one this revision does not know.
    pub fn parse(value: &Value) -> Option<Self> {
        let revision = || value.get("scorer_revision")?.as_str().map(str::to_string);
        Some(match value.get("kind")?.as_str()? {
            "score" => Origin::Score {
                scorer_revision: revision()?,
            },
            "venn" => Origin::Venn {
                scorer_revision: revision()?,
            },
            "filter" => Origin::Filter,
            "membership" => Origin::Membership,
            "pattern" => Origin::Pattern {
                pattern: value.get("pattern")?.as_u64()?,
            },
            "neighbours" => Origin::Neighbours,
            "issued_batch" => Origin::Issued,
            "expression" => Origin::Expression,
            "allocation" => Origin::Allocation,
            "occurrence" => Origin::Occurrence,
            _ => return None,
        })
    }
}

impl Producer {
    /// The producer as results state it and as a set's handle is derived from it.
    pub fn describe(&self) -> Value {
        match self {
            Producer::Score {
                model,
                scorer,
                top_k,
                threshold,
            } => {
                let mut described = json!({
                    "kind": "score",
                    "version": 1,
                    "model": model,
                    "scorer": {"kind": scorer.kind, "name": scorer.name, "revision": scorer.revision},
                    "order": "score_desc",
                });
                if let Some(top_k) = top_k {
                    described["top_k"] = json!(top_k);
                    described["ties"] = json!("record_id_ascending");
                }
                if let Some(threshold) = threshold {
                    described["threshold"] = json!(threshold);
                    described["rule"] = json!("score >= threshold");
                }
                described
            }
            Producer::Filter {
                syntax,
                query,
                case_insensitive,
            } => {
                // The set keeps the exact query; a result shows at most this much of
                // it and names the whole by its length and hash.
                let (shown, clipped) = crate::service::wire::display(query, MAX_QUERY_SHOWN_BYTES);
                json!({
                    "kind": "filter",
                    "version": 1,
                    "syntax": syntax,
                    "query": shown,
                    "query_bytes": query.len(),
                    "query_sha256": l2d_core::input::content_sha256(query.as_bytes()),
                    "query_clipped": clipped,
                    "case_insensitive": case_insensitive,
                })
            }
            Producer::Expression { expr } => json!({"kind": "expression", "expr": expr}),
            Producer::Membership {
                name,
                content_sha256,
                bytes,
            } => json!({
                "kind": "membership",
                "version": 1,
                "ref": name,
                "content_sha256": content_sha256,
                "bytes": bytes,
            }),
            Producer::Pattern {
                refinement,
                revision,
                pattern,
            } => json!({
                "kind": "filter",
                "version": 1,
                "syntax": "pattern",
                "refinement": refinement,
                "refinement_revision": revision,
                "pattern": pattern,
            }),
            Producer::Neighbours { described }
            | Producer::Venn { described, .. }
            | Producer::Issued { described, .. }
            | Producer::Occurrence { described, .. } => described.clone(),
            Producer::Allocation { spec } => {
                let mut described = spec.clone();
                described["kind"] = json!("allocation");
                described
            }
            Producer::Retained { described, .. } => described.clone(),
        }
    }

    pub fn held_bytes(&self) -> u64 {
        (match self {
            Producer::Score { model, scorer, .. } => {
                model.capacity()
                    + scorer.kind.capacity()
                    + scorer.name.capacity()
                    + scorer.revision.capacity()
            }
            Producer::Filter { query, .. } => query.capacity(),
            // A parsed tree takes several times its text.
            Producer::Expression { expr } => 16 * expr.to_string().len(),
            Producer::Membership {
                name,
                content_sha256,
                ..
            } => name.capacity() + content_sha256.capacity(),
            Producer::Pattern {
                refinement,
                revision,
                ..
            } => refinement.capacity() + revision.capacity(),
            // As an expression: a parsed tree takes several times its text.
            Producer::Neighbours { described } | Producer::Issued { described, .. } => {
                16 * described.to_string().len()
            }
            Producer::Venn {
                described,
                scorer_revision,
            } => 16 * described.to_string().len() + scorer_revision.capacity(),
            Producer::Allocation { spec } => 16 * spec.to_string().len(),
            Producer::Occurrence { described, filter } => {
                16 * described.to_string().len() + filter.held_bytes() as usize
            }
            Producer::Retained {
                described,
                origin,
                judged,
            } => {
                16 * described.to_string().len()
                    + 16 * origin.describe().to_string().len()
                    + judged
                        .as_ref()
                        .map_or(0, |judged| judged.held_bytes() as usize)
            }
        }) as u64
    }
}
