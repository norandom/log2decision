//! The budget of a request: the score sets its orders read, its pools resolved, and the
//! canonical request.

use std::sync::Arc;

use serde_json::{Value, json};

use super::super::membership::Expr;
use super::super::state::{Origin, Producer, Set};
use super::super::wire::{self, Fault};
use super::rules::{Refusal, Resolve, ScoreKey, read_budget};
use super::{ALLOCATION_RULE, AllocateTask, OrderKey, Pool, key_name};

/// Whether `set` keeps the scores of a frozen scorer, as a `score_desc` key reads them.
pub(crate) fn keeps_scores(set: &Set) -> bool {
    set.scores.is_some()
        && matches!(
            &set.producer,
            Producer::Score { .. }
                | Producer::Retained {
                    origin: Origin::Score { .. },
                    ..
                }
        )
}

/// The score sets a set was made from: itself, the sets of a view's expression or an
/// allocation, and what they were made from; each table once, in the order found.
pub(crate) fn score_sources(set: &Arc<Set>, found: &mut Vec<Arc<Set>>, depth: usize) {
    if depth > 16 {
        return;
    }
    if keeps_scores(set) {
        let table = set.scores.as_ref().map(Arc::as_ptr);
        if !found
            .iter()
            .any(|known| known.scores.as_ref().map(Arc::as_ptr) == table)
        {
            found.push(set.clone());
        }
        return;
    }
    for input in &set.inputs {
        score_sources(input, found, depth + 1);
    }
}

/// A budget as a request states it: the total, the pools and the score sets their
/// orders read.
pub(crate) type Budget = (u64, Vec<Pool>, Vec<Arc<Set>>);

/// Reads the `budget` of an allocation request over the named `sets` by the rules of a
/// budget ([`read_budget`]): the pools with their populations, limits and orders, and
/// the score sets their orders read.
pub(crate) fn parse_budget(
    budget: &Value,
    names: &[&str],
    sets: &[(String, Arc<Set>)],
) -> Result<Budget, Fault> {
    let mut request = RequestSets {
        names,
        sets,
        scores: Vec::new(),
    };
    let (total, pools) = read_budget(budget, &mut request).map_err(Refusal::into_fault)?;
    Ok((total, pools, request.scores))
}

/// The sets of a request by its names: a pool's population over the named sets, and a
/// score key by the score set it names or, bare, the one the named sets reach.
struct RequestSets<'a> {
    names: &'a [&'a str],
    sets: &'a [(String, Arc<Set>)],
    /// The score sets the orders read, each once, in the order first read.
    scores: Vec<Arc<Set>>,
}

impl Resolve for RequestSets<'_> {
    type Error = Fault;

    fn population(&self, from: &Value) -> Result<Expr, Fault> {
        Expr::parse(from, self.names)
    }

    fn score(&mut self, key: ScoreKey<'_>) -> Result<usize, Fault> {
        let sets = self.sets;
        match key {
            ScoreKey::Bare => {
                let mut found = Vec::new();
                for (_, set) in sets {
                    score_sources(set, &mut found, 0);
                }
                match found.as_slice() {
                    [set] => Ok(score_index(&mut self.scores, set)),
                    [] => Err(Fault::invalid(
                        "`score_desc` orders by the scores of a score set, and none of \
                         `sets` is one or was composed from one; name a score set in \
                         `sets` and order by {\"score_desc\": NAME}",
                    )),
                    _ => Err(Fault::invalid(
                        "`score_desc` is ambiguous: `sets` reach the scores of more \
                         than one scorer; order by {\"score_desc\": NAME} with a score \
                         set of `sets`",
                    )),
                }
            }
            ScoreKey::Named(name) => {
                let set = sets
                    .iter()
                    .find(|(known, _)| known == name)
                    .map(|(_, set)| set)
                    .filter(|set| keeps_scores(set))
                    .ok_or_else(|| {
                        Fault::invalid(format!(
                            "`{{\"score_desc\": \"{}\"}}` names no score set of `sets`",
                            wire::clip(name, 64).0
                        ))
                    })?;
                Ok(score_index(&mut self.scores, set))
            }
        }
    }
}

fn score_index(scores: &mut Vec<Arc<Set>>, set: &Arc<Set>) -> usize {
    match scores.iter().position(|known| Arc::ptr_eq(known, set)) {
        Some(at) => at,
        None => {
            scores.push(set.clone());
            scores.len() - 1
        }
    }
}

/// The canonical request: every name replaced by its handle, as the handle of the
/// final set is derived from it and a receipt records it.
pub(crate) fn canonical(task: &AllocateTask) -> Value {
    describe_request(
        task.scope.handle(),
        &task.expr,
        task.total,
        &task.pools,
        &|index| json!(task.sets[index].1.handle),
        &|at| json!(task.scores[at].handle),
    )
}

/// The canonical request over the population `scope`, with every operand an expression
/// indexes named by `operand` and every score set a `score_desc` key indexes by
/// `score`: what [`canonical`] states of a request, and a reopened allocation of the
/// sets it is reopened as.
pub(crate) fn describe_request(
    scope: &str,
    expr: &Expr,
    total: u64,
    pools: &[Pool],
    operand: &impl Fn(usize) -> Value,
    score: &impl Fn(usize) -> Value,
) -> Value {
    let pools: Vec<Value> = pools
        .iter()
        .map(|pool| {
            let order: Vec<Value> = pool
                .order
                .iter()
                .map(|key| match key {
                    OrderKey::ScoreDesc(at) => json!({"score_desc": score(*at)}),
                    other => key_name(*other),
                })
                .collect();
            let mut described = json!({
                "name": pool.name,
                "limit": pool.limit,
                "from": pool.from.describe(operand),
                "order": order,
            });
            if let Some(seed) = pool.seed {
                described["seed"] = json!(seed);
            }
            described
        })
        .collect();
    json!({
        "mode": "allocate",
        "scope": scope,
        "expr": expr.describe(operand),
        "budget": {
            "total": total,
            "duplicate_rule": "first_pool_wins",
            "shortfall": "leave_unfilled",
            "pools": pools,
        },
        "rule": ALLOCATION_RULE,
    })
}
