//! The budget of a request: the score sets its orders read, its pools resolved, and the
//! canonical request.

use std::sync::Arc;

use serde_json::{Value, json};

use super::super::membership::Expr;
use super::super::state::{Origin, Producer, Set};
use super::super::wire::{self, Fault};
use super::{
    ALLOCATION_RULE, AllocateTask, MAX_KEYS, MAX_POOLS, MAX_SLOTS, OrderKey, Pool, key_name,
};

/// Whether `set` keeps the scores of a frozen scorer, as a `score_desc` key reads them.
fn keeps_scores(set: &Set) -> bool {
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

/// Reads the `budget` of an allocation request over the named `sets`: the pools with
/// their populations, limits and orders, and the score sets their orders read.
pub(crate) fn parse_budget(
    budget: &Value,
    names: &[&str],
    sets: &[(String, Arc<Set>)],
) -> Result<Budget, Fault> {
    let fields = budget.as_object().ok_or_else(|| {
        Fault::invalid(
            "`budget` is an object with `total`, `duplicate_rule`, `shortfall` and `pools`",
        )
    })?;
    if let Some(field) = fields
        .keys()
        .find(|field| !["total", "duplicate_rule", "shortfall", "pools"].contains(&field.as_str()))
    {
        return Err(Fault::invalid(format!(
            "`budget.{}` is no argument here; the arguments are total, duplicate_rule, \
             shortfall, pools (every review slot belongs to a named pool)",
            wire::clip(field, 64).0
        )));
    }
    let total = fields
        .get("total")
        .and_then(Value::as_u64)
        .filter(|total| (1..=MAX_SLOTS).contains(total))
        .ok_or_else(|| {
            Fault::invalid(format!(
                "`budget.total` is a whole number from 1 to {MAX_SLOTS}"
            ))
        })?;
    match fields.get("duplicate_rule").and_then(Value::as_str) {
        Some("first_pool_wins") => {}
        _ => {
            return Err(Fault::invalid(
                "`budget.duplicate_rule` is `first_pool_wins`: an original takes one slot, \
                 in the first pool that reaches it",
            ));
        }
    }
    match fields.get("shortfall").and_then(Value::as_str) {
        Some("leave_unfilled") => {}
        _ => {
            return Err(Fault::invalid(
                "`budget.shortfall` is `leave_unfilled`: a pool whose population runs short \
                 leaves its slots unused, nothing is reassigned",
            ));
        }
    }
    let listed = fields
        .get("pools")
        .and_then(Value::as_array)
        .filter(|pools| (1..=MAX_POOLS).contains(&pools.len()))
        .ok_or_else(|| {
            Fault::invalid(format!(
                "`budget.pools` is a list of 1 to {MAX_POOLS} pools"
            ))
        })?;
    let mut pools: Vec<Pool> = Vec::with_capacity(listed.len());
    let mut scores: Vec<Arc<Set>> = Vec::new();
    let mut sum = 0u64;
    for (at, pool) in listed.iter().enumerate() {
        let fields = pool.as_object().ok_or_else(|| {
            Fault::invalid(format!(
                "`budget.pools[{at}]` is an object with `name`, `limit`, `from`, `order` and, \
                 for `seeded_hash`, `seed`"
            ))
        })?;
        if let Some(field) = fields
            .keys()
            .find(|field| !["name", "limit", "from", "order", "seed"].contains(&field.as_str()))
        {
            return Err(Fault::invalid(format!(
                "`budget.pools[{at}].{}` is no argument here; the arguments are name, limit, \
                 from, order, seed",
                wire::clip(field, 64).0
            )));
        }
        let name = fields
            .get("name")
            .and_then(Value::as_str)
            .filter(|name| {
                (1..=32).contains(&name.len())
                    && name.as_bytes()[0].is_ascii_lowercase()
                    && name.bytes().all(|byte| {
                        byte.is_ascii_lowercase() || byte.is_ascii_digit() || byte == b'_'
                    })
            })
            .ok_or_else(|| {
                Fault::invalid(format!(
                    "`budget.pools[{at}].name` is 1 to 32 lower-case letters, digits or '_' and \
                     starts with a letter"
                ))
            })?;
        if pools.iter().any(|known| known.name == name) {
            return Err(Fault::invalid(format!(
                "the pool `{name}` is named twice in `budget.pools`"
            )));
        }
        let limit = fields
            .get("limit")
            .and_then(Value::as_u64)
            .filter(|limit| (1..=total).contains(limit))
            .ok_or_else(|| {
                Fault::invalid(format!(
                    "`budget.pools[{at}].limit` is a whole number from 1 to `budget.total`"
                ))
            })?;
        sum += limit;
        let from = Expr::parse(
            fields
                .get("from")
                .ok_or_else(|| Fault::invalid(format!("`budget.pools[{at}].from` is required")))?,
            names,
        )?;
        let keys = fields
            .get("order")
            .and_then(Value::as_array)
            .filter(|keys| (1..=MAX_KEYS).contains(&keys.len()))
            .ok_or_else(|| {
                Fault::invalid(format!(
                    "`budget.pools[{at}].order` is a list of 1 to {MAX_KEYS} keys ending with \
                     `record_id_ascending`"
                ))
            })?;
        let mut order = Vec::with_capacity(keys.len());
        for key in keys {
            let parsed = match key {
                Value::String(key) if key == "seeded_hash" => OrderKey::SeededHash,
                Value::String(key) if key == "record_id_ascending" => OrderKey::RecordIdAscending,
                Value::String(key) if key == "score_desc" => {
                    let mut found = Vec::new();
                    for (_, set) in sets {
                        score_sources(set, &mut found, 0);
                    }
                    match found.len() {
                        1 => OrderKey::ScoreDesc(score_index(&mut scores, &found[0])),
                        0 => {
                            return Err(Fault::invalid(
                                "`score_desc` orders by the scores of a score set, and none of \
                                 `sets` is one or was composed from one; name a score set in \
                                 `sets` and order by {\"score_desc\": NAME}",
                            ));
                        }
                        _ => {
                            return Err(Fault::invalid(
                                "`score_desc` is ambiguous: `sets` reach the scores of more \
                                 than one scorer; order by {\"score_desc\": NAME} with a score \
                                 set of `sets`",
                            ));
                        }
                    }
                }
                Value::Object(named) if named.len() == 1 && named.contains_key("score_desc") => {
                    let name = named["score_desc"].as_str().unwrap_or_default();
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
                    OrderKey::ScoreDesc(score_index(&mut scores, set))
                }
                _ => {
                    return Err(Fault::invalid(format!(
                        "an order key of `budget.pools[{at}]` is `score_desc`, \
                         {{\"score_desc\": NAME}}, `seeded_hash` or `record_id_ascending`"
                    )));
                }
            };
            let same_kind =
                |known: &OrderKey| std::mem::discriminant(known) == std::mem::discriminant(&parsed);
            if order.iter().any(same_kind) {
                return Err(Fault::invalid(format!(
                    "`budget.pools[{at}].order` names a key twice"
                )));
            }
            order.push(parsed);
        }
        if order.last() != Some(&OrderKey::RecordIdAscending) {
            return Err(Fault::invalid(format!(
                "`budget.pools[{at}].order` ends with `record_id_ascending`, the tie rule that \
                 makes every order total"
            )));
        }
        let seeded = order.contains(&OrderKey::SeededHash);
        let seed = match (fields.get("seed"), seeded) {
            (Some(seed), true) => Some(seed.as_u64().ok_or_else(|| {
                Fault::invalid(format!(
                    "`budget.pools[{at}].seed` is a whole number of 0 to 2^64 - 1"
                ))
            })?),
            (None, true) => {
                return Err(Fault::invalid(format!(
                    "`budget.pools[{at}]` orders by `seeded_hash` and needs its `seed`"
                )));
            }
            (Some(_), false) => {
                return Err(Fault::invalid(format!(
                    "`budget.pools[{at}].seed` is taken only with the order key `seeded_hash`"
                )));
            }
            (None, false) => None,
        };
        pools.push(Pool {
            name: name.to_string(),
            limit,
            from,
            order,
            seed,
        });
    }
    if sum != total {
        return Err(Fault::invalid(format!(
            "the limits of `budget.pools` add up to {sum} and `budget.total` is {total}; every \
             review slot belongs to exactly one pool"
        )));
    }
    Ok((total, pools, scores))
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
