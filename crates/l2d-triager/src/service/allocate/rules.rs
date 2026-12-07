//! The rules of a budget: one list, which a request and the saved request of a reopened
//! final work set are both read by, each finding the sets it names its own way.

use serde_json::Value;

use super::super::membership::Expr;
use super::super::wire::{self, Fault};
use super::{MAX_KEYS, MAX_POOLS, MAX_SLOTS, OrderKey, Pool};

/// A `score_desc` key as a pool's order states it.
pub(crate) enum ScoreKey<'a> {
    /// `"score_desc"`: the scores of the one scorer the named sets reach.
    Bare,
    /// `{"score_desc": NAME}`; a name that is no string is empty.
    Named(&'a str),
}

/// How the sets a budget names are found: by the names of a request, or by the handles
/// of a saved one.
pub(crate) trait Resolve {
    /// Why a set the budget names is not found.
    type Error;

    /// The population a pool's `from` states.
    fn population(&self, from: &Value) -> Result<Expr, Self::Error>;

    /// The place, among the score sets the orders read, of the one `key` names.
    fn score(&mut self, key: ScoreKey<'_>) -> Result<usize, Self::Error>;
}

/// Why a budget does not read.
pub(crate) enum Refusal<E> {
    /// It breaks a rule of a budget.
    Rule(Fault),
    /// A set it names is not found.
    Unresolved(E),
}

impl<E> From<Fault> for Refusal<E> {
    fn from(fault: Fault) -> Self {
        Self::Rule(fault)
    }
}

impl Refusal<Fault> {
    /// The fault a request is refused with, whichever way it does not read.
    pub(crate) fn into_fault(self) -> Fault {
        match self {
            Self::Rule(fault) | Self::Unresolved(fault) => fault,
        }
    }
}

/// Reads `budget` by the rules of a budget, every set it names found by `sets`: the
/// total and the pools with their limits, populations, orders and seeds.
///
/// The budget is an object of `total` (1 to [`MAX_SLOTS`]), `duplicate_rule`
/// (`first_pool_wins`), `shortfall` (`leave_unfilled`) and `pools` (1 to [`MAX_POOLS`]),
/// and nothing else. A pool is an object of `name` (1 to 32 lower-case letters, digits
/// or '_', starting with a letter, no two the same), `limit` (1 to `total`), `from`,
/// `order` (1 to [`MAX_KEYS`] keys, no kind twice, the last `record_id_ascending`) and,
/// exactly when it orders by `seeded_hash`, `seed` (a whole number), and nothing else.
/// The limits add up to `total`. The first rule broken is the one stated.
pub(crate) fn read_budget<R: Resolve>(
    budget: &Value,
    sets: &mut R,
) -> Result<(u64, Vec<Pool>), Refusal<R::Error>> {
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
        ))
        .into());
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
    if fields.get("duplicate_rule").and_then(Value::as_str) != Some("first_pool_wins") {
        return Err(Fault::invalid(
            "`budget.duplicate_rule` is `first_pool_wins`: an original takes one slot, \
             in the first pool that reaches it",
        )
        .into());
    }
    if fields.get("shortfall").and_then(Value::as_str) != Some("leave_unfilled") {
        return Err(Fault::invalid(
            "`budget.shortfall` is `leave_unfilled`: a pool whose population runs short \
             leaves its slots unused, nothing is reassigned",
        )
        .into());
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
    let mut sum = 0u64;
    for (at, pool) in listed.iter().enumerate() {
        let pool = read_pool(at, pool, total, &pools, sets)?;
        sum += pool.limit;
        pools.push(pool);
    }
    if sum != total {
        return Err(Fault::invalid(format!(
            "the limits of `budget.pools` add up to {sum} and `budget.total` is {total}; every \
             review slot belongs to exactly one pool"
        ))
        .into());
    }
    Ok((total, pools))
}

/// Reads the pool at `at` of a budget of `total` slots, after the pools `known`.
fn read_pool<R: Resolve>(
    at: usize,
    pool: &Value,
    total: u64,
    known: &[Pool],
    sets: &mut R,
) -> Result<Pool, Refusal<R::Error>> {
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
        ))
        .into());
    }
    let name = fields
        .get("name")
        .and_then(Value::as_str)
        .filter(|name| {
            (1..=32).contains(&name.len())
                && name.as_bytes()[0].is_ascii_lowercase()
                && name
                    .bytes()
                    .all(|byte| byte.is_ascii_lowercase() || byte.is_ascii_digit() || byte == b'_')
        })
        .ok_or_else(|| {
            Fault::invalid(format!(
                "`budget.pools[{at}].name` is 1 to 32 lower-case letters, digits or '_' and \
                 starts with a letter"
            ))
        })?;
    if known.iter().any(|known| known.name == name) {
        return Err(Fault::invalid(format!(
            "the pool `{name}` is named twice in `budget.pools`"
        ))
        .into());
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
    let from = fields
        .get("from")
        .ok_or_else(|| Fault::invalid(format!("`budget.pools[{at}].from` is required")))?;
    let from = sets.population(from).map_err(Refusal::Unresolved)?;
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
                OrderKey::ScoreDesc(sets.score(ScoreKey::Bare).map_err(Refusal::Unresolved)?)
            }
            Value::Object(named) if named.len() == 1 && named.contains_key("score_desc") => {
                let name = named["score_desc"].as_str().unwrap_or_default();
                let key = ScoreKey::Named(name);
                OrderKey::ScoreDesc(sets.score(key).map_err(Refusal::Unresolved)?)
            }
            _ => {
                return Err(Fault::invalid(format!(
                    "an order key of `budget.pools[{at}]` is `score_desc`, \
                     {{\"score_desc\": NAME}}, `seeded_hash` or `record_id_ascending`"
                ))
                .into());
            }
        };
        let same_kind =
            |known: &OrderKey| std::mem::discriminant(known) == std::mem::discriminant(&parsed);
        if order.iter().any(same_kind) {
            return Err(
                Fault::invalid(format!("`budget.pools[{at}].order` names a key twice")).into(),
            );
        }
        order.push(parsed);
    }
    if order.last() != Some(&OrderKey::RecordIdAscending) {
        return Err(Fault::invalid(format!(
            "`budget.pools[{at}].order` ends with `record_id_ascending`, the tie rule that \
             makes every order total"
        ))
        .into());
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
            ))
            .into());
        }
        (Some(_), false) => {
            return Err(Fault::invalid(format!(
                "`budget.pools[{at}].seed` is taken only with the order key `seeded_hash`"
            ))
            .into());
        }
        (None, false) => None,
    };
    Ok(Pool {
        name: name.to_string(),
        limit,
        from,
        order,
        seed,
    })
}
