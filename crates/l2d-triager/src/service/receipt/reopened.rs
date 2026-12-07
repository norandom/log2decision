//! What a reopened set is made of: the result of a selection or view, the producer it
//! keeps, and the allocation of a final work set.

use std::sync::Arc;

use l2d_core::L2dError;
use serde_json::{Value, json};

use super::super::allocate::{
    ALLOCATION_RULE, Allocation, OrderKey, Pool, PoolOutcome, Slot, describe_request,
};
use super::super::membership::{Expr, Tally, check_names};
use super::super::ops;
use super::super::state::{Origin, Population, Producer, Set, SetKind, Snapshot};
use super::super::wire::{self, VERSION};
use super::damaged;
use super::reopen_header::is_handle;

/// A reopened selection or view, as its result states it.
pub(super) struct ReopenedSet<'a> {
    /// The handle it is reopened under.
    pub(super) handle: &'a str,
    /// A selection or a view.
    pub(super) kind: SetKind,
    /// The reopened snapshot it belongs to.
    pub(super) snapshot: &'a Snapshot,
    /// What it was made in: the snapshot or its parent set.
    pub(super) population: &'a Population,
    /// What made it, as the receipt retained it.
    pub(super) producer: &'a Producer,
    /// Its counts, as reopened.
    pub(super) tally: &'a Tally,
    /// Its revision, as reopened.
    pub(super) revision: &'a str,
    /// Its coverage as the receipt states it of the saved set.
    pub(super) coverage: &'a Value,
}

impl ReopenedSet<'_> {
    /// The result of the set; `saved_from` names the receipt and the set it was saved as.
    pub(super) fn result(&self, saved_from: Value) -> String {
        let Self {
            handle,
            kind,
            snapshot,
            population,
            producer,
            tally,
            revision,
            coverage,
        } = *self;
        let mut result = json!({
            "v": VERSION,
            "status": "ready",
            "kind": kind.name(),
            "snapshot": snapshot.handle,
            "scope": population.handle(),
            "producer": producer.describe(),
            "revision": revision,
            "counts": tally.counts(),
            "occurrence_counts": tally.occurrence_counts(),
            "coverage": ops::coverage(tally, "not_retained_or_not_evaluated"),
            "saved_coverage": coverage,
            "retained_from": saved_from,
            "evidence": {"tool": "triager_inspect", "handle": handle, "views": ["records", "evidence"]},
            "cost": {"archive_scans": 0, "rows_scored": 0, "response_bytes": 0},
        });
        match kind {
            SetKind::View => {
                result["view"] = json!(handle);
                result["parent"] = json!(population.handle());
            }
            _ => result["set"] = json!(handle),
        }
        wire::with_response_bytes(result)
    }
}

/// The sets a reopened set was made from, as its receipt names them and as they are
/// reopened, and the population it is reopened in.
pub(super) struct ReopenedInputs<'a> {
    /// The inputs of the set as the header lists them: their handles when saved, each
    /// one of a set listed before it.
    pub(super) saved: &'a Value,
    /// The same inputs reopened, in the same order; the operands of an allocation are
    /// the first of them.
    pub(super) inputs: &'a [Arc<Set>],
    /// The parent the set was made in as the header lists it: a set's handle, or null
    /// for the snapshot.
    pub(super) parent: &'a Value,
    /// The handle of the population the set is reopened in.
    pub(super) population: &'a str,
}

impl ReopenedInputs<'_> {
    /// The handles of the inputs as the header lists them, as many as `inputs`.
    fn saved(&self) -> Vec<&str> {
        self.saved
            .as_array()
            .map(|inputs| inputs.iter().filter_map(Value::as_str).collect())
            .unwrap_or_default()
    }

    /// The handle under which the input at `index` is reopened.
    fn reopened(&self, index: usize) -> Value {
        json!(self.inputs[index].handle)
    }

    /// The producer of the reopened set, as the receipt describes it in `saved`, naming
    /// the sets of this session. A view's expression and a final work set's request
    /// name sets, each by its place among the set's saved inputs, and the set reopened
    /// at that place takes it; a final work set states the request of its `allocation`,
    /// whose `spec` the receipt states. Every other producer names no set and is kept
    /// as saved, as is a description that does not read as a save writes it, such as
    /// one an earlier session stated: the recipe of its save says that it cannot be
    /// replayed.
    pub(super) fn producer(
        &self,
        saved: &Value,
        origin: &Origin,
        allocation: Option<(&Value, &Allocation)>,
    ) -> Value {
        let renamed = match (origin, allocation) {
            (Origin::Expression, _) => self.expression(saved),
            (Origin::Allocation, Some((spec, allocation))) if states(saved, spec) => {
                let mut described = allocation.spec.clone();
                described["kind"] = json!("allocation");
                Some(described)
            }
            _ => None,
        };
        renamed.unwrap_or_else(|| saved.clone())
    }

    /// A view's producer, `{"kind": "expression", "expr": ...}`, naming the reopened
    /// inputs; `None` when it does not read over the saved ones. A parsed expression
    /// is described again as it was read, so one that reads is as a save writes it.
    fn expression(&self, saved: &Value) -> Option<Value> {
        let fields = saved.as_object().filter(|fields| fields.len() == 2)?;
        if fields.get("kind")?.as_str() != Some("expression") {
            return None;
        }
        let expr = Expr::parse(fields.get("expr")?, &self.saved()).ok()?;
        let renamed = expr.describe(&|index| self.reopened(index));
        Some(json!({"kind": "expression", "expr": renamed}))
    }
}

/// Whether `described` is the producer of a final work set whose request is `spec`:
/// the request and its kind, as a save writes them.
fn states(described: &Value, spec: &Value) -> bool {
    let (Some(described), Some(spec)) = (described.as_object(), spec.as_object()) else {
        return false;
    };
    described.len() == spec.len() + 1
        && described.get("kind").and_then(Value::as_str) == Some("allocation")
        && spec
            .iter()
            .all(|(field, value)| described.get(field) == Some(value))
}

/// The allocation of a reopened final work set: the request, the pools and their
/// counts from the header, the slots from the rows.
///
/// The request is read as a save writes it, every set it names by its place: an
/// operand by its place among the operands, which are the first inputs of the final
/// set, a score set by its place among the inputs. It is then stated again with the
/// sets reopened at those places and the population the set is reopened in, so that a
/// save writes it beside the operands' handles of this session. No string of it is
/// taken for a set by its text alone.
pub(super) fn rebuild_allocation(
    block: &Value,
    over: &ReopenedInputs<'_>,
    mut slots: Vec<(usize, Slot)>,
    slot_count: usize,
) -> Result<Allocation, L2dError> {
    let inputs = over.inputs;
    let saved = over.saved();
    let spec = &block["spec"];
    // A save writes a name for every operand: the keys of the request's `sets`, so
    // every one a name a request takes and no two the same.
    let unlike = || damaged("the allocation's operands are not those of its sets");
    let (operand_handles, names) = strings(&block["operands"])
        .zip(strings(&block["names"]))
        .filter(|(operands, names)| operands.len() == names.len() && names.len() <= inputs.len())
        .ok_or_else(unlike)?;
    let names: Vec<String> = names.into_iter().map(str::to_string).collect();
    if check_names(names.iter(), names.len()).is_err()
        || (1..names.len()).any(|at| names[..at].contains(&names[at]))
    {
        return Err(unlike());
    }
    // The operands are the first inputs, in the order the expressions index them.
    if !saved.starts_with(&operand_handles) {
        return Err(damaged(
            "the allocation's operands are not the first inputs of its work set",
        ));
    }
    let operands: Vec<Arc<Set>> = inputs[..operand_handles.len()].to_vec();
    let expr = Expr::parse(&spec["expr"], &operand_handles)
        .map_err(|_| damaged("the allocation's expression does not read"))?;
    let listed = spec["budget"]["pools"]
        .as_array()
        .ok_or_else(|| damaged("the allocation lists no pools"))?;
    let counted = block["pools"]
        .as_array()
        .filter(|pools| pools.len() == listed.len())
        .ok_or_else(|| damaged("the allocation's pools and their counts disagree"))?;
    let mut pools = Vec::with_capacity(listed.len());
    let mut outcomes = Vec::with_capacity(listed.len());
    // Where the score sets the orders read are among the inputs.
    let mut scores: Vec<usize> = Vec::new();
    for (pool, counts) in listed.iter().zip(counted) {
        let keys = pool["order"]
            .as_array()
            .ok_or_else(|| damaged("a pool has no order"))?;
        let mut order = Vec::with_capacity(keys.len());
        for key in keys {
            order.push(
                order_key(key, &saved, &mut scores)
                    .ok_or_else(|| damaged("a pool's order does not read"))?,
            );
        }
        let pair = |value: &Value| -> (u64, u64) {
            (
                value["distinct_originals"].as_u64().unwrap_or(0),
                value["occurrences"].as_u64().unwrap_or(0),
            )
        };
        let name = pool["name"].as_str().unwrap_or_default().to_string();
        pools.push(Pool {
            name: name.clone(),
            limit: pool["limit"].as_u64().unwrap_or(0),
            from: Expr::parse(&pool["from"], &operand_handles)
                .map_err(|_| damaged("a pool's population does not read"))?,
            order,
            seed: pool["seed"].as_u64(),
        });
        outcomes.push(PoolOutcome {
            name,
            limit: counts["limit"].as_u64().unwrap_or(0),
            selected: counts["selected"].as_u64().unwrap_or(0),
            eligible: pair(&counts["eligible"]),
            taken_elsewhere: counts["taken_by_other_pools"].as_u64().unwrap_or(0),
            deferred: pair(&counts["deferred"]),
            outside_candidate: counts["outside_candidate"].as_u64().unwrap_or(0),
        });
    }
    if slots.len() != slot_count {
        return Err(damaged(
            "the rows hold another number of slots than the work set",
        ));
    }
    slots.sort_unstable_by_key(|(index, _)| *index);
    if slots
        .iter()
        .enumerate()
        .any(|(at, (index, slot))| *index != at || slot.pool as usize >= pools.len())
    {
        return Err(damaged("the slots of the work set are not one each"));
    }
    // A result states what each pool and the budget leave unused, and what the pools
    // drew outside the candidate: a pool selects no more than its limit, the budget
    // holds every slot, and the draws add up.
    let total = spec["budget"]["total"].as_u64().unwrap_or(0);
    if slots.len() as u64 > total
        || outcomes
            .iter()
            .any(|outcome| outcome.selected > outcome.limit)
        || outcomes
            .iter()
            .try_fold(0u64, |sum, outcome| {
                sum.checked_add(outcome.outside_candidate)
            })
            .is_none()
    {
        return Err(damaged("the allocation's pools and their counts disagree"));
    }
    if !as_saved(spec, total, &pools, over.parent) {
        return Err(damaged(
            "the allocation's request is not as a save writes it",
        ));
    }
    let slots: Vec<Slot> = slots.into_iter().map(|(_, slot)| slot).collect();
    let mut by_row: Vec<(u64, u32)> = slots
        .iter()
        .enumerate()
        .map(|(index, slot)| (slot.row, index as u32))
        .collect();
    by_row.sort_unstable();
    let pair = |value: &Value| -> (u64, u64) {
        (
            value["distinct_originals"].as_u64().unwrap_or(0),
            value["occurrences"].as_u64().unwrap_or(0),
        )
    };
    // As read, so it is the saved request with the sets of this session in its places.
    let spec = describe_request(
        over.population,
        &expr,
        total,
        &pools,
        &|index| over.reopened(index),
        &|at| over.reopened(scores[at]),
    );
    Ok(Allocation {
        total,
        spec,
        names,
        operands,
        expr,
        pools,
        outcomes,
        slots,
        by_row,
        candidate: pair(&block["candidate"]),
        candidate_unknown: pair(&block["candidate"]["not_evaluated"]),
        deferred: pair(&block["deferred"]),
    })
}

/// The strings of `listed`; `None` when it is no array or holds another value.
fn strings(listed: &Value) -> Option<Vec<&str>> {
    listed.as_array()?.iter().map(Value::as_str).collect()
}

/// The key of a pool's order that `key` states as a save writes it: `seeded_hash`,
/// `record_id_ascending`, or `{"score_desc": HANDLE}` with the handle of one of the
/// `saved` inputs, whose place it takes among `scores`.
fn order_key(key: &Value, saved: &[&str], scores: &mut Vec<usize>) -> Option<OrderKey> {
    match key {
        Value::String(key) if key == "seeded_hash" => Some(OrderKey::SeededHash),
        Value::String(key) if key == "record_id_ascending" => Some(OrderKey::RecordIdAscending),
        Value::Object(fields) if fields.len() == 1 => {
            let handle = fields.get("score_desc")?.as_str()?;
            let at = saved.iter().position(|input| *input == handle)?;
            let index = match scores.iter().position(|known| *known == at) {
                Some(index) => index,
                None => {
                    scores.push(at);
                    scores.len() - 1
                }
            };
            Some(OrderKey::ScoreDesc(index))
        }
        _ => None,
    }
}

/// Whether `spec` is the request `total` and `pools` state, as a save writes it: the
/// fields a save writes and no other, its fixed words, its figures as read, and as its
/// scope the `parent` the set was made in, or a snapshot. Its expressions and order
/// keys were read from it, and an expression or key that reads is as a save writes it;
/// so `spec` is what [`describe_request`] states of these parts with the saved handles.
fn as_saved(spec: &Value, total: u64, pools: &[Pool], parent: &Value) -> bool {
    fn fields(value: &Value, names: &[&str]) -> bool {
        value.as_object().is_some_and(|fields| {
            fields.len() == names.len() && names.iter().all(|name| fields.contains_key(*name))
        })
    }
    const POOL: [&str; 5] = ["name", "limit", "from", "order", "seed"];
    let budget = &spec["budget"];
    let listed = budget["pools"].as_array().map_or(&[][..], Vec::as_slice);
    fields(spec, &["mode", "scope", "expr", "budget", "rule"])
        && spec["mode"] == "allocate"
        && spec["rule"] == ALLOCATION_RULE
        && match parent.as_str() {
            Some(parent) => spec["scope"] == parent,
            None => spec["scope"]
                .as_str()
                .is_some_and(|scope| is_handle("snap", scope)),
        }
        && fields(budget, &["total", "duplicate_rule", "shortfall", "pools"])
        && budget["total"] == total
        && budget["duplicate_rule"] == "first_pool_wins"
        && budget["shortfall"] == "leave_unfilled"
        && listed.len() == pools.len()
        && listed.iter().zip(pools).all(|(saved, pool)| {
            let seeded = pool.seed.is_some();
            fields(saved, &POOL[..if seeded { 5 } else { 4 }])
                && saved["name"] == pool.name.as_str()
                && saved["limit"] == pool.limit
                && pool.seed.is_none_or(|seed| saved["seed"] == seed)
        })
}
