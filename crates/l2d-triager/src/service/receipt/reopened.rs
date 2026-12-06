//! What a reopened set is made of: the result of a selection or view, and the
//! allocation of a final work set.

use std::sync::Arc;

use l2d_core::L2dError;
use serde_json::{Value, json};

use super::super::allocate::{Allocation, OrderKey, Pool, PoolOutcome, Slot};
use super::super::membership::{Expr, Tally};
use super::super::ops;
use super::super::state::{Population, Producer, Set, SetKind, Snapshot};
use super::super::wire::{self, VERSION};
use super::damaged;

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

/// The allocation of a reopened final work set: the request, the pools and their
/// counts from the header, the slots from the rows.
pub(super) fn rebuild_allocation(
    block: &Value,
    inputs: &[Arc<Set>],
    mut slots: Vec<(usize, Slot)>,
    slot_count: usize,
) -> Result<Allocation, L2dError> {
    let spec = block["spec"].clone();
    let operand_handles: Vec<&str> = block["operands"]
        .as_array()
        .map(|handles| handles.iter().filter_map(Value::as_str).collect())
        .unwrap_or_default();
    let names: Vec<String> = block["names"]
        .as_array()
        .map(|names| {
            names
                .iter()
                .filter_map(|name| name.as_str().map(str::to_string))
                .collect()
        })
        .unwrap_or_default();
    if operand_handles.len() != names.len() || operand_handles.len() > inputs.len() {
        return Err(damaged(
            "the allocation's operands are not those of its sets",
        ));
    }
    // The operands are the first inputs, in the order the expressions index them.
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
    for (pool, counts) in listed.iter().zip(counted) {
        let order = pool["order"]
            .as_array()
            .ok_or_else(|| damaged("a pool has no order"))?
            .iter()
            .map(|key| match key.as_str() {
                Some("seeded_hash") => Some(OrderKey::SeededHash),
                Some("record_id_ascending") => Some(OrderKey::RecordIdAscending),
                _ => key
                    .get("score_desc")
                    .and_then(Value::as_str)
                    .map(|_| OrderKey::ScoreDesc(0)),
            })
            .collect::<Option<Vec<_>>>()
            .ok_or_else(|| damaged("a pool's order does not read"))?;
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
    Ok(Allocation {
        total: spec["budget"]["total"].as_u64().unwrap_or(0),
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
