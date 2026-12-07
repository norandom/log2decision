//! What a receipt retains: the lineage of the saved set, the recipe that makes it
//! again, and the description of every set.

use std::sync::Arc;

use l2d_core::ZipInputSettings;
use serde_json::{Map, Value, json};

use super::super::membership::Expr;
use super::super::state::{Origin, Producer, Set, SetKind, Snapshot};
use super::super::wire::Fault;
use super::{MAX_SETS, MAX_STEP_BYTES};

// --- What a receipt retains ------------------------------------------------------------

/// The saved set, the sets the request names beside it and every set they were made
/// from, each after what it was made from: its parent population and its inputs.
/// Refused when they are more than a receipt retains.
pub(crate) fn lineage(set: &Arc<Set>, beside: &[Arc<Set>]) -> Result<Vec<Arc<Set>>, Fault> {
    fn visit(set: &Arc<Set>, found: &mut Vec<Arc<Set>>, depth: usize) -> Result<(), Fault> {
        if found.iter().any(|known| Arc::ptr_eq(known, set)) {
            return Ok(());
        }
        if depth > 32 {
            return Err(Fault::refused(
                "the saved set was made from too deep a lineage",
            ));
        }
        if let Some(parent) = &set.parent {
            visit(parent, found, depth + 1)?;
        }
        for input in &set.inputs {
            visit(input, found, depth + 1)?;
        }
        if !found.iter().any(|known| Arc::ptr_eq(known, set)) {
            found.push(set.clone());
        }
        Ok(())
    }
    let mut found = Vec::new();
    for named in beside {
        visit(named, &mut found, 0)?;
    }
    visit(set, &mut found, 0)?;
    if found.len() > MAX_SETS {
        return Err(Fault::refused(format!(
            "the saved set was made from {} sets, and a receipt retains at most {MAX_SETS}; \
             compose a view of fewer operands and save it",
            found.len()
        )));
    }
    if let Some(other) = found
        .iter()
        .find(|known| known.kind == SetKind::Final && !Arc::ptr_eq(known, set))
    {
        return Err(Fault::refused(format!(
            "a receipt retains one allocation, that of the saved set, and `{}` is another \
             final work set it was made from; save that final work set itself",
            other.handle
        )));
    }
    Ok(found)
}

/// The tool calls that make `lineage` again from the source, with names bound in
/// place of handles, or why that cannot be done.
pub(super) fn recipe(
    snapshot: &Snapshot,
    lineage: &[Arc<Set>],
    saved_at: usize,
    named: &[(String, String)],
    private_local: bool,
) -> Result<Vec<Value>, String> {
    let source: Value = serde_json::from_str(&snapshot.result)
        .ok()
        .and_then(|result: Value| result.get("source").cloned())
        .ok_or("the snapshot states no source")?;
    let mut opened = Map::new();
    if let Some(name) = source.get("ref").and_then(Value::as_str) {
        opened.insert("ref".into(), json!(name));
    } else if source.get("path").is_some() && private_local && snapshot.retained.is_none() {
        opened.insert("path".into(), json!(snapshot.path.to_string_lossy()));
    } else {
        return Err(
            "the source was opened by its path, and a recipe names a host path only \
                    under the private-local profile"
                .into(),
        );
    }
    if let Some(entries) = source.get("entries")
        && entries
            .as_array()
            .is_some_and(|entries| !entries.is_empty())
    {
        opened.insert("entries".into(), entries.clone());
    }
    if let Some(bytes) = source.get("max_record_bytes")
        && *bytes != json!(l2d_core::zip_input::MAX_RECORD_BYTES)
        && *bytes != json!(ZipInputSettings::default().max_record_bytes)
    {
        opened.insert("max_record_bytes".into(), bytes.clone());
    }
    let mut steps = vec![json!({
        "tool": "triager_open",
        "args": {"v": 1, "source": opened},
        "bind": {"S": "snapshot"},
    })];
    let name_of = |set: &Arc<Set>| -> String {
        let at = lineage
            .iter()
            .position(|known| Arc::ptr_eq(known, set))
            .expect("every set of the lineage is in it");
        format!("X{}", at + 1)
    };
    let scope_of = |set: &Set| -> String {
        set.parent.as_ref().map_or_else(
            || "$S".to_string(),
            |parent| format!("${}", name_of(parent)),
        )
    };
    for (at, set) in lineage.iter().enumerate() {
        let bind = format!("X{}", at + 1);
        let described = set.producer.describe();
        let origin = Origin::of(&set.producer);
        let step = match (set.kind, &origin) {
            (SetKind::Selection, Origin::Score { .. }) => {
                let mut producer = json!({"kind": "score", "model": described["model"]});
                for field in ["top_k", "ties", "threshold"] {
                    if let Some(value) = described.get(field) {
                        producer[field] = value.clone();
                    }
                }
                json!({"tool": "triager_select",
                       "args": {"v": 1, "scope": scope_of(set), "producer": producer},
                       "bind": {bind: "set"}})
            }
            (SetKind::Selection, Origin::Filter) => {
                let query = match &set.producer {
                    Producer::Filter { query, .. } => json!(query),
                    _ if described["query_clipped"] == false => described["query"].clone(),
                    _ => {
                        return Err(format!(
                            "the filter of `{}` is retained only as a clipped query and its hash",
                            set.handle
                        ));
                    }
                };
                json!({"tool": "triager_select",
                       "args": {"v": 1, "scope": scope_of(set), "producer": {
                           "kind": "filter", "syntax": described["syntax"], "query": query,
                           "case_insensitive": described["case_insensitive"]}},
                       "bind": {bind: "set"}})
            }
            (SetKind::Selection, Origin::Membership) => json!({
                "tool": "triager_select",
                "args": {"v": 1, "scope": scope_of(set),
                         "producer": {"kind": "membership", "ref": described["ref"]}},
                "bind": {bind: "set"}}),
            (SetKind::Selection, Origin::Venn { .. }) => json!({
                "tool": "triager_select",
                "args": {"v": 1, "scope": scope_of(set), "producer": {
                    "kind": "recommend", "method": "venn", "policy": described["policy"],
                    "membership": described["membership"]}},
                "bind": {bind: "set"}}),
            (SetKind::Selection, other) => {
                return Err(format!(
                    "`{}` was made by the producer `{}`, whose result depends on a refinement \
                     or a model client's judgments; replaying it asks for that work again",
                    set.handle,
                    other.name()
                ));
            }
            (SetKind::Final, _) => {
                // The operands under the names the request gave them, so that the
                // replay states the same allocation; a score set that was no operand
                // was found by `score_desc` itself and is found again.
                let allocation = set
                    .allocation
                    .as_ref()
                    .ok_or("a final work set without its allocation")?;
                let names: Vec<(String, String)> = allocation
                    .operands
                    .iter()
                    .zip(&allocation.names)
                    .map(|(operand, name)| (operand.handle.clone(), name.clone()))
                    .collect();
                let sets: Map<String, Value> = allocation
                    .operands
                    .iter()
                    .zip(&allocation.names)
                    .map(|(operand, name)| (name.clone(), json!(format!("${}", name_of(operand)))))
                    .collect();
                let mut budget = rename_handles(&described["budget"], &names);
                // Whether every set the request names is one the final set was made from.
                let mut reads = true;
                // `get_mut`: the budget a receipt describes may be no object, and indexing
                // that by a key would panic.
                let pools = budget.get_mut("pools").and_then(Value::as_array_mut);
                for pool in pools.into_iter().flatten() {
                    let order = pool.get_mut("order").and_then(Value::as_array_mut);
                    for key in order.into_iter().flatten() {
                        // A name has no '-'; a handle that was not renamed has.
                        if let Some(handle) = key.get("score_desc").and_then(Value::as_str)
                            && handle.contains('-')
                        {
                            reads &= set.inputs.iter().any(|input| input.handle == handle);
                            *key = json!("score_desc");
                        }
                    }
                }
                let mut args = json!({"v": 1, "mode": "allocate", "snapshot": "$S", "sets": sets,
                                      "expr": rename_handles(&described["expr"], &names),
                                      "budget": budget});
                let local: Vec<&str> = allocation.names.iter().map(String::as_str).collect();
                let read = |expr: &Value| Expr::parse(expr, &local).is_ok();
                let pools = args["budget"]["pools"].as_array();
                if !reads
                    || !read(&args["expr"])
                    || !pools.is_some_and(|pools| pools.iter().all(|pool| read(&pool["from"])))
                {
                    return Err(unreadable(set));
                }
                if set.parent.is_some() {
                    args["scope"] = json!(scope_of(set));
                }
                json!({"tool": "triager_compose", "args": args, "bind": {bind: "set"}})
            }
            (SetKind::View, Origin::Occurrence) => {
                return Err(format!(
                    "`{}` is a field or time view: replaying it needs an occurrence projection \
                     of the source, which is another read of it; open the source with its \
                     `projections` and drill again",
                    set.handle
                ));
            }
            (SetKind::View, _) => {
                let names: Vec<(String, String)> = set
                    .inputs
                    .iter()
                    .enumerate()
                    .map(|(index, input)| (input.handle.clone(), format!("s{}", index + 1)))
                    .collect();
                let rename = |value: &Value| rename_handles(value, &names);
                let sets: Map<String, Value> = set
                    .inputs
                    .iter()
                    .zip(&names)
                    .map(|(input, (_, name))| (name.clone(), json!(format!("${}", name_of(input)))))
                    .collect();
                let mut args = json!({"v": 1, "snapshot": "$S", "sets": sets});
                if set.parent.is_some() {
                    args["scope"] = json!(scope_of(set));
                }
                args["mode"] = json!("view");
                args["expr"] = rename(&described["expr"]);
                let local: Vec<&str> = names.iter().map(|(_, name)| name.as_str()).collect();
                if Expr::parse(&args["expr"], &local).is_err() {
                    return Err(unreadable(set));
                }
                json!({"tool": "triager_compose", "args": args, "bind": {bind: "view"}})
            }
        };
        if step.to_string().len() > MAX_STEP_BYTES {
            return Err(format!(
                "the call that makes `{}` is longer than a request line",
                set.handle
            ));
        }
        steps.push(step);
    }
    let mut save = json!({"v": 1, "handle": format!("$X{}", saved_at + 1)});
    if !named.is_empty() {
        let beside: Map<String, Value> = named
            .iter()
            .map(|(name, handle)| {
                let at = lineage
                    .iter()
                    .position(|known| known.handle == *handle)
                    .expect("a named set is in the lineage");
                (name.clone(), json!(format!("$X{}", at + 1)))
            })
            .collect();
        save["sets"] = Value::Object(beside);
    }
    steps.push(json!({"tool": "triager_save", "args": save}));
    Ok(steps)
}

/// Why the recipe has no call that makes `set`: its description does not read as one,
/// over the names of the sets it was made from.
fn unreadable(set: &Set) -> String {
    format!(
        "the description of `{}` does not read: it names a set that is not one it was made \
         from (as a description an earlier session stated, kept by a receipt), or is not as \
         a save writes it; replaying it would not make the same set",
        set.handle
    )
}

/// `value` with every string that is one of the handles of `names` replaced by its
/// name.
fn rename_handles(value: &Value, names: &[(String, String)]) -> Value {
    match value {
        Value::String(text) => names
            .iter()
            .find(|(handle, _)| handle == text)
            .map_or_else(|| value.clone(), |(_, name)| json!(name)),
        Value::Array(items) => Value::Array(
            items
                .iter()
                .map(|item| rename_handles(item, names))
                .collect(),
        ),
        Value::Object(fields) => Value::Object(
            fields
                .iter()
                .map(|(key, item)| (key.clone(), rename_handles(item, names)))
                .collect(),
        ),
        other => other.clone(),
    }
}

/// What a header describes of one retained set.
pub(super) fn describe_set(set: &Arc<Set>, lineage: &[Arc<Set>]) -> Value {
    let result: Value = serde_json::from_str(&set.result).unwrap_or_default();
    let mut described = json!({
        "handle": set.handle,
        "kind": set.kind.name(),
        "producer": set.producer.describe(),
        "origin": Origin::of(&set.producer).describe(),
        "revision": set.revision,
        "parent": set.parent.as_ref().map(|parent| parent.handle.clone()),
        "inputs": set.inputs.iter().map(|input| input.handle.clone()).collect::<Vec<_>>(),
        "values": set.scores.is_some(),
        "counts": set.tally.counts(),
        "occurrence_counts": set.tally.occurrence_counts(),
        "coverage": result.get("coverage").cloned().unwrap_or(Value::Null),
    });
    debug_assert!(
        set.inputs
            .iter()
            .chain(&set.parent)
            .all(|known| lineage.iter().any(|set| Arc::ptr_eq(set, known)))
    );
    if let Some(retained) = result.get("retained_from") {
        described["retained_from"] = retained.clone();
    }
    described
}
