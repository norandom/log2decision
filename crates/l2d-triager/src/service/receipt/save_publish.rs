//! Saving, once the retained originals are counted: the header, the receipt written and
//! published, and the result.

use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::Ordering;
use std::time::Instant;

use l2d_core::L2dError;
use serde_json::{Map, Value, json};
use sha2::{Digest, Sha256};

use super::super::allocate;
use super::super::membership::code_in;
use super::super::ops::{Cost, Done, Worker};
use super::super::state::{Set, SetKind, Shared, Snapshot};
use super::super::tables::{BLOCK_ROWS, score_in};
use super::super::wire::{self, Fault, VERSION};
use super::super::{DisclosureProfile, HostConfig};
use super::{
    CONTAINS, EXCLUDES, FORMAT, FORMAT_VERSION, Hashed, JudgedSource, MAX_HEADER_BYTES,
    MAX_ROW_BYTES, MAX_SETS, PREFIX, SaveTask, describe_set, publish, recipe, retained_at,
    row_line,
};

/// The second half of `save`: the header, the receipt written and published, the result.
#[allow(clippy::too_many_arguments)]
pub(super) fn save_publish(
    worker: &mut Worker<'_>,
    task: &SaveTask,
    started: Instant,
    shared: &Shared,
    config: &HostConfig,
    root: PathBuf,
    set: &Arc<Set>,
    snapshot: Arc<Snapshot>,
    rows: u64,
    lineage: &[Arc<Set>],
    saved_at: usize,
    valued: &[usize],
    operand_at: Vec<usize>,
    judged_sets: Vec<(usize, JudgedSource<'_>, Option<usize>)>,
    mut codes: Vec<Vec<u8>>,
    mut values: Vec<Vec<u8>>,
    load: impl Fn(u64, &mut Vec<Vec<u8>>, &mut Vec<Vec<u8>>) -> Result<usize, L2dError>,
    named_entries: Vec<u8>,
    retained: u64,
    retained_occurrences: u64,
    judged: Vec<u64>,
    judged_bytes: u64,
    judged_total: u64,
    entry_count: u64,
) -> Result<Done, Fault> {
    // The header.
    let private_local = config.profile == DisclosureProfile::PrivateLocal;
    let snapshot_result: Value = serde_json::from_str(&snapshot.result).unwrap_or_default();
    let mut source = snapshot_result["source"].clone();
    if source.get("path").is_some() && !private_local {
        source["path"] = json!("<not retained>");
    }
    let (origin_snapshot, origin_counts) = match &snapshot.retained {
        Some(retained) => (
            retained.origin.clone(),
            (retained.origin_originals, retained.origin_occurrences),
        ),
        None => (
            snapshot.handle.clone(),
            (snapshot.scope.originals(), snapshot.scope.occurrences()),
        ),
    };
    let steps = recipe(&snapshot, lineage, saved_at, &task.named, private_local);
    let (recipe_block, steps) = match steps {
        Ok(steps) => (
            json!({"replayable": true, "steps": steps.len(), "reason": Value::Null,
                   "replay": "l2d mcp --replay RECEIPT, or these calls in order with \
                              `parent_receipt` on the save"}),
            steps,
        ),
        Err(reason) => (
            json!({"replayable": false, "steps": 0, "reason": reason}),
            Vec::new(),
        ),
    };
    let mut contains: Vec<&str> = CONTAINS.to_vec();
    if source
        .get("path")
        .is_some_and(|path| path != "<not retained>")
    {
        contains.push("the host path of the source, opened by its path under private-local");
    }
    let kind = if set.kind == SetKind::Final {
        "final"
    } else {
        "candidate"
    };
    let header = json!({
        "format": FORMAT,
        "format_version": FORMAT_VERSION,
        "kind": kind,
        "contains": contains,
        "excludes": EXCLUDES,
        "row_format": ["record handle", "native identity (64 hex digits)", "occurrences",
                       "state codes of the sets in order (0 out, 1 in, 2 not evaluated, 3 abstained)",
                       "values of the sets that keep them, 8 hex digits of f32 bits each",
                       "slot: [index in the work set, pool, rank in the pool, outside the candidate] or null"],
        "project_sha256": l2d_core::input::content_sha256(config.project.as_bytes()),
        "disclosure": {"profile_at_save": config.profile.name(),
                       "source_class": if snapshot.public { "public_fixture" } else { "private" }},
        "source": source,
        "snapshot": {
            "handle": origin_snapshot,
            "revision": snapshot_result["origin"]["revision"].as_str()
                .unwrap_or(&snapshot.scope.binding().relation),
            "distinct_originals": origin_counts.0,
            "occurrences": origin_counts.1,
            "completeness": snapshot_result.get("origin").and_then(|origin| origin.get("completeness"))
                .or_else(|| snapshot_result.get("completeness")).cloned().unwrap_or(Value::Null),
        },
        "saved": {"handle": set.handle, "kind": set.kind.name(), "revision": set.revision},
        "named": task.named.iter().map(|(name, handle)| (name.clone(), json!(handle))).collect::<Map<String, Value>>(),
        "sets": lineage.iter().map(|set| describe_set(set, lineage)).collect::<Vec<_>>(),
        "allocation": set.allocation.as_ref().map(|allocation| {
            let mut block = allocation.describe();
            block["spec"] = allocation.spec.clone();
            block["operands"] = json!(allocation.operands.iter().map(|set| set.handle.clone()).collect::<Vec<_>>());
            block["names"] = json!(allocation.names);
            block
        }),
        "retained": {
            "population": if set.kind == SetKind::Final {
                "every original eligible for the allocation: in its candidate expression or in a pool's population"
            } else {
                "the members of the saved view"
            },
            "distinct_originals": retained,
            "occurrences": retained_occurrences,
            "entries": entry_count,
        },
        "recipe": recipe_block,
        "issued": judged_sets.iter().zip(&judged).map(|((at, source, _), count)| {
            let mut block = source.run_block();
            block["set"] = json!(at);
            block["judged_records"] = json!(count);
            block
        }).collect::<Vec<_>>(),
        "lineage": {"parent_receipt": task.parent_receipt},
    });
    let header_text = header.to_string();
    if header_text.len() > MAX_HEADER_BYTES {
        return Err(Fault::refused(format!(
            "the header of this receipt takes {} bytes and a receipt takes at most \
             {MAX_HEADER_BYTES}; save a set of fewer operands",
            header_text.len()
        )));
    }
    // The content: the header without its lineage, what follows it and the rows.
    let mut header = header;
    let parent = header["lineage"].take();
    let unlinked = header.to_string();
    header["lineage"] = parent;
    drop(header);
    let step_lines: Vec<String> = steps.iter().map(Value::to_string).collect();
    drop(steps);
    let entry_slots = named_entries
        .iter()
        .enumerate()
        .rev()
        .find(|(_, byte)| **byte != 0)
        .map_or(0, |(at, byte)| {
            at as u64 * 8 + 8 - u64::from(byte.leading_zeros())
        });
    let preamble = json!({
        "triager_receipt": FORMAT_VERSION,
        "header_bytes": header_text.len(),
        "recipe_steps": step_lines.len(),
        "entries": entry_count,
        "entry_slots": entry_slots,
        "rows": retained,
        "sets": lineage.len(),
        "valued": valued.len(),
        "slots": set.allocation.as_ref().map_or(0, |allocation| allocation.slots.len()),
        "judged": judged_total,
        "judged_bytes": judged_bytes,
    })
    .to_string();

    let mut rows_hash = Sha256::new();
    let mut content = Sha256::new();
    let mut line: Vec<u8> = Vec::with_capacity(2 * MAX_ROW_BYTES);
    let (receipt, published) = publish(&root, &mut |out| {
        let mut writer = Hashed {
            out,
            receipt: Sha256::new(),
            bytes: 0,
        };
        writer.line(preamble.as_bytes(), &mut [])?;
        writer.line(header_text.as_bytes(), &mut [])?;
        content.update(unlinked.as_bytes());
        content.update(b"\n");
        for step in &step_lines {
            writer.line(step.as_bytes(), &mut [&mut content])?;
        }
        for (entry, report) in snapshot.summary.entries.iter().enumerate() {
            if named_entries[entry / 8] & (1 << (entry % 8)) == 0 {
                continue;
            }
            let shown = wire::display(&report.path, wire::MAX_PATH_BYTES).0;
            let entry_line = json!({"entry": [entry, shown]}).to_string();
            writer.line(entry_line.as_bytes(), &mut [&mut content])?;
        }
        // The judgments, by record ID ascending and set: `[set, record, detail]`.
        if !judged_sets.is_empty() {
            let mut first = 0;
            let mut written = 0u64;
            let mut id = [0u8; 18];
            while first < rows {
                worker.check_cancel()?;
                let in_block = load(first, &mut codes, &mut values)?;
                let operand_codes: Vec<&[u8]> =
                    operand_at.iter().map(|at| codes[*at].as_slice()).collect();
                for at in 0..in_block {
                    if !retained_at(set, &operand_codes, &codes[saved_at], at) {
                        continue;
                    }
                    let position = snapshot.scope.row(first + at as u64)?.id.0;
                    for (set_at, source, value_at) in &judged_sets {
                        let value =
                            value_at.map_or(f32::NAN, |value_at| score_in(&values[value_at], at));
                        if let Some(detail) = source.detail(position, value) {
                            let judged_line = format!(
                                "{{\"judged\":[{set_at},\"{}\",{detail}]}}",
                                allocate::record_id_into(position, &mut id)
                            );
                            writer.line(judged_line.as_bytes(), &mut [&mut content])?;
                            written += 1;
                        }
                    }
                }
                first += BLOCK_ROWS;
            }
            if written != judged_total {
                return Err(L2dError::Runtime {
                    detail: "the judgments changed between the passes of a save".into(),
                });
            }
        }
        // The rows, by record ID ascending.
        let mut first = 0;
        let mut written = 0u64;
        while first < rows {
            worker.check_cancel()?;
            let in_block = load(first, &mut codes, &mut values)?;
            let operand_codes: Vec<&[u8]> =
                operand_at.iter().map(|at| codes[*at].as_slice()).collect();
            for at in 0..in_block {
                if !retained_at(set, &operand_codes, &codes[saved_at], at) {
                    continue;
                }
                let row = first + at as u64;
                let original = snapshot.scope.row(row)?;
                let mut row_codes = [0u8; MAX_SETS];
                for (index, block) in codes.iter().enumerate() {
                    row_codes[index] = code_in(block, at);
                }
                let mut row_values = [0u32; MAX_SETS];
                for (index, block) in values.iter().enumerate() {
                    row_values[index] = score_in(block, at).to_bits();
                }
                let slot = set
                    .allocation
                    .as_ref()
                    .and_then(|allocation| allocation.slot_of(row));
                row_line(
                    &mut line,
                    original.id.0,
                    &original.native_id.0,
                    original.occurrences,
                    &row_codes[..codes.len()],
                    &row_values[..values.len()],
                    slot,
                )?;
                writer.line(&line, &mut [&mut content, &mut rows_hash])?;
                written += 1;
            }
            first += BLOCK_ROWS;
        }
        if written != retained {
            return Err(L2dError::Runtime {
                detail: "the retained originals changed between the passes of a save".into(),
            });
        }
        let rows_sha256 = format!("{:x}", rows_hash.clone().finalize());
        let content_sha256 = format!("{:x}", content.clone().finalize());
        let digest = format!("{:x}", writer.receipt.clone().finalize());
        let receipt = format!("{PREFIX}{}", &digest[..32]);
        let trailer = json!({"end": {"rows": retained, "rows_sha256": rows_sha256,
                                     "content_sha256": content_sha256, "receipt": receipt}})
        .to_string();
        let mut also: [&mut Sha256; 0] = [];
        writer.line(trailer.as_bytes(), &mut also)?;
        Ok(receipt)
    })?;
    shared
        .activity
        .receipts_saved
        .fetch_add(1, Ordering::Relaxed);
    let rows_sha256 = format!("{:x}", rows_hash.finalize());
    let content_sha256 = format!("{:x}", content.finalize());
    let mut cost = Cost::new(started);
    cost.set("index_rows_read", 2 * rows)
        .set("output", retained)
        .set("receipt_published", published);
    let result = wire::with_response_bytes(json!({
        "v": VERSION,
        "status": "ready",
        "receipt": receipt,
        "kind": kind,
        "snapshot": snapshot.handle,
        "set": set.handle,
        "content_sha256": content_sha256,
        "rows_sha256": rows_sha256,
        "retained": {"distinct_originals": retained, "occurrences": retained_occurrences,
                     "sets": lineage.len(), "entries": entry_count},
        "recipe": recipe_block,
        "lineage": {"parent_receipt": task.parent_receipt},
        "contains": contains,
        "excludes": EXCLUDES,
        "reopen": {"tool": "triager_open", "args": {"v": 1, "receipt": receipt}},
        "cost": cost.finish(worker),
    }));
    // The receipt is published: nothing that can fail comes after it. The result is
    // bounded by what it states (handles, digests, counts, a reason of a few hundred
    // bytes and the fixed lists), far within the response limit.
    debug_assert!(wire::transport_bytes(&result) <= wire::PAYLOAD_TRANSPORT_BYTES);
    worker.budget.hold(worker.base);
    Ok(Done {
        result,
        commit: None,
    })
}
