//! Saving, once the retained originals are counted: the header, the receipt written and
//! published, and the result.

use std::path::PathBuf;
use std::sync::atomic::Ordering;

use l2d_core::L2dError;
use serde_json::{Map, Value, json};
use sha2::{Digest, Sha256};

use super::super::DisclosureProfile;
use super::super::allocate;
use super::super::membership::code_in;
use super::super::ops::{Cost, Done};
use super::super::state::SetKind;
use super::super::tables::{BLOCK_ROWS, score_in};
use super::super::wire::{self, Fault, VERSION};
use super::{
    CONTAINS, EXCLUDES, FORMAT, FORMAT_VERSION, Hashed, Job, MAX_HEADER_BYTES, MAX_ROW_BYTES,
    MAX_SETS, PREFIX, SaveBlocks, SaveCounts, SaveTask, describe_set, publish, recipe, row_line,
};

impl SaveBlocks<'_> {
    /// The second half of a save: the header, the receipt written through these blocks
    /// into `root` and published, and the result. `counts` are what the first pass
    /// counted; the passes that write must find the same.
    pub(super) fn publish_receipt(
        mut self,
        job: &mut Job<'_, '_, SaveTask>,
        root: PathBuf,
        counts: SaveCounts,
    ) -> Result<Done, Fault> {
        let task = job.task;
        let shared = job.shared();
        let config = &shared.config;
        let set = self.set;
        let snapshot = &set.snapshot;
        let lineage = self.lineage;
        let rows = self.rows;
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
        let steps = recipe(snapshot, lineage, self.saved_at, &task.named, private_local);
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
                "distinct_originals": counts.retained,
                "occurrences": counts.retained_occurrences,
                "entries": counts.entry_count,
            },
            "recipe": recipe_block,
            "issued": self.judged_sets.iter().zip(&counts.judged).map(|(judged_set, count)| {
                let mut block = judged_set.source.run_block();
                block["set"] = json!(judged_set.at);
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
        let entry_slots = counts
            .named_entries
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
            "entries": counts.entry_count,
            "entry_slots": entry_slots,
            "rows": counts.retained,
            "sets": lineage.len(),
            "valued": self.valued.len(),
            "slots": set.allocation.as_ref().map_or(0, |allocation| allocation.slots.len()),
            "judged": counts.judged_total,
            "judged_bytes": counts.judged_bytes,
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
                if counts.named_entries[entry / 8] & (1 << (entry % 8)) == 0 {
                    continue;
                }
                let shown = wire::display(&report.path, wire::MAX_PATH_BYTES).0;
                let entry_line = json!({"entry": [entry, shown]}).to_string();
                writer.line(entry_line.as_bytes(), &mut [&mut content])?;
            }
            // The judgments, by record ID ascending and set: `[set, record, detail]`.
            if !self.judged_sets.is_empty() {
                let mut first = 0;
                let mut written = 0u64;
                let mut id = [0u8; 18];
                while first < rows {
                    job.worker.check_cancel()?;
                    let in_block = self.load(first)?;
                    let operand_codes = self.operand_codes();
                    for at in 0..in_block {
                        if !self.retained(&operand_codes, at) {
                            continue;
                        }
                        let position = snapshot.scope.row(first + at as u64)?.id.0;
                        for judged_set in &self.judged_sets {
                            let value = judged_set
                                .value_at
                                .map_or(f32::NAN, |value_at| score_in(&self.values[value_at], at));
                            if let Some(detail) = judged_set.source.detail(position, value) {
                                let judged_line = format!(
                                    "{{\"judged\":[{},\"{}\",{detail}]}}",
                                    judged_set.at,
                                    allocate::record_id_into(position, &mut id)
                                );
                                writer.line(judged_line.as_bytes(), &mut [&mut content])?;
                                written += 1;
                            }
                        }
                    }
                    first += BLOCK_ROWS;
                }
                if written != counts.judged_total {
                    return Err(L2dError::Runtime {
                        detail: "the judgments changed between the passes of a save".into(),
                    });
                }
            }
            // The rows, by record ID ascending.
            let mut first = 0;
            let mut written = 0u64;
            while first < rows {
                job.worker.check_cancel()?;
                let in_block = self.load(first)?;
                let operand_codes = self.operand_codes();
                for at in 0..in_block {
                    if !self.retained(&operand_codes, at) {
                        continue;
                    }
                    let row = first + at as u64;
                    let original = snapshot.scope.row(row)?;
                    let mut row_codes = [0u8; MAX_SETS];
                    for (index, block) in self.codes.iter().enumerate() {
                        row_codes[index] = code_in(block, at);
                    }
                    let mut row_values = [0u32; MAX_SETS];
                    for (index, block) in self.values.iter().enumerate() {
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
                        &row_codes[..self.codes.len()],
                        &row_values[..self.values.len()],
                        slot,
                    )?;
                    writer.line(&line, &mut [&mut content, &mut rows_hash])?;
                    written += 1;
                }
                first += BLOCK_ROWS;
            }
            if written != counts.retained {
                return Err(L2dError::Runtime {
                    detail: "the retained originals changed between the passes of a save".into(),
                });
            }
            let rows_sha256 = format!("{:x}", rows_hash.clone().finalize());
            let content_sha256 = format!("{:x}", content.clone().finalize());
            let digest = format!("{:x}", writer.receipt.clone().finalize());
            let receipt = format!("{PREFIX}{}", &digest[..32]);
            let trailer = json!({"end": {"rows": counts.retained, "rows_sha256": rows_sha256,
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
        let mut cost = Cost::new(job.started);
        cost.set("index_rows_read", 2 * rows)
            .set("output", counts.retained)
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
            "retained": {"distinct_originals": counts.retained,
                         "occurrences": counts.retained_occurrences,
                         "sets": lineage.len(), "entries": counts.entry_count},
            "recipe": recipe_block,
            "lineage": {"parent_receipt": task.parent_receipt},
            "contains": contains,
            "excludes": EXCLUDES,
            "reopen": {"tool": "triager_open", "args": {"v": 1, "receipt": receipt}},
            "cost": cost.finish(job.worker),
        }));
        // The receipt is published: nothing that can fail comes after it. The result is
        // bounded by what it states (handles, digests, counts, a reason of a few hundred
        // bytes and the fixed lists), far within the response limit.
        debug_assert!(wire::transport_bytes(&result) <= wire::PAYLOAD_TRANSPORT_BYTES);
        job.worker.budget.hold(job.worker.base);
        Ok(Done {
            result,
            commit: None,
        })
    }
}
