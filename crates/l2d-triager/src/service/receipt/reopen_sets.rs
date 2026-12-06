//! Reopening, after the trailer: the retained snapshot and every set it retained.

use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::Ordering;

use l2d_core::{ArchiveSummary, InputSummary, ZipInputSettings};
use serde_json::{Value, json};

use super::super::allocate;
use super::super::ops::{self, ARTIFACT_FIXED_BYTES, Commit, Cost, Done, TALLY_BYTES, registry};
use super::super::state::{Population, Producer, Retained, Set, SetKind, Snapshot};
use super::super::wire::{self, Fault, VERSION};
use super::{
    Job, ReopenHeader, ReopenTask, ReopenedInputs, ReopenedSet, RetainedRows, damaged,
    rebuild_allocation,
};

impl RetainedRows {
    /// The last part of a reopen: the snapshot and every set as the receipt retained
    /// them, made from these rows and what `header` says of them.
    pub(super) fn into_sets(
        self,
        job: &mut Job<'_, '_, ReopenTask>,
        header: &ReopenHeader,
    ) -> Result<Done, Fault> {
        let RetainedRows {
            mut sets,
            reports,
            on_disk,
            mut slots,
            entry_patterns,
            content_sha256,
            complete,
            total_occurrences,
            scope,
            content_sha256_of,
        } = self;
        let task = job.task;
        let started = job.started;
        let shared = job.shared();
        let project = &shared.config.project;
        let worker = &mut *job.worker;
        let rows = header.rows;
        let set_count = header.set_count;
        let slot_count = header.slot_count;
        let attached = &header.attached;
        let recipe_shown = &header.recipe_shown;
        let listed = header.listed();
        // The snapshot.
        let summary = ArchiveSummary {
            input: InputSummary {
                source_path: PathBuf::new(),
                records: total_occurrences,
                distinct_texts: rows,
                content_sha256: content_sha256.clone(),
                skipped: Vec::new(),
                label_conflicts: 0,
            },
            entries: reports,
        };
        let snapshot_handle = wire::handle("snap", project, &[scope.handle(), &task.receipt]);
        if let Some(known) = registry(shared).snapshot(&snapshot_handle) {
            return Ok(Done {
                result: known.result.clone(),
                commit: None,
            });
        }
        let origin = &header.json()["snapshot"];
        let retained = Retained {
            receipt: task.receipt.clone(),
            origin: origin["handle"].as_str().unwrap_or_default().to_string(),
            origin_originals: origin["distinct_originals"].as_u64().unwrap_or(0),
            origin_occurrences: origin["occurrences"].as_u64().unwrap_or(0),
            attached: attached.as_ref().map(|source| source.named.clone()),
        };
        let max_record_bytes = header.json()["source"]["max_record_bytes"]
            .as_u64()
            .unwrap_or(ZipInputSettings::default().max_record_bytes);
        let mut snapshot = Snapshot {
            handle: snapshot_handle,
            scope,
            summary,
            path: attached
                .as_ref()
                .map_or_else(PathBuf::new, |source| source.path.clone()),
            zip: ZipInputSettings {
                entries: entry_patterns,
                max_record_bytes,
                ..ZipInputSettings::default()
            },
            public: header.public,
            result: String::new(),
            held: 0,
            retained: Some(retained),
        };
        // The sets, each after what it was made from, as the receipt retained them.
        worker.budget.require_whole(
            TALLY_BYTES + ARTIFACT_FIXED_BYTES * set_count as u64,
            "counting the reopened sets,",
        )?;
        let snapshot_arc;
        let mut made: Vec<Arc<Set>> = Vec::with_capacity(set_count);
        let mut listed_sets: Vec<Value> = Vec::with_capacity(set_count);
        {
            // The result of the snapshot names every set; it is made first with the
            // handles, which do not depend on it.
            let handles: Vec<String> = sets
                .iter()
                .map(|set| {
                    let prefix = match set.kind {
                        SetKind::Selection => "set",
                        SetKind::View => "view",
                        SetKind::Final => "final",
                    };
                    wire::handle(prefix, project, &[&snapshot.handle, &set.handle])
                })
                .collect();
            for (set, handle) in sets.iter().zip(&handles) {
                let name = header.json()["named"]
                    .as_object()
                    .and_then(|named| named.iter().find(|(_, saved)| **saved == json!(set.handle)))
                    .map(|(name, _)| json!(name));
                listed_sets.push(json!({
                    "handle": handle,
                    "saved_as": set.handle,
                    "kind": set.kind.name(),
                    "producer": set.origin.name(),
                    "name": name,
                }));
            }
            let reopened = handles[header.saved_at].clone();
            let mut cost = Cost::new(started);
            cost.set("receipts_read", 1)
                .set("output", rows)
                .set("tables_on_disk", on_disk)
                .set("index_on_disk", snapshot.scope.index_on_disk());
            // The source block takes what is attached: a source that is no object (nor
            // missing) cannot take it.
            if !matches!(header.json()["source"], Value::Object(_) | Value::Null) {
                return Err(damaged("the header's source is no JSON object").into());
            }
            let mut source_block = header.json()["source"].clone();
            let capabilities = match attached {
                Some(source) => {
                    source_block["attached"] = json!({
                        "as": source.named,
                        "reads": ["evidence excerpt"],
                        "verified": "an excerpt reads the archive again and is refused when its \
                                     SHA-256 is not the receipt's `content_sha256`",
                    });
                    json!({
                        "compose_modes": ["view", "allocate"],
                        "operators": ["union", "intersection", "difference", "complement", "state"],
                        "inspect_views": ["overview", "regions", "records", "evidence"],
                        "save": true,
                        "excerpts": true,
                        "not_supported": ["triager_select", "triager_refine"],
                        "why": "a reopened receipt retains the saved originals, not the whole \
                                snapshot; the registered source supplies excerpts of them, and \
                                selecting or refining needs the source opened again",
                    })
                }
                None => {
                    source_block["attached"] = Value::Null;
                    json!({
                        "compose_modes": ["view", "allocate"],
                        "operators": ["union", "intersection", "difference", "complement", "state"],
                        "inspect_views": ["overview", "regions", "records", "evidence"],
                        "save": true,
                        "excerpts": false,
                        "not_supported": ["triager_select", "triager_refine", "evidence excerpt"],
                        "why": "a reopened receipt retains no source text, and this host registers \
                                no source the receipt names; register it under the same name for \
                                excerpts, or open the source and replay the recipe to select or \
                                refine",
                    })
                }
            };
            let result = wire::with_response_bytes(json!({
                "v": VERSION,
                "status": "ready",
                "snapshot": snapshot.handle,
                "revision": snapshot.scope.binding().relation,
                "receipt": task.receipt,
                "kind": header.json()["kind"],
                "set": reopened,
                "saved_as": header.json()["saved"]["handle"],
                "sets": listed_sets,
                "source": source_block,
                "counts": {"distinct_originals": rows, "occurrences": total_occurrences},
                "retained": header.json()["retained"],
                "origin": {
                    "snapshot": origin["handle"],
                    "revision": origin["revision"],
                    "distinct_originals": origin["distinct_originals"],
                    "occurrences": origin["occurrences"],
                    "completeness": origin["completeness"],
                },
                "completeness": {"complete": complete, "retained_from_receipt": true},
                "lineage": header.json()["lineage"],
                "content_sha256": content_sha256_of,
                "contains": header.json()["contains"],
                "excludes": header.json()["excludes"],
                "recipe": {
                    "replayable": header.json()["recipe"]["replayable"],
                    "reason": header.json()["recipe"]["reason"],
                    "steps": header.json()["recipe"]["steps"],
                    "calls": if recipe_shown.is_empty() { Value::Null } else { json!(recipe_shown) },
                    "listed": !recipe_shown.is_empty(),
                    "replay": "l2d mcp --replay RECEIPT runs it against the registered source",
                },
                "capabilities": capabilities,
                "disclosure": shared.disclosure(&snapshot),
                "cost": cost.finish(worker),
            }));
            ops::require_fit(&result)?;
            snapshot.result = result;
            snapshot.held = snapshot
                .scope
                .held_bytes()
                .saturating_add(header.entry_share)
                .saturating_add(2 * snapshot.result.capacity() as u64)
                .saturating_add(ARTIFACT_FIXED_BYTES);
            snapshot_arc = Arc::new(snapshot);
            for (index, set) in sets.drain(..).enumerate() {
                let parent = set.parent.map(|at| made[at].clone());
                let population = match &parent {
                    Some(parent) => Population::Of(parent.clone()),
                    None => Population::All(snapshot_arc.clone()),
                };
                let states = set.states.expect("made above");
                let (tally, revision, _) = ops::tally(&snapshot_arc, &population, &states)?;
                let inputs: Vec<Arc<Set>> = set.inputs.iter().map(|at| made[*at].clone()).collect();
                let listed_set = &listed[index];
                let saved_from = json!({
                    "receipt": task.receipt,
                    "handle": set.handle,
                    "revision": listed_set["revision"],
                    "counts": listed_set["counts"],
                    "occurrence_counts": listed_set["occurrence_counts"],
                });
                let producer = Producer::Retained {
                    described: set.described,
                    origin: set.origin.clone(),
                    judged: set.judged.map(Arc::new),
                };
                let handle = handles[index].clone();
                let allocation = if set.kind == SetKind::Final {
                    let over = ReopenedInputs {
                        saved: &listed_set["inputs"],
                        inputs: &inputs,
                        population: population.handle(),
                    };
                    Some(Arc::new(rebuild_allocation(
                        &header.json()["allocation"],
                        &over,
                        std::mem::take(&mut slots),
                        slot_count,
                    )?))
                } else {
                    None
                };
                let result = match &allocation {
                    Some(allocation) => {
                        let named: Vec<(String, Arc<Set>)> = allocation
                            .names
                            .iter()
                            .cloned()
                            .zip(allocation.operands.iter().cloned())
                            .collect();
                        allocate::final_result(
                            &handle,
                            &snapshot_arc,
                            &population,
                            &named,
                            allocation,
                            &tally,
                            &revision,
                            json!({"archive_scans": 0, "rows_scored": 0, "response_bytes": 0}),
                            Some(saved_from),
                        )
                    }
                    None => ReopenedSet {
                        handle: &handle,
                        kind: set.kind,
                        snapshot: &snapshot_arc,
                        population: &population,
                        producer: &producer,
                        tally: &tally,
                        revision: &revision,
                        coverage: &listed_set["coverage"],
                    }
                    .result(saved_from),
                };
                ops::require_fit(&result)?;
                let scores = set.scores.map(Arc::new);
                let kept = states
                    .held_bytes()
                    .saturating_add(scores.as_ref().map_or(0, |scores| scores.held_bytes()))
                    .saturating_add(producer.held_bytes())
                    .saturating_add(
                        allocation
                            .as_ref()
                            .map_or(0, |allocation| allocation.held_bytes()),
                    )
                    .saturating_add(2 * result.len() as u64 + handle.capacity() as u64)
                    .saturating_add(ARTIFACT_FIXED_BYTES);
                made.push(Arc::new(Set {
                    handle,
                    kind: set.kind,
                    snapshot: snapshot_arc.clone(),
                    parent,
                    states,
                    owns_scores: scores.is_some(),
                    scores,
                    producer,
                    tally,
                    revision,
                    result,
                    held: kept,
                    inputs,
                    allocation,
                }));
            }
        }
        shared
            .activity
            .receipts_opened
            .fetch_add(1, Ordering::Relaxed);
        let result = snapshot_arc.result.clone();
        let commit = Commit::Reopened {
            snapshot: snapshot_arc,
            sets: made,
        };
        worker
            .budget
            .hold(worker.base.saturating_add(commit.held()));
        Ok(Done {
            result,
            commit: Some(commit),
        })
    }
}
