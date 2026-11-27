//! Opening a snapshot of a source.

use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::Ordering;
use std::time::Instant;

use l2d_core::ZipInputSettings;
use serde_json::{Value, json};

use super::super::state::Snapshot;
use super::super::wire::{self, Fault, MAX_MESSAGE_BYTES, VERSION, cancelled};
use super::{ARTIFACT_FIXED_BYTES, Commit, Cost, Done, MAX_REASONS, Worker, registry};
use crate::scope::{Scope, ScopeSettings, archive_summary_bytes};

// --- Open ----------------------------------------------------------------------------------

pub(crate) struct OpenTask {
    pub path: PathBuf,
    pub zip: ZipInputSettings,
    /// How results name the source: the registered name or the path as it was given.
    pub named: Value,
    pub public: bool,
}

pub(crate) fn open(worker: &mut Worker<'_>, task: &OpenTask) -> Result<Done, Fault> {
    let shared = worker.shared;
    let config = &shared.config;
    let settings = ScopeSettings {
        index: config.index,
        dedup_set_texts: config.dedup_set_texts,
        free_disk_bytes: config.free_disk_bytes,
        ..ScopeSettings::new(worker.fresh_dir("snapshot"))
    };
    let started = Instant::now();
    worker.budget.hold(worker.base);
    worker
        .shared
        .activity
        .archive_scans
        .fetch_add(1, Ordering::Relaxed);
    let (cancel, progress) = (worker.cancel, worker.progress);
    let (scope, summary) = Scope::open_archive_watched(
        &task.path,
        &task.zip,
        &settings,
        worker.budget,
        &mut |rows| {
            progress.batches.fetch_add(1, Ordering::Relaxed);
            progress.rows.store(rows, Ordering::Relaxed);
            if cancel.load(Ordering::Relaxed) {
                return Err(cancelled());
            }
            Ok(())
        },
    )?;
    let selected = scope.selected_bytes().unwrap_or_default();
    shared
        .activity
        .bytes_unpacked
        .fetch_add(selected.unpacked, Ordering::Relaxed);
    // The scope and the reader's summary are this operation's to hold from the return
    // on (tasks.md, note 1.1): they are held before anything else is built.
    let live = scope
        .held_bytes()
        .saturating_add(archive_summary_bytes(&summary));
    worker.budget.hold(worker.base.saturating_add(live));
    progress
        .spilled
        .store(scope.dedup_on_disk(), Ordering::Relaxed);
    let handle = wire::handle("snap", &config.project, &[scope.handle()]);
    if let Some(known) = registry(worker.shared).snapshot(&handle) {
        // The same source, revision and reading is the same snapshot: the scope just
        // opened is let go, and with it its work directory.
        return Ok(Done {
            result: known.result.clone(),
            commit: None,
        });
    }
    // What stays beside them: the snapshot's own strings and its result. It is asked
    // for before the result is built; when the relation and the summary alone are
    // more than the limit leaves, nothing is left for it and the open is refused.
    let beside = ARTIFACT_FIXED_BYTES + 4 * MAX_MESSAGE_BYTES as u64 * MAX_REASONS as u64;
    worker.budget.require_whole(
        beside,
        "keeping an open snapshot beside its relation and the summary of its read,",
    )?;
    let kept = live.saturating_add(beside);
    worker.budget.hold(worker.base.saturating_add(kept));

    let mut snapshot = Snapshot {
        handle,
        public: task.public,
        path: task.path.clone(),
        zip: task.zip.clone(),
        result: String::new(),
        held: kept,
        summary,
        scope,
        retained: None,
    };
    let mut source = task.named.clone();
    source["class"] = json!(if task.public {
        "public_fixture"
    } else {
        "private"
    });
    source["adapter"] = json!("zip");
    source["content_sha256"] = json!(snapshot.content_sha256());
    source["entries"] = json!(task.zip.entries);
    source["max_record_bytes"] = json!(task.zip.max_record_bytes);
    let scope = &snapshot.scope;
    let completeness = scope.completeness();
    let reasons: Vec<Value> = completeness
        .reasons
        .iter()
        .take(MAX_REASONS)
        .map(|reason| {
            json!({
                "unit": reason.unit,
                "count": reason.count,
                "reason": wire::display(&reason.reason, 200).0,
            })
        })
        .collect();
    let dedup = scope.disk_dedup();
    let spilled = dedup.map_or(0, |dedup| dedup.spilled_bytes);
    let mut cost = Cost::new(started);
    cost.set("archive_scans", 1)
        .set("bytes_packed", selected.packed)
        .set("bytes_unpacked", selected.unpacked)
        .set("entries_read", completeness.entries_read)
        .set(
            "entries_skipped",
            completeness.entries_incomplete
                + completeness.entries_unsupported
                + completeness.entries_excluded,
        )
        .set("entries_at_once", scope.archive_readers())
        .set("records_scanned", completeness.records_scanned)
        .set("records_skipped", completeness.skipped_records)
        .set("accepted_occurrences", completeness.occurrences)
        .set("distinct_originals", scope.originals())
        .set("candidates", completeness.occurrences)
        .set("output", scope.originals())
        .set("dedup_on_disk", dedup.is_some())
        .set("spilled_bytes", spilled)
        .set(
            "spilled_records",
            dedup.map_or(0, |dedup| dedup.spilled_records),
        )
        .set("index_on_disk", scope.index_on_disk())
        .set("index_ordered_on_disk", scope.index_sorted())
        .set("disk_bytes", scope.disk_bytes())
        .set(
            "disk_peak_bytes",
            scope.disk_peak_bytes().saturating_add(spilled),
        );
    let result = wire::with_response_bytes(json!({
        "v": VERSION,
        "status": "ready",
        "snapshot": snapshot.handle,
        "revision": scope.binding().relation,
        "source": source,
        "counts": {
            "distinct_originals": scope.originals(),
            "occurrences": scope.occurrences(),
        },
        "completeness": {
            "complete": completeness.complete,
            "records_scanned": completeness.records_scanned,
            "skipped_records": completeness.skipped_records,
            "entries_read": completeness.entries_read,
            "entries_incomplete": completeness.entries_incomplete,
            "entries_unsupported": completeness.entries_unsupported,
            "entries_excluded": completeness.entries_excluded,
            "reasons": reasons,
            "reasons_clipped": completeness.reasons.len() > MAX_REASONS,
        },
        "capabilities": {
            "producers": ["score", "filter", "membership", "recommend"],
            "score_rules": ["top_k", "threshold"],
            "ties": ["record_id_ascending"],
            "filter_syntax": ["literal", "glob", "regex", "pattern"],
            "recommend_methods": ["venn", "issued_batch"],
            "refine_actions": ["patterns", "list", "split", "merge", "preview", "neighbours",
                               "field", "time"],
            "neighbour_methods": worker.shared.config.neighbour_methods(),
            "compose_modes": ["view", "allocate"],
            "operators": ["union", "intersection", "difference", "complement", "state"],
            "allocation_rule": super::allocate::ALLOCATION_RULE,
            "inspect_views": ["overview", "regions", "records", "evidence", "fields", "histogram"],
            "sort": ["record_id_ascending", "allocation"],
            "job_actions": ["status", "cancel"],
            "receipts": worker.shared.config.receipts.is_some(),
            // The relation keeps first locators; `projections` (see the tool schema)
            // keep every occurrence, and evidence lists them once projected.
            "occurrence_locators": "first_only",
            "not_supported": [
                "recommend method local_model",
                "refine region",
                "inspect lineage",
            ],
        },
        "disclosure": worker.shared.disclosure(&snapshot),
        "cost": cost.finish(worker),
    }));
    snapshot.result = result;
    if wire::transport_bytes(&snapshot.result) > wire::PAYLOAD_TRANSPORT_BYTES {
        return Err(Fault::runtime(
            "the result of an open does not fit the response limit",
        ));
    }
    // What the snapshot keeps, now that it is known: the relation and the summary,
    // its result here and in the job table, its path and its patterns. It is at most
    // what was asked for above.
    let strings = 2 * snapshot.result.capacity()
        + snapshot.path.as_os_str().len()
        + snapshot.zip.entries.capacity() * std::mem::size_of::<String>()
        + snapshot
            .zip
            .entries
            .iter()
            .map(String::capacity)
            .sum::<usize>();
    snapshot.held = live
        .saturating_add(strings as u64)
        .saturating_add(ARTIFACT_FIXED_BYTES)
        .min(kept);
    worker
        .budget
        .hold(worker.base.saturating_add(snapshot.held));
    Ok(Done {
        result: snapshot.result.clone(),
        commit: Some(Commit::Snapshot(Arc::new(snapshot))),
    })
}
