//! The evidence of one record: the result, the disclosure checked before an excerpt,
//! and the excerpt read from the source.

use std::sync::atomic::Ordering;

use serde_json::{Map, Value, json};

use super::super::DisclosureProfile;
use super::super::ops::{SCAN_FIXED_BYTES, Worker, rows_of, scan};
use super::super::state::{Population, Shared, Snapshot};
use super::super::wire::{self, Fault, MAX_EXCERPT_BYTES, PAYLOAD_TRANSPORT_BYTES, applied_limits};
use super::{EvidenceTask, dependencies, explain, head, locator, warm_cost};

/// The most an excerpt adds to a tool result in both its forms: 1,024 bytes of text
/// whose escapes are written twice over, and the fields and the cost beside it.
pub(crate) const EXCERPT_TRANSPORT_BYTES: usize = 8 * 1024;

/// An excerpt read from the source for an evidence result.
pub(crate) struct Excerpt {
    text: String,
    clipped: bool,
    source_bytes: u64,
    cost: Value,
}

/// The evidence result of `task`, with `excerpt` when one was read.
pub(crate) fn evidence(
    shared: &Shared,
    task: &EvidenceTask,
    excerpt: Option<Excerpt>,
) -> Result<String, Fault> {
    let population = &task.population;
    let snapshot = population.snapshot();
    let original = snapshot.scope.row(task.row)?;
    let position = original.id.0;
    let wants = |field: &str| task.projection.contains(&field);
    let mut result = head("evidence", population);
    let mut record = Map::new();
    let mut clipped_fields = Vec::new();
    if wants("id") {
        record.insert("id".into(), json!(wire::record_id(position)));
        record.insert("native_id".into(), json!(original.native_id.to_hex()));
    }
    if wants("locator") {
        let (shown, clipped) = locator(snapshot, &original);
        if clipped {
            clipped_fields.push("record.locator.entry");
        }
        record.insert("locator".into(), shown);
    }
    if wants("occurrences") {
        record.insert("occurrences".into(), json!(original.occurrences));
        match &task.occurrences {
            // The scope keeps the first occurrence and the exact count of an original.
            None => {
                record.insert("occurrence_locators".into(), json!("first_only"));
            }
            // The projection keeps every occurrence.
            Some((projection, filter)) => {
                let listed = super::facets::listing(projection, task.row, filter)?;
                if listed["clipped"] == true {
                    clipped_fields.push("record.occurrence_list.rows");
                }
                record.insert("occurrence_locators".into(), json!("projected"));
                record.insert("occurrence_list".into(), listed);
            }
        }
    }
    result.insert("record".into(), Value::Object(record));
    if wants("membership") {
        let mut membership = Map::new();
        for (name, set) in &task.sets {
            membership.insert(
                name.clone(),
                json!({"state": set.states.get(task.row)?.name()}),
            );
        }
        result.insert("membership".into(), Value::Object(membership));
    }
    // The row of the record itself, and what its explanation reads.
    let mut index_rows_read = 1;
    if wants("explanation") {
        let mut explained = Vec::with_capacity(task.sets.len() + 1);
        if let Population::Of(set) = population {
            explained.push(explain("handle", set, task.row, &mut index_rows_read)?);
        }
        for (name, set) in &task.sets {
            explained.push(explain(name, set, task.row, &mut index_rows_read)?);
        }
        result.insert("explanation".into(), Value::Array(explained));
        result.insert(
            "dependencies".into(),
            Value::Array(dependencies(&task.sets)),
        );
    }
    let mut disclosed = 0;
    let mut cost = warm_cost(index_rows_read);
    match excerpt {
        Some(excerpt) => {
            disclosed = excerpt.text.len();
            if excerpt.clipped {
                clipped_fields.push("excerpt.text");
            }
            result.insert(
                "excerpt".into(),
                json!({
                    "text": excerpt.text,
                    "bytes": disclosed,
                    "clipped": excerpt.clipped,
                    "source_bytes": excerpt.source_bytes,
                    "projection": "terminal controls and invisible characters escaped",
                }),
            );
            cost = excerpt.cost;
            cost["index_rows_read"] = json!(index_rows_read);
        }
        None if snapshot
            .retained
            .as_ref()
            .is_some_and(|retained| retained.attached.is_none()) =>
        {
            result.insert(
                "excerpt_estimate".into(),
                json!({
                    "requires": "the source, which a reopened receipt does not retain and this \
                                 host does not register: register it under the name the receipt \
                                 states, or open the source and replay the receipt's recipe",
                    "archive_scans": Value::Null,
                }),
            );
        }
        None if snapshot.retained.is_some() => {
            // The registered source of a reopened receipt (task 3.2): its record count
            // and size are not retained, so the bound is the archive's own size.
            result.insert(
                "excerpt_estimate".into(),
                json!({
                    "requires": "one read of the registered source up to the record, refused \
                                 when the archive's SHA-256 is not the receipt's",
                    "archive_scans": 1,
                    "records_at_most": Value::Null,
                    "bytes_packed_at_most": std::fs::metadata(&snapshot.path)
                        .map_or(Value::Null, |meta| json!(meta.len())),
                }),
            );
        }
        None => {
            // The text of a record is not kept: an excerpt is another read of the
            // source up to the record. What that takes at most is stated before a
            // client asks for it (performance.md, "Read and index only what the
            // investigation needs").
            let selected = snapshot.scope.selected_bytes().unwrap_or_default();
            result.insert(
                "excerpt_estimate".into(),
                json!({
                    "requires": "one read of the source up to the record",
                    "archive_scans": 1,
                    "records_at_most": snapshot.scope.completeness().records_scanned,
                    "bytes_unpacked_at_most": selected.unpacked,
                }),
            );
        }
    }
    let mut disclosure = shared.disclosure(snapshot);
    disclosure["excerpt_bytes"] = json!(disclosed);
    result.insert("disclosure".into(), disclosure);
    result.insert("cost".into(), cost);
    result.insert("applied_limits".into(), applied_limits(1));
    result.insert(
        "clipping".into(),
        json!({"clipped": !clipped_fields.is_empty(), "fields": clipped_fields}),
    );
    result.insert("page".into(), Value::Null);
    let payload = wire::with_response_bytes(Value::Object(result));
    if wire::transport_bytes(&payload) > PAYLOAD_TRANSPORT_BYTES {
        // What the result grows with is the request's: the sets it names.
        return Err(Fault::invalid(
            "the evidence of this record with these `sets` does not fit the response \
             limit; name fewer sets or project fewer fields",
        ));
    }
    Ok(payload)
}

/// Checks, before anything is read, that this session may be shown an excerpt of the
/// snapshot, and returns the most bytes it may be shown.
pub(crate) fn excerpt_limit(shared: &Shared, snapshot: &Snapshot) -> Result<usize, Fault> {
    match shared.config.profile {
        DisclosureProfile::PrivateLocal => Ok(MAX_EXCERPT_BYTES),
        DisclosureProfile::PublicDevelopment if !snapshot.public => Err(Fault::new(
            "disclosure_refused",
            "the host runs the public-development profile and this source is not declared \
             a public fixture; no excerpt of it is shown",
        )),
        DisclosureProfile::PublicDevelopment => match shared.remaining_evidence() {
            Some(0) | None => Err(Fault::new(
                "disclosure_refused",
                "the evidence allowance of this session is used up; counts, handles and \
                 memberships stay available",
            )),
            Some(left) => Ok(MAX_EXCERPT_BYTES.min(usize::try_from(left).unwrap_or(usize::MAX))),
        },
    }
}

/// Reads the excerpt of the record of `task` from the source and returns its
/// evidence: one admitted read of the source, ended at the record.
pub(crate) fn evidence_with_excerpt(
    worker: &mut Worker<'_>,
    task: &EvidenceTask,
) -> Result<String, Fault> {
    let shared = worker.shared;
    let snapshot = task.population.snapshot().clone();
    let limit = excerpt_limit(shared, &snapshot)?;
    let position = snapshot.scope.row(task.row)?.id.0;
    worker.budget.hold(worker.base);
    worker.budget.require_whole(
        SCAN_FIXED_BYTES,
        "reading the excerpt of one record from its source",
    )?;
    let held = worker.base.saturating_add(SCAN_FIXED_BYTES);
    worker.budget.hold(held);
    let started = std::time::Instant::now();
    let mut found: Option<(String, bool, u64)> = None;
    let mut scanned = 0u64;
    let ended = scan(worker, &snapshot, held, &mut |logs| {
        for (text, at) in rows_of(logs)? {
            scanned += 1;
            if at == position {
                let (shown, clipped) = wire::display(text, limit);
                found = Some((shown, clipped, text.len() as u64));
                return Ok(false);
            }
        }
        Ok(true)
    });
    worker.budget.hold(worker.base);
    ended?;
    let (text, clipped, source_bytes) = found.ok_or_else(|| {
        Fault::refused(
            "the record was not found when its source was read again; the source no \
             longer reads as the snapshot bound it, open it again",
        )
    })?;
    if shared.config.profile == DisclosureProfile::PublicDevelopment {
        let mut left = shared
            .allowance
            .lock()
            .unwrap_or_else(|held| held.into_inner());
        *left = left.saturating_sub(text.len() as u64);
    }
    shared
        .activity
        .evidence_bytes
        .fetch_add(text.len() as u64, Ordering::Relaxed);
    let report = shared.usage.report();
    let excerpt = Excerpt {
        text,
        clipped,
        source_bytes,
        cost: json!({
            "archive_scans": 1,
            "rows_scored": 0,
            "distinct_originals_read": scanned,
            "read_ended_at_record": true,
            "elapsed_ms": started.elapsed().as_millis() as u64,
            "queue_ms": worker.queue_ms,
            "memory_limit_bytes": report.memory_limit_bytes,
            "server_counted_peak_bytes": report.counted_peak_bytes,
            "server_process_peak_bytes": super::process::peak_bytes(),
            "response_bytes": 0,
        }),
    };
    evidence(shared, task, Some(excerpt))
}
