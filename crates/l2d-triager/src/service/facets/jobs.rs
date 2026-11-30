//! The view jobs: their tasks, the head and cursor of their results, the job that runs
//! a fields or histogram view, and a page of rows.

use std::sync::Arc;
use std::time::Instant;

use serde_json::{Map, Value, json};

use super::super::ops::{Done, Worker};
use super::super::project::{Filter, Projection};
use super::super::state::{Population, Shared};
use super::super::wire::{self, Fault, MAX_ROWS, PAYLOAD_TRANSPORT_BYTES, applied_limits};
use super::{Class, PAGE_TRANSPORT_BYTES, histogram, population_block, summary_for, values};

// --- The view jobs ----------------------------------------------------------------------

/// Which field a values page counts.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Named {
    Source,
    Field(usize),
}

pub(crate) enum FacetKind {
    /// Every field, without values.
    Summary,
    /// The values of one field, most occurrences first, a page at a time.
    Values {
        field: Named,
        limit: usize,
        cursor: Option<String>,
    },
    /// The time histogram, or the occurrences by entry when there is no time.
    Histogram {
        bucket_seconds: Option<i64>,
        limit: usize,
        cursor: Option<String>,
    },
}

pub(crate) struct FacetTask {
    pub population: Population,
    pub projection: Arc<Projection>,
    pub kind: FacetKind,
}

pub(super) fn head(view: &str, task: &FacetTask) -> Map<String, Value> {
    let mut head = super::inspect::head(view, &task.population);
    head.insert(
        "projection".into(),
        json!({"handle": task.projection.handle, "revision": task.projection.revision}),
    );
    head
}

pub(super) fn warm(read: u64) -> Value {
    json!({"archive_scans": 0, "rows_scored": 0, "rows_encoded": 0, "genai_rows_submitted": 0,
           "index_rows_read": read, "occurrence_records_read": read, "response_bytes": 0})
}

pub(super) fn finish(mut result: Map<String, Value>, rows: usize) -> Result<String, Fault> {
    result.insert("applied_limits".into(), applied_limits(rows));
    let mut payload = wire::with_response_bytes(Value::Object(result));
    if wire::transport_bytes(&payload) > PAYLOAD_TRANSPORT_BYTES {
        return Err(Fault::runtime(
            "an inspect result does not fit the response limit",
        ));
    }
    // The job table keeps the result: it takes what its text does, no more.
    payload.shrink_to_fit();
    Ok(payload)
}

/// The cursor binding of a page of `view` over `task`.
pub(super) fn binding(shared: &Shared, task: &FacetTask, view: &str, extra: &str) -> String {
    wire::cursor_binding(
        &shared.config.project,
        &[
            task.population.handle(),
            task.population.revision(),
            &task.projection.handle,
            &task.projection.revision,
            view,
            extra,
        ],
    )
}

pub(super) fn after(cursor: &Option<String>, binding: &str) -> Result<u64, Fault> {
    match cursor {
        None => Ok(0),
        Some(cursor) => wire::cursor_position(cursor, binding).ok_or_else(|| {
            Fault::new(
                "stale_cursor",
                "`cursor` was issued for another handle, revision, projection, field or \
                 view; start again without it",
            )
        }),
    }
}

/// Runs a fields or histogram view.
pub(crate) fn run(worker: &mut Worker<'_>, task: &FacetTask) -> Result<Done, Fault> {
    let held = worker.base;
    worker.budget.hold(held);
    let result = match &task.kind {
        FacetKind::Summary => {
            let started = Instant::now();
            let counted = summary_for(worker, &task.projection, &task.population, held)?;
            let mut result = head("fields", task);
            let filter = Filter::of(&task.population);
            let total = Class {
                originals: counted["counted"]["distinct_originals"]
                    .as_u64()
                    .unwrap_or(0),
                occurrences: counted["counted"]["occurrences"].as_u64().unwrap_or(0),
                last: 0,
            };
            result.insert(
                "population".into(),
                population_block(&task.population, &filter, &total),
            );
            let read = counted["records_read"].as_u64().unwrap_or(0);
            result.insert("unit".into(), counted["unit"].clone());
            result.insert("fields".into(), counted["fields"].clone());
            let mut cost = warm(read);
            cost["elapsed_ms"] = json!(started.elapsed().as_millis() as u64);
            result.insert("cost".into(), cost);
            result.insert(
                "disclosure".into(),
                worker.shared.disclosure(task.population.snapshot()),
            );
            result.insert("page".into(), Value::Null);
            finish(result, 0)?
        }
        FacetKind::Values {
            field,
            limit,
            cursor,
        } => values(worker, task, *field, *limit, cursor)?,
        FacetKind::Histogram {
            bucket_seconds,
            limit,
            cursor,
        } => histogram(worker, task, *bucket_seconds, *limit, cursor)?,
    };
    worker.budget.hold(worker.base);
    Ok(Done {
        result,
        commit: None,
    })
}

/// A page of rows built while it fits [`PAGE_TRANSPORT_BYTES`]: `rows` gives the row
/// at each position of `order` from `from` on.
pub(super) fn page(
    order_len: usize,
    from: usize,
    limit: usize,
    row: &mut dyn FnMut(usize) -> Value,
) -> (Vec<Value>, usize, bool) {
    let mut rows = Vec::with_capacity(limit.min(MAX_ROWS));
    let mut bytes = 0;
    let mut at = from;
    let mut cut = false;
    while at < order_len && rows.len() < limit {
        let value = row(at);
        let cost = wire::transport_bytes(&value.to_string());
        if bytes + cost > PAGE_TRANSPORT_BYTES && !rows.is_empty() {
            cut = true;
            break;
        }
        bytes += cost;
        rows.push(value);
        at += 1;
    }
    (rows, at, cut)
}
