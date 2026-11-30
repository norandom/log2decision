//! Field and time views over an occurrence projection (triager task 3.1; requirements
//! 2.4, 4.3, 5.2, 6.1 and 6.3): the fields of a population with typed counts, missing,
//! invalid and overflowing values; the values of one field; the time histogram with
//! its timestamp field, zone, range, bucket width and the occurrences without a time,
//! or `time_unavailable` with the occurrences by archive entry as the labelled
//! alternative; the drill into a field value or a time bucket, which makes a child
//! view on the same snapshot; and the occurrences of one original for its evidence.
//!
//! Every count is of occurrences and of distinct originals, both exact. An occurrence
//! counts when its original is a member of the population and, for a field or time
//! view, when it passes the view's occurrence filter: filtering to one host or bucket
//! selects the matching occurrences and their distinct originals (design.md, "What the
//! foundation already supplies"). An original is counted once in each value or bucket
//! one of its counted occurrences has, so a repeated original read from two entries
//! counts in both.
//!
//! These read the committed table of a projection and the membership of the
//! population, and nothing else: no source, no score, no model (requirement 6.3).
//! They run as jobs on the worker, within shares they ask the budget for: the block a
//! table is read through, a block of the population and one counter per value.

use std::sync::atomic::{AtomicBool, Ordering};

use l2d_core::L2dError;
use serde_json::{Map, Value, json};

use super::membership::{State, States, code_in};
use super::ops::Worker;
use super::project::{
    Filter, Occurrence, Projection, READER_BYTES, READER_RECORDS, Reader, Resolved, SOURCE_FIELD,
    VALUE_INVALID, VALUE_OVERFLOW, iso, resolve,
};
use super::state::{Population, Producer, Set};
use super::tables::BLOCK_ROWS;
use super::wire::{self, Fault, cancelled};

// The children keep their paths `super::<module>::...` of the service's modules:
// these imports make them resolve through this module.
use super::{inspect, project};

mod drill;
mod fields;
mod histogram;
mod jobs;
mod values;

use fields::{Times, times};
use histogram::histogram;
use jobs::{after, binding, finish, head, page, warm};
use values::values;

pub(crate) use drill::{DrillTask, drill};
pub(crate) use fields::{summary_for, time_for};
pub(crate) use jobs::{FacetKind, FacetTask, Named, run};

/// What a walk over a table holds: the buffer the table is read through and a block of
/// the population's membership.
pub(crate) const WALK_BYTES: u64 = READER_BYTES + States::BLOCK_BYTES as u64;
/// What a view holds beside its walk and its counters: the result on its way out and
/// the rows of a page.
const VIEW_FIXED_BYTES: u64 = 256 * 1024;
/// What one counter takes: originals, occurrences and the last row it counted.
const CLASS_BYTES: u64 = 24;
/// The most buckets of a histogram.
pub(crate) const MAX_BUCKETS: u64 = 100;
/// The bucket widths a histogram is drawn with, in seconds.
pub(crate) const BUCKET_WIDTHS: [i64; 10] = [
    1, 60, 300, 900, 3_600, 21_600, 86_400, 604_800, 2_592_000, 31_536_000,
];
/// The most a page of values or entries may take of a result, in both its forms.
const PAGE_TRANSPORT_BYTES: usize = 20 * 1024;
/// The most bytes of a value a result shows.
const SHOWN_VALUE_BYTES: usize = 512;

/// Occurrences and distinct originals of one class: a value, a bucket, missing.
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct Class {
    pub originals: u64,
    pub occurrences: u64,
    /// One more than the last row counted; the occurrences of an original are read in
    /// a row, so it is counted once.
    last: u64,
}

impl Class {
    fn add(&mut self, row: u64) {
        self.occurrences += 1;
        if self.last != row + 1 {
            self.originals += 1;
            self.last = row + 1;
        }
    }

    fn json(&self) -> Value {
        json!({"distinct_originals": self.originals, "occurrences": self.occurrences})
    }
}

/// Reads the occurrences of `population` that pass `resolved`, in the order of the
/// table, and gives each to `each`. Returns the records read.
fn walk(
    cancel: &AtomicBool,
    projection: &Projection,
    population: &Population,
    resolved: &Resolved,
    each: &mut dyn FnMut(&Occurrence),
) -> Result<u64, L2dError> {
    let mut reader = Reader::new(projection, 0);
    let mut block = vec![0u8; States::BLOCK_BYTES];
    let mut current = u64::MAX;
    while let Some(occurrence) = reader.next()? {
        if reader.read.is_multiple_of(16 * READER_RECORDS as u64) && cancel.load(Ordering::Relaxed)
        {
            return Err(cancelled());
        }
        let first = occurrence.row - occurrence.row % BLOCK_ROWS;
        if first != current {
            population.read_block(first, &mut block)?;
            current = first;
        }
        if code_in(&block, (occurrence.row - first) as usize) != State::In as u8 {
            continue;
        }
        if resolved.passes(&occurrence) {
            each(&occurrence);
        }
    }
    Ok(reader.read)
}

/// Asks the budget for `bytes` beside `held` and holds them.
fn charge(worker: &mut Worker<'_>, held: u64, bytes: u64, what: &str) -> Result<u64, Fault> {
    worker.budget.hold(held);
    worker.budget.require_whole(bytes, what)?;
    worker.budget.hold(held.saturating_add(bytes));
    Ok(held.saturating_add(bytes))
}

/// The population block of a view's result: whose occurrences were counted.
fn population_block(population: &Population, filter: &Filter, total: &Class) -> Value {
    let (originals, occurrences) = population.size();
    json!({
        "handle": population.handle(),
        "members": {"distinct_originals": originals, "occurrences": occurrences},
        "occurrence_filter": filter.describe(),
        "counted": total.json(),
        "unit": "occurrences of the members that pass the occurrence filter, and their \
                 distinct originals",
    })
}

fn definition(projection: &Projection, field: Option<usize>) -> Value {
    match field {
        None => json!({"name": SOURCE_FIELD, "from": "built_in",
                       "meaning": "the archive entry the occurrence was read from"}),
        Some(field) => projection.spec.fields[field].describe(),
    }
}

// --- The occurrences of one original ------------------------------------------------------

/// The records an evidence listing reads at a time, and the most it lists.
const LISTING_RECORDS: usize = 64;
pub(crate) const MAX_LISTED: usize = 25;
/// The most a listing may take of an evidence result, in both its forms.
const LISTING_TRANSPORT_BYTES: usize = 6 * 1024;
/// What a listing holds on the calling thread: its block of records. Part of the
/// adapter's share ([`super::ADAPTER_FIXED_BYTES`]).
pub(crate) const LISTING_BYTES: u64 =
    (LISTING_RECORDS * super::project::MAX_RECORD_BYTES) as u64 + 16 * 1024;

/// Every occurrence of the original in `row`, from the projection: entry and line, the
/// time, the entry-derived field values and whether it passes `filter` (the drill-back
/// from a field or time view to the original in the wider scope). The first
/// [`MAX_LISTED`] by position are listed; all are counted.
pub(crate) fn listing(projection: &Projection, row: u64, filter: &Filter) -> Result<Value, Fault> {
    let resolved = resolve(filter, projection)?;
    let width = projection.width;
    let fields = projection.spec.fields.len();
    let mut at = projection.first_of_row(row)?;
    let mut buffer = vec![0u8; LISTING_RECORDS * width];
    let (mut total, mut matching) = (0u64, 0u64);
    let mut rows = Vec::new();
    let mut bytes = 0usize;
    let mut cut = false;
    'read: while at < projection.records {
        let now = (projection.records - at).min(LISTING_RECORDS as u64) as usize;
        projection
            .table
            .read(at * width as u64, &mut buffer[..now * width])?;
        for record in buffer[..now * width].chunks(width) {
            let occurrence = Occurrence::decode(record, fields);
            if occurrence.row != row {
                break 'read;
            }
            total += 1;
            let passes = resolved.passes(&occurrence);
            matching += u64::from(passes);
            if rows.len() < MAX_LISTED && !cut {
                let mut values = Map::new();
                for (field, spec) in projection.spec.fields.iter().enumerate() {
                    if spec.per_original() {
                        continue;
                    }
                    let id = occurrence.ids[field];
                    values.insert(
                        spec.name.clone(),
                        match projection.value(field, id) {
                            Some(value) => json!(wire::display(value, 128).0),
                            None if id == VALUE_OVERFLOW => json!({"overflow": true}),
                            None if id == VALUE_INVALID => json!({"invalid": true}),
                            None => Value::Null,
                        },
                    );
                }
                let time = if occurrence.has_time() {
                    json!(iso(occurrence.time))
                } else {
                    Value::Null
                };
                let time_state = if occurrence.has_time() {
                    "valid"
                } else if occurrence.time == super::project::TIME_MISSING {
                    "missing"
                } else {
                    "invalid"
                };
                let row = json!({
                    "entry": wire::display(projection.entry_path(occurrence.entry()), 160).0,
                    "line": occurrence.line(),
                    "time": time,
                    "time_state": if projection.spec.time.is_some() { time_state } else { "not_declared" },
                    "fields": values,
                    "in_view": passes,
                });
                let cost = wire::transport_bytes(&row.to_string());
                if bytes + cost > LISTING_TRANSPORT_BYTES {
                    cut = true;
                } else {
                    bytes += cost;
                    rows.push(row);
                }
            }
        }
        at += now as u64;
    }
    let listed = rows.len() as u64;
    Ok(json!({
        "projection": projection.handle,
        "order": "position ascending",
        "total": total,
        "listed": listed,
        "clipped": listed < total,
        "in_view": if filter.clauses.is_empty() { Value::Null } else { json!(matching) },
        "occurrence_filter": filter.describe(),
        "rows": rows,
        "meaning": "every occurrence of the original in the snapshot; `in_view` says whether \
                    it passes the occurrence filter of the handle the evidence was asked under",
    }))
}

/// The occurrences of a field or time view: its counted occurrences, for its overview.
pub(crate) fn matching(set: &Set) -> Option<Value> {
    match &set.producer {
        Producer::Occurrence { filter, .. } => {
            let result: Value = serde_json::from_str(&set.result).ok()?;
            Some(json!({
                "matching_occurrences": result["matching_occurrences"].clone(),
                "occurrence_filter": filter.describe(),
            }))
        }
        _ => None,
    }
}
