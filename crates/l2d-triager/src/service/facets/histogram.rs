//! The time histogram and its bucket width, and `time_unavailable` with the occurrences
//! by archive entry as its labelled alternative.

use std::time::Instant;

use serde_json::{Value, json};

use super::super::ops::Worker;
use super::super::project::{Filter, SOURCE_FIELD, iso, resolve};
use super::super::wire::{self, Fault};
use super::{
    BUCKET_WIDTHS, CLASS_BYTES, Class, FacetTask, MAX_BUCKETS, Times, VIEW_FIXED_BYTES, WALK_BYTES,
    after, binding, charge, finish, head, page, population_block, times, walk, warm,
};

/// The smallest of [`BUCKET_WIDTHS`] that draws `[low, high]` in at most
/// [`MAX_BUCKETS`] buckets.
fn auto_width(low: i64, high: i64) -> Option<i64> {
    BUCKET_WIDTHS
        .iter()
        .copied()
        .find(|width| buckets_of(low, high, *width) <= MAX_BUCKETS)
}

fn buckets_of(low: i64, high: i64, width: i64) -> u64 {
    (high.div_euclid(width) - low.div_euclid(width) + 1) as u64
}

pub(super) fn histogram(
    worker: &mut Worker<'_>,
    task: &FacetTask,
    asked: Option<i64>,
    limit: usize,
    cursor: &Option<String>,
) -> Result<String, Fault> {
    let started = Instant::now();
    let projection = &task.projection;
    let held = worker.base;
    let filter = Filter::of(&task.population);
    let resolved = resolve(&filter, projection)?;
    let held = charge(
        worker,
        held,
        WALK_BYTES + VIEW_FIXED_BYTES + MAX_BUCKETS * CLASS_BYTES,
        "drawing a time histogram: a block of the table and of the population, and a \
         counter for every bucket,",
    )?;
    // An undeclared timestamp is answered with what is missing before a job is
    // scheduled (`projection_missing`); `time_unavailable` is for a declared one.
    let Some(time) = projection.spec.time.clone() else {
        return Err(Fault::runtime(
            "a histogram was scheduled over a projection that declares no timestamp",
        ));
    };
    let counted = times(worker.cancel, projection, &task.population, &resolved)?;
    let Some((low, high)) = counted.range else {
        return alternative(
            worker,
            task,
            held,
            "no counted occurrence has a valid timestamp",
            Some(&counted),
            limit,
            cursor,
            started,
        );
    };
    let width = match asked {
        Some(width) => {
            if buckets_of(low, high, width) > MAX_BUCKETS {
                return Err(Fault::new(
                    "too_many_buckets",
                    format!(
                        "the counted occurrences span {} to {}: {} buckets of {width} s, more \
                         than {MAX_BUCKETS}; the smallest width that draws them is {} s, or \
                         drill into a bucket first",
                        iso(low),
                        iso(high),
                        buckets_of(low, high, width),
                        auto_width(low, high).map_or("none".into(), |width| width.to_string())
                    ),
                ));
            }
            width
        }
        None => auto_width(low, high).ok_or_else(|| {
            Fault::new(
                "too_many_buckets",
                format!(
                    "the counted occurrences span {} to {}, more than {MAX_BUCKETS} buckets of \
                     the widest width; drill into a part of the range first",
                    iso(low),
                    iso(high)
                ),
            )
        })?,
    };
    let first = low.div_euclid(width) * width;
    let count = buckets_of(low, high, width) as usize;
    let mut buckets = vec![Class::default(); count];
    let read = walk(
        worker.cancel,
        projection,
        &task.population,
        &resolved,
        &mut |occurrence| {
            if occurrence.has_time() {
                let at = ((occurrence.time - first) / width) as usize;
                buckets[at].add(occurrence.row);
            }
        },
    )?;
    let rows: Vec<Value> = buckets
        .iter()
        .enumerate()
        .map(|(at, bucket)| {
            json!({"start": iso(first + at as i64 * width),
                   "distinct_originals": bucket.originals, "occurrences": bucket.occurrences})
        })
        .collect();
    let mut result = head("histogram", task);
    result.insert(
        "population".into(),
        population_block(&task.population, &filter, &counted.total),
    );
    result.insert(
        "time".into(),
        json!({
            "field": "_time",
            "declared": time.describe(),
            "timezone": "UTC",
            "bucket_seconds": width,
            "bucket_boundaries": "[start, start + bucket_seconds), aligned to multiples of the \
                                  width since 1970-01-01T00:00:00Z",
            "range": {"start": iso(first), "end": iso(first + count as i64 * width)},
            "observed": {"earliest": iso(low), "latest": iso(high)},
            "buckets": rows,
            "with_time": counted.with_time.json(),
            "missing_time": counted.missing.json(),
            "invalid_time": counted.invalid.json(),
            "unit": "occurrences with their distinct originals; an original is counted once in \
                     each bucket one of its counted occurrences falls in",
            "exact": true,
        }),
    );
    result.insert("page".into(), Value::Null);
    let mut cost = warm(counted.read + read);
    cost["elapsed_ms"] = json!(started.elapsed().as_millis() as u64);
    result.insert("cost".into(), cost);
    drop(buckets);
    worker.budget.hold(held);
    finish(result, count)
}

/// `time_unavailable`: the occurrences by archive entry in directory order, labelled as
/// what they are, with the occurrences without a time when a timestamp was declared.
#[allow(clippy::too_many_arguments)]
fn alternative(
    worker: &mut Worker<'_>,
    task: &FacetTask,
    held: u64,
    reason: &str,
    counted: Option<&Times>,
    limit: usize,
    cursor: &Option<String>,
    started: Instant,
) -> Result<String, Fault> {
    let projection = &task.projection;
    let entries = projection.entries();
    let held = charge(
        worker,
        held,
        entries as u64 * CLASS_BYTES,
        "counting the occurrences of a population by archive entry,",
    )?;
    let binding = binding(worker.shared, task, "histogram", "entries");
    let from = after(cursor, &binding)? as usize;
    let filter = Filter::of(&task.population);
    let resolved = resolve(&filter, projection)?;
    let mut by_entry = vec![Class::default(); entries];
    let mut total = Class::default();
    let read = walk(
        worker.cancel,
        projection,
        &task.population,
        &resolved,
        &mut |occurrence| {
            total.add(occurrence.row);
            by_entry[occurrence.entry() as usize].add(occurrence.row);
        },
    )?;
    let order: Vec<usize> = (0..entries)
        .filter(|entry| by_entry[*entry].occurrences > 0)
        .collect();
    let from = from.min(order.len());
    let (rows, next, cut) = page(order.len(), from, limit, &mut |at| {
        let entry = order[at];
        let (shown, clipped) =
            wire::display(projection.entry_path(entry as u32), wire::MAX_PATH_BYTES);
        json!({"entry": shown, "entry_clipped": clipped, "entry_index": entry,
               "distinct_originals": by_entry[entry].originals,
               "occurrences": by_entry[entry].occurrences})
    });
    let returned = rows.len();
    let mut result = head("histogram", task);
    result.insert("status".into(), json!("time_unavailable"));
    result.insert(
        "population".into(),
        population_block(&task.population, &filter, &total),
    );
    result.insert(
        "time".into(),
        json!({
            "available": false,
            "reason": reason,
            "declared": projection.spec.time.as_ref().map(|time| time.describe()),
            "with_time": counted.map(|counted| counted.with_time.json()),
            "missing_time": counted.map(|counted| counted.missing.json()),
            "invalid_time": counted.map(|counted| counted.invalid.json()),
        }),
    );
    result.insert(
        "alternative".into(),
        json!({
            "kind": "entry_order",
            "label": "occurrences by archive entry in directory order; this is not time",
            "field": SOURCE_FIELD,
            "drill": "refine with {\"kind\": \"field\", \"field\": \"source\", \"value\": ENTRY}",
            "rows": rows,
            "unit": "occurrences with their distinct originals; an original is counted once in \
                     each entry one of its counted occurrences was read from",
        }),
    );
    result.insert(
        "page".into(),
        json!({
            "returned": returned,
            "entries_total": order.len(),
            "next_cursor": (next < order.len()).then(|| wire::cursor(next as u64, &binding)),
            "cut_by_bytes": cut,
        }),
    );
    let mut cost = warm(read + counted.map_or(0, |counted| counted.read));
    cost["elapsed_ms"] = json!(started.elapsed().as_millis() as u64);
    result.insert("cost".into(), cost);
    drop(by_entry);
    worker.budget.hold(held);
    finish(result, returned)
}
