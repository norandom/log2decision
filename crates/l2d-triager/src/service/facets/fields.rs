//! The fields of a population: the fields summary with typed counts, and what its
//! occurrences hold of the declared timestamp.

use std::sync::atomic::AtomicBool;

use l2d_core::L2dError;
use serde_json::{Value, json};

use super::super::ops::Worker;
use super::super::project::{
    Filter, Projection, Resolved, SOURCE_FIELD, VALUE_INVALID, VALUE_MISSING, VALUE_OVERFLOW, iso,
    resolve,
};
use super::super::state::Population;
use super::super::wire::Fault;
use super::{CLASS_BYTES, Class, WALK_BYTES, charge, definition, walk};

// --- The fields of a population ---------------------------------------------------------

/// The fields summary of `population` within `projection`: for `source` and every
/// declared field, the occurrences and originals with a value, missing, invalid and
/// beyond the retained limit, numbers apart from strings, and how many distinct
/// retained values occur. `held` is what the caller holds.
pub(crate) fn summary_for(
    worker: &mut Worker<'_>,
    projection: &Projection,
    population: &Population,
    held: u64,
) -> Result<Value, Fault> {
    let filter = Filter::of(population);
    let resolved = resolve(&filter, projection)?;
    let fields = projection.spec.fields.len();
    let seen_bytes =
        fields as u64 * (projection.spec.max_values / 8 + 8) + projection.entries() as u64 / 8 + 8;
    let held = charge(
        worker,
        held,
        WALK_BYTES + seen_bytes + 8 * fields as u64 * CLASS_BYTES,
        "counting the fields of a population: a block of the table and of the population, \
         and a mark for every retained value,",
    )?;
    let mut seen: Vec<Vec<u64>> = (0..fields)
        .map(|_| vec![0u64; (projection.spec.max_values as usize).div_ceil(64)])
        .collect();
    let mut entries = vec![0u64; projection.entries().div_ceil(64)];
    // Per field: value, missing, invalid, overflow, number, string.
    let mut classes = vec![[Class::default(); 6]; fields];
    let mut total = Class::default();
    let read = walk(
        worker.cancel,
        projection,
        population,
        &resolved,
        &mut |occurrence| {
            total.add(occurrence.row);
            let entry = occurrence.entry() as usize;
            entries[entry / 64] |= 1 << (entry % 64);
            for (field, counted) in classes.iter_mut().enumerate() {
                let id = occurrence.ids[field];
                match id {
                    VALUE_MISSING => counted[1].add(occurrence.row),
                    VALUE_INVALID => counted[2].add(occurrence.row),
                    VALUE_OVERFLOW => {
                        counted[0].add(occurrence.row);
                        counted[3].add(occurrence.row);
                    }
                    id => {
                        counted[0].add(occurrence.row);
                        seen[field][id as usize / 64] |= 1 << (id % 64);
                        if projection.dictionaries[field].numeric[id as usize] {
                            counted[4].add(occurrence.row);
                        } else {
                            counted[5].add(occurrence.row);
                        }
                    }
                }
            }
        },
    )?;
    let mut listed = Vec::with_capacity(fields + 1);
    let distinct_entries: u64 = entries
        .iter()
        .map(|word| u64::from(word.count_ones()))
        .sum();
    listed.push(json!({
        "field": SOURCE_FIELD,
        "definition": definition(projection, None),
        "per_occurrence": true,
        "with_value": total.json(),
        "missing": Class::default().json(),
        "invalid": Class::default().json(),
        "overflow": Class::default().json(),
        "distinct_values": {"count": distinct_entries, "exact": true},
        "value_counts_exact": true,
    }));
    for (field, counted) in classes.iter().enumerate() {
        let distinct: u64 = seen[field]
            .iter()
            .map(|word| u64::from(word.count_ones()))
            .sum();
        let overflowing = counted[3].occurrences > 0;
        listed.push(json!({
            "field": projection.spec.fields[field].name,
            "definition": definition(projection, Some(field)),
            "per_occurrence": !projection.spec.fields[field].per_original(),
            "with_value": counted[0].json(),
            "missing": counted[1].json(),
            "invalid": counted[2].json(),
            "overflow": counted[3].json(),
            "types": {"number": counted[4].json(), "string": counted[5].json()},
            "distinct_values": {
                "count": distinct,
                "exact": !overflowing,
                "retained_limit": projection.spec.max_values,
                "meaning": if overflowing {
                    "retained values that occur; values beyond the retained limit are \
                     counted as overflow and not told apart"
                } else {
                    "every distinct value that occurs"
                },
            },
            "value_counts_exact": !overflowing,
        }));
    }
    drop(seen);
    drop(entries);
    worker.budget.hold(held);
    Ok(json!({
        "unit": "occurrences, with their distinct originals; an original is counted in each \
                 class one of its counted occurrences is in",
        "counted": total.json(),
        "records_read": read,
        "fields": listed,
    }))
}

/// What the occurrences of `population` hold of the declared timestamp: with a valid
/// time, missing, invalid, and the earliest and latest time. `null` without one.
pub(crate) fn time_for(
    worker: &mut Worker<'_>,
    projection: &Projection,
    population: &Population,
    held: u64,
) -> Result<Value, Fault> {
    let Some(time) = &projection.spec.time else {
        return Ok(Value::Null);
    };
    charge(
        worker,
        held,
        WALK_BYTES,
        "counting the times of a population: a block of the table and of the population,",
    )?;
    let filter = Filter::of(population);
    let resolved = resolve(&filter, projection)?;
    let counted = times(worker.cancel, projection, population, &resolved)?;
    worker.budget.hold(held);
    Ok(json!({
        "field": "_time",
        "declared": time.describe(),
        "timezone": "UTC",
        "with_time": counted.with_time.json(),
        "missing_time": counted.missing.json(),
        "invalid_time": counted.invalid.json(),
        "observed": counted.range.map(|(earliest, latest)| json!({
            "earliest": iso(earliest), "latest": iso(latest)})),
    }))
}

pub(super) struct Times {
    pub(super) with_time: Class,
    pub(super) missing: Class,
    pub(super) invalid: Class,
    pub(super) total: Class,
    pub(super) range: Option<(i64, i64)>,
    pub(super) read: u64,
}

pub(super) fn times(
    cancel: &AtomicBool,
    projection: &Projection,
    population: &Population,
    resolved: &Resolved,
) -> Result<Times, L2dError> {
    let mut counted = Times {
        with_time: Class::default(),
        missing: Class::default(),
        invalid: Class::default(),
        total: Class::default(),
        range: None,
        read: 0,
    };
    counted.read = walk(
        cancel,
        projection,
        population,
        resolved,
        &mut |occurrence| {
            counted.total.add(occurrence.row);
            if occurrence.has_time() {
                counted.with_time.add(occurrence.row);
                counted.range = Some(match counted.range {
                    None => (occurrence.time, occurrence.time),
                    Some((low, high)) => (low.min(occurrence.time), high.max(occurrence.time)),
                });
            } else if occurrence.time == super::project::TIME_MISSING {
                counted.missing.add(occurrence.row);
            } else {
                counted.invalid.add(occurrence.row);
            }
        },
    )?;
    Ok(counted)
}
