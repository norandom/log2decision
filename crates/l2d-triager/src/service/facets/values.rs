//! The values of one field, a page at a time.

use std::time::Instant;

use serde_json::json;

use super::super::ops::{Worker, share_of};
use super::super::project::{
    Filter, SOURCE_FIELD, VALUE_INVALID, VALUE_MISSING, VALUE_OVERFLOW, resolve,
};
use super::super::wire::{self, Fault};
use super::{
    CLASS_BYTES, Class, FacetTask, Named, SHOWN_VALUE_BYTES, VIEW_FIXED_BYTES, WALK_BYTES, after,
    binding, charge, definition, finish, head, page, population_block, walk, warm,
};

pub(super) fn values(
    worker: &mut Worker<'_>,
    task: &FacetTask,
    field: Named,
    limit: usize,
    cursor: &Option<String>,
) -> Result<String, Fault> {
    let started = Instant::now();
    let projection = &task.projection;
    let name = match field {
        Named::Source => SOURCE_FIELD.to_string(),
        Named::Field(field) => projection.spec.fields[field].name.clone(),
    };
    let binding = binding(worker.shared, task, "fields", &name);
    let from = after(cursor, &binding)?;
    let values = match field {
        Named::Source => projection.entries(),
        Named::Field(field) => projection.dictionaries[field].values.len(),
    };
    let held = worker.base;
    let held = charge(
        worker,
        held,
        WALK_BYTES + VIEW_FIXED_BYTES + values as u64 * (CLASS_BYTES + 4) + 3 * CLASS_BYTES,
        "counting the values of a field: a block of the table and of the population, and a \
         counter for every retained value,",
    )?;
    let filter = Filter::of(&task.population);
    let resolved = resolve(&filter, projection)?;
    let mut counts = vec![Class::default(); values];
    let (mut missing, mut invalid, mut overflow, mut total) = (
        Class::default(),
        Class::default(),
        Class::default(),
        Class::default(),
    );
    let read = walk(
        worker.cancel,
        projection,
        &task.population,
        &resolved,
        &mut |occurrence| {
            total.add(occurrence.row);
            let id = match field {
                Named::Source => occurrence.entry(),
                Named::Field(field) => occurrence.ids[field],
            };
            match id {
                VALUE_MISSING => missing.add(occurrence.row),
                VALUE_INVALID => invalid.add(occurrence.row),
                VALUE_OVERFLOW => overflow.add(occurrence.row),
                id => counts[id as usize].add(occurrence.row),
            }
        },
    )?;
    let text = |id: u32| -> &str {
        match field {
            Named::Source => projection.entry_path(id),
            Named::Field(field) => projection.value(field, id).unwrap_or(""),
        }
    };
    let mut order: Vec<u32> = (0..values as u32)
        .filter(|id| counts[*id as usize].occurrences > 0)
        .collect();
    order.sort_by(|a, b| {
        counts[*b as usize]
            .occurrences
            .cmp(&counts[*a as usize].occurrences)
            .then_with(|| text(*a).cmp(text(*b)))
    });
    let from = (from as usize).min(order.len());
    let mut disclosed = 0u64;
    let kv = matches!(field, Named::Field(field) if projection.spec.fields[field].per_original());
    let (rows, next, cut) = page(order.len(), from, limit, &mut |at| {
        let id = order[at];
        let value = text(id);
        let (shown, clipped) = wire::display(value, SHOWN_VALUE_BYTES);
        if kv {
            disclosed += value.len() as u64;
        }
        let kind = match field {
            Named::Source => "string",
            Named::Field(field) if projection.dictionaries[field].numeric[id as usize] => "number",
            Named::Field(_) => "string",
        };
        let counted = counts[id as usize];
        json!({"value": shown, "value_clipped": clipped, "type": kind,
               "distinct_originals": counted.originals, "occurrences": counted.occurrences,
               "share": share_of(counted.occurrences, total.occurrences)})
    });
    // A value read from a record's text is evidence of the source: it is shown only as
    // the disclosure profile allows and counted against the session's allowance.
    if disclosed > 0 {
        worker
            .shared
            .disclose(task.population.snapshot(), disclosed)?;
    }
    let returned = rows.len();
    let overflowing = overflow.occurrences > 0;
    let mut result = head("fields", task);
    result.insert(
        "population".into(),
        population_block(&task.population, &filter, &total),
    );
    result.insert(
        "field".into(),
        json!({
            "name": name,
            "definition": definition(projection, match field {
                Named::Source => None,
                Named::Field(field) => Some(field),
            }),
            "values": rows,
            "missing": missing.json(),
            "invalid": invalid.json(),
            "overflow": overflow.json(),
            "distinct_values": {"count": order.len(), "exact": !overflowing,
                                "retained_limit": projection.spec.max_values},
            "value_counts_exact": true,
            "order": "occurrences descending, then value ascending",
            "ranking_exact": !overflowing,
            "ranking": if overflowing {
                "among retained values only: a value beyond the retained limit is counted as \
                 overflow and may occur more often than a value listed"
            } else {
                "over every value that occurs"
            },
            "unit": "occurrences of the members that pass the occurrence filter, and their \
                     distinct originals; shares are of the counted occurrences",
        }),
    );
    result.insert(
        "page".into(),
        json!({
            "returned": returned,
            "values_total": order.len(),
            "next_cursor": (next < order.len()).then(|| wire::cursor(next as u64, &binding)),
            "cut_by_bytes": cut,
        }),
    );
    result.insert(
        "disclosure".into(),
        worker.shared.disclosure(task.population.snapshot()),
    );
    let mut cost = warm(read);
    cost["elapsed_ms"] = json!(started.elapsed().as_millis() as u64);
    result.insert("cost".into(), cost);
    drop(counts);
    drop(order);
    worker.budget.hold(held);
    finish(result, returned)
}
