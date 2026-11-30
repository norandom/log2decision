//! A page of records: of a population by record ID, or of a final work set in the order
//! of its slots, with the projected fields of each.

use serde_json::{Map, Value, json};

use super::super::allocate::Allocation;
use super::super::membership::{State, States, code_in};
use super::super::state::{Population, Shared, Snapshot};
use super::super::tables::BLOCK_ROWS;
use super::super::wire::{self, Fault, PAYLOAD_TRANSPORT_BYTES, applied_limits};
use super::{Named, fits, head, locator, warm_cost};
use crate::scope::Original;

/// The columns of a records page.
pub(crate) const RECORD_FIELDS: [&str; 4] = ["id", "locator", "occurrences", "membership"];
/// The columns of a records page of a final work set: also the slot of each member.
pub(crate) const FINAL_FIELDS: [&str; 5] =
    ["id", "locator", "occurrences", "membership", "allocation"];

/// The projected fields of one record of a page.
fn row_fields(
    snapshot: &Snapshot,
    request: &RecordsRequest<'_>,
    allocation: Option<&Allocation>,
    row: u64,
    original: &Original,
    path_clipped: &mut bool,
) -> Result<Value, Fault> {
    let mut fields = Map::new();
    for field in &request.projection {
        match *field {
            "id" => {
                fields.insert("id".into(), json!(wire::record_id(original.id.0)));
            }
            "locator" => {
                let (shown, clipped) = locator(snapshot, original);
                *path_clipped |= clipped;
                fields.insert("locator".into(), shown);
            }
            "occurrences" => {
                fields.insert("occurrences".into(), json!(original.occurrences));
            }
            "allocation" => {
                let slot = allocation.and_then(|allocation| {
                    allocation.slot_of(row).map(|(index, slot)| {
                        json!({
                            "pool": allocation.pools[slot.pool as usize].name,
                            "slot": index + 1,
                            "pool_rank": slot.rank,
                            "outside_candidate": slot.outside_candidate,
                        })
                    })
                });
                fields.insert("allocation".into(), slot.unwrap_or(Value::Null));
            }
            _ => {
                let mut membership = Map::new();
                for (name, set) in request.sets {
                    membership.insert(name.clone(), json!(set.states.get(row)?.name()));
                }
                fields.insert("membership".into(), Value::Object(membership));
            }
        }
    }
    Ok(Value::Object(fields))
}

/// One page of the members of a final work set in the order of its slots: pool by
/// pool, each in its order. The cursor continues after a slot.
pub(crate) fn final_records(
    shared: &Shared,
    request: &RecordsRequest<'_>,
    allocation: &Allocation,
) -> Result<String, Fault> {
    let population = request.population;
    let snapshot = population.snapshot();
    let mut bound: Vec<&str> = vec![population.handle(), population.revision(), "records"];
    for (name, set) in request.sets {
        bound.push(name);
        bound.push(&set.handle);
    }
    bound.push("allocation");
    bound.extend(request.projection.iter());
    let binding = wire::cursor_binding(&shared.config.project, &bound);
    let start = match request.cursor {
        None => 0,
        Some(cursor) => {
            let after = wire::cursor_position(cursor, &binding)
                .filter(|after| *after < allocation.slots.len() as u64)
                .ok_or_else(|| {
                    Fault::new(
                        "stale_cursor",
                        "the cursor was not issued for this handle, its revision, these sets, \
                         this order and this projection; start again from the first page",
                    )
                })?;
            after as usize + 1
        }
    };
    let (total_originals, total_occurrences) = population.size();
    let mut result = head("records", population);
    result.insert("sort".into(), json!(["allocation"]));
    result.insert("projection".into(), json!(request.projection));
    result.insert("applied_limits".into(), applied_limits(request.limit));
    let frame = {
        let mut frame = result.clone();
        frame.insert("rows".into(), json!([]));
        frame.insert(
            "page".into(),
            json!({
                "limit": request.limit,
                "returned": request.limit,
                "total": {"distinct_originals": total_originals, "occurrences": total_occurrences},
                "next_cursor": wire::cursor(u64::MAX, &binding),
            }),
        );
        frame.insert(
            "clipping".into(),
            json!({"clipped": true, "rows_by_bytes": true, "fields": ["locator.entry"]}),
        );
        frame.insert(
            "cost".into(),
            json!({"archive_scans": 0, "rows_scored": 0, "index_rows_read": u64::MAX,
                   "response_bytes": PAYLOAD_TRANSPORT_BYTES}),
        );
        Value::Object(frame).to_string()
    };
    let mut used = wire::transport_bytes(&frame);
    let mut shown: Vec<Value> = Vec::with_capacity(request.limit);
    let mut path_clipped = false;
    let mut by_bytes = false;
    let mut last = None;
    let mut read = 0u64;
    let end = allocation.slots.len().min(start + request.limit);
    for (index, slot) in allocation.slots[start.min(end)..end].iter().enumerate() {
        let original = snapshot.scope.row(slot.row)?;
        read += 1;
        let fields = row_fields(
            snapshot,
            request,
            Some(allocation),
            slot.row,
            &original,
            &mut path_clipped,
        )?;
        let text = fields.to_string();
        let bytes = 2 * (text.len() + 1) + wire::escape_bytes(&text);
        if used + bytes > PAYLOAD_TRANSPORT_BYTES {
            by_bytes = true;
            break;
        }
        used += bytes;
        last = Some((start + index) as u64);
        shown.push(fields);
    }
    if shown.is_empty() && start < end {
        return Err(Fault::runtime(
            "one row of this projection does not fit the response limit",
        ));
    }
    let more = by_bytes || end < allocation.slots.len();
    result.insert(
        "page".into(),
        json!({
            "limit": request.limit,
            "returned": shown.len(),
            "total": {"distinct_originals": total_originals, "occurrences": total_occurrences},
            "next_cursor": match (more, last) {
                (true, Some(last)) => json!(wire::cursor(last, &binding)),
                _ => Value::Null,
            },
        }),
    );
    let clipped_fields: Vec<&str> = if path_clipped {
        vec!["locator.entry"]
    } else {
        Vec::new()
    };
    result.insert(
        "clipping".into(),
        json!({"clipped": by_bytes || path_clipped, "rows_by_bytes": by_bytes,
               "fields": clipped_fields}),
    );
    result.insert("cost".into(), warm_cost(read));
    result.insert("rows".into(), Value::Array(shown));
    let payload = wire::with_response_bytes(Value::Object(result));
    fits(&payload)?;
    Ok(payload)
}

pub(crate) struct RecordsRequest<'a> {
    pub population: &'a Population,
    pub sets: &'a Named,
    /// The fields asked for, in the order of [`RECORD_FIELDS`].
    pub projection: Vec<&'static str>,
    pub limit: usize,
    pub cursor: Option<&'a str>,
}

/// One page of the members of a population, by record ID ascending.
///
/// The rows of the relation are in that order, so the page is the next `limit`
/// members after the row of the cursor: the codes of the population are read from
/// there on, a block at a time, until the page is full. Rows are added while the
/// serialized result stays within the byte limit, and a page cut short by bytes says
/// so and continues from its cursor.
pub(crate) fn records(shared: &Shared, request: &RecordsRequest<'_>) -> Result<String, Fault> {
    let population = request.population;
    let snapshot = population.snapshot();
    let mut bound: Vec<&str> = vec![population.handle(), population.revision(), "records"];
    for (name, set) in request.sets {
        bound.push(name);
        bound.push(&set.handle);
    }
    bound.push("record_id_ascending");
    bound.extend(request.projection.iter());
    let binding = wire::cursor_binding(&shared.config.project, &bound);
    let stale = || {
        Fault::new(
            "stale_cursor",
            "the cursor was not issued for this handle, its revision, these sets, this \
             order and this projection; start again from the first page",
        )
    };
    // The row after the one the cursor ended on.
    let start = match request.cursor {
        None => 0,
        Some(cursor) => {
            let after = wire::cursor_position(cursor, &binding).ok_or_else(stale)?;
            snapshot.scope.row_of(after)?.ok_or_else(stale)? + 1
        }
    };
    // The next `limit + 1` members: one more than the page tells whether another
    // page follows.
    let wanted = request.limit + 1;
    let mut page: Vec<u64> = Vec::with_capacity(wanted);
    let rows = snapshot.scope.originals();
    let mut read = 0u64;
    let mut within = vec![0u8; States::BLOCK_BYTES];
    let mut first = start - start % BLOCK_ROWS;
    'blocks: while first < rows {
        let in_block = population.read_block(first, &mut within)?;
        for at in (start.saturating_sub(first) as usize)..in_block {
            read += 1;
            if code_in(&within, at) == State::In as u8 {
                page.push(first + at as u64);
                if page.len() == wanted {
                    break 'blocks;
                }
            }
        }
        first += BLOCK_ROWS;
    }
    let more_rows = page.len() > request.limit;
    page.truncate(request.limit);

    let (total_originals, total_occurrences) = population.size();
    let mut result = head("records", population);
    result.insert("sort".into(), json!(["record_id_ascending"]));
    result.insert("projection".into(), json!(request.projection));
    result.insert("applied_limits".into(), applied_limits(request.limit));
    // The frame of the result with the longest values its page fields can take, so
    // that the rows are added against what is left of the byte limit.
    let frame = {
        let mut frame = result.clone();
        frame.insert("rows".into(), json!([]));
        frame.insert(
            "page".into(),
            json!({
                "limit": request.limit,
                "returned": request.limit,
                "total": {"distinct_originals": total_originals, "occurrences": total_occurrences},
                "next_cursor": wire::cursor(u64::MAX, &binding),
            }),
        );
        frame.insert(
            "clipping".into(),
            json!({"clipped": true, "rows_by_bytes": true, "fields": ["locator.entry"]}),
        );
        frame.insert(
            "cost".into(),
            json!({"archive_scans": 0, "rows_scored": 0, "index_rows_read": u64::MAX,
                   "response_bytes": PAYLOAD_TRANSPORT_BYTES}),
        );
        Value::Object(frame).to_string()
    };
    let mut used = wire::transport_bytes(&frame);
    let mut shown: Vec<Value> = Vec::with_capacity(page.len());
    let mut last = None;
    let mut path_clipped = false;
    let mut by_bytes = false;
    let allocation = population
        .as_set()
        .and_then(|set| set.allocation.as_deref());
    for row in &page {
        let original = snapshot.scope.row(*row)?;
        read += 1;
        let position = original.id.0;
        let fields = row_fields(
            snapshot,
            request,
            allocation,
            *row,
            &original,
            &mut path_clipped,
        )?;
        let text = fields.to_string();
        // A row, its comma, and both again in the text form.
        let bytes = 2 * (text.len() + 1) + wire::escape_bytes(&text);
        if used + bytes > PAYLOAD_TRANSPORT_BYTES {
            by_bytes = true;
            break;
        }
        used += bytes;
        last = Some(position);
        shown.push(fields);
    }
    let more = more_rows || by_bytes;
    if shown.is_empty() && !page.is_empty() {
        return Err(Fault::runtime(
            "one row of this projection does not fit the response limit",
        ));
    }
    result.insert(
        "page".into(),
        json!({
            "limit": request.limit,
            "returned": shown.len(),
            "total": {"distinct_originals": total_originals, "occurrences": total_occurrences},
            "next_cursor": match (more, last) {
                (true, Some(last)) => json!(wire::cursor(last, &binding)),
                _ => Value::Null,
            },
        }),
    );
    let mut clipped_fields = Vec::new();
    if path_clipped {
        clipped_fields.push("locator.entry");
    }
    result.insert(
        "clipping".into(),
        json!({
            "clipped": by_bytes || path_clipped,
            "rows_by_bytes": by_bytes,
            "fields": clipped_fields,
        }),
    );
    result.insert("cost".into(), warm_cost(read));
    result.insert("rows".into(), Value::Array(shown));
    let payload = wire::with_response_bytes(Value::Object(result));
    fits(&payload)?;
    Ok(payload)
}
