//! What a projection that is not there would take: the result that names it, with the
//! scan that would provide it.

use serde_json::{Value, json};

use super::super::ops::registry;
use super::super::state::{Population, Shared, source_not_retained};
use super::super::wire::{self, Fault, VERSION};
use super::{DEFAULT_MAX_VALUES, FieldSpec, Spec, build_fixed_bytes, dictionaries_bytes};

// --- What a projection that is not there would take -------------------------------------

/// The result that names what a request needs and the snapshot's projection does not
/// declare, with the scan that would provide it and the request that runs it
/// (performance.md, "Explicit rescan and expiry"). Nothing is scheduled.
pub(crate) fn missing(
    shared: &Shared,
    population: &Population,
    view: &str,
    needs: &Spec,
) -> Result<String, Fault> {
    let snapshot = population.snapshot();
    source_not_retained(snapshot, "an occurrence projection")?;
    let current = registry(shared).latest_projection(&snapshot.handle);
    let request = Spec {
        fields: needs.fields.clone(),
        time: needs.time.clone(),
        max_values: current
            .as_ref()
            .map_or(DEFAULT_MAX_VALUES, |projection| projection.spec.max_values),
    };
    let merged = request.merged(current.as_ref().map(|projection| &projection.spec))?;
    let missing_fields: Vec<&str> = needs
        .fields
        .iter()
        .filter(|field| {
            current
                .as_ref()
                .is_none_or(|projection| !projection.spec.fields.contains(field))
        })
        .map(|field| field.name.as_str())
        .collect();
    let missing_time = needs.time.is_some()
        && current
            .as_ref()
            .is_none_or(|projection| projection.spec.time != needs.time);
    let (originals, occurrences) = population.size();
    let completeness = snapshot.scope.completeness();
    let selected = snapshot.scope.selected_bytes().unwrap_or_default();
    let width = merged.width() as u64;
    let mut asked = json!({"v": VERSION, "snapshot": snapshot.handle});
    let mut declared = json!({
        "fields": merged.fields.iter().map(FieldSpec::describe).collect::<Vec<_>>(),
        "max_values": merged.max_values,
    });
    if let Some(time) = &merged.time {
        let mut time = time.describe();
        if let Some(object) = time.as_object_mut() {
            object.remove("field");
        }
        declared["time"] = time;
    }
    asked["projections"] = declared;
    let mut head = super::inspect::head(view, population);
    head.insert("status".into(), json!("projection_missing"));
    head.insert(
        "missing".into(),
        json!({
            "fields": missing_fields,
            "time": missing_time,
            "coverage": {
                "unit": "occurrences",
                "projected": 0,
                "not_projected": occurrences,
                "distinct_originals": originals,
                "reason": if current.is_some() {
                    "the snapshot's projection does not declare it"
                } else {
                    "the snapshot has no occurrence projection"
                },
            },
        }),
    );
    head.insert(
        "projections".into(),
        json!(current.as_ref().map(|projection| projection.describe())),
    );
    head.insert(
        "estimate".into(),
        json!({
            "requires": "one admitted read of the verified source, as a job",
            "archive_scans": 1,
            "records_to_scan": completeness.records_scanned,
            "entries_to_read": completeness.entries_read,
            "bytes_packed": selected.packed,
            "bytes_unpacked": selected.unpacked,
            "occurrences_to_project": snapshot.scope.occurrences(),
            "affected": {
                "snapshot": {"distinct_originals": snapshot.scope.originals(),
                             "occurrences": snapshot.scope.occurrences()},
                "population": {"distinct_originals": originals, "occurrences": occurrences},
            },
            "table_bytes": snapshot.scope.occurrences().saturating_mul(width),
            "memory_bytes_at_least": dictionaries_bytes(&merged) + build_fixed_bytes(&merged),
            "rows_scored": 0,
            "rows_encoded": 0,
            "genai_rows_submitted": 0,
        }),
    );
    head.insert(
        "rescan".into(),
        json!({"tool": "triager_open", "args": asked,
               "note": "keeps every declaration of the snapshot's projection; nothing runs \
                        until it is called"}),
    );
    head.insert(
        "cost".into(),
        json!({"archive_scans": 0, "rows_scored": 0,
                                       "index_rows_read": 0, "response_bytes": 0}),
    );
    let mut payload = wire::with_response_bytes(Value::Object(head));
    payload.shrink_to_fit();
    if wire::transport_bytes(&payload) > wire::PAYLOAD_TRANSPORT_BYTES {
        return Err(Fault::runtime(
            "an inspect result does not fit the response limit",
        ));
    }
    Ok(payload)
}
