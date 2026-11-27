//! The schemas of `triager_inspect` and `triager_job`.

use serde_json::{Value, json};

use super::super::wire::{DEFAULT_ROWS, MAX_ROWS};
use super::{handle, key, output, sets, tool, version};

pub(super) fn inspect() -> Value {
    tool(
        "triager_inspect",
        "Inspect counts, regions, records or evidence",
        "Read a snapshot, selection or view. `overview` states what it is and what the \
         server did so far; `regions` counts every combination of up to three named sets \
         in both units, known and not evaluated apart; `records` pages members by record \
         ID with an opaque cursor; `evidence` explains one record and, when `excerpt` is \
         projected, reads its text from the source as a job, and lists every occurrence of \
         the record once the snapshot is projected. `fields` counts the projected fields of \
         the population (typed counts, missing, invalid and overflowing values), or with \
         `field` its values a page at a time; `histogram` draws the timestamp in at most 100 \
         buckets with its field, zone, range and width and the occurrences without a time, or \
         returns `time_unavailable` with the occurrences by archive entry as a labelled \
         alternative. Both count occurrences and their distinct originals, run as jobs over \
         the occurrence projection and read no source; a field or timestamp no projection \
         declares returns `projection_missing` with the scan that would provide it and the \
         request that runs it. Results state the snapshot, revision, units, coverage, the \
         applied limits, clipping and the page.",
        json!({
            "type": "object",
            "additionalProperties": false,
            "required": ["v", "handle", "view"],
            "properties": {
                "v": version(),
                "handle": handle("Snapshot, selection or view."),
                "view": {"enum": ["overview", "regions", "records", "evidence", "fields",
                                  "histogram"]},
                "sets": sets("Named sets: the regions to count, or the membership columns."),
                "field": {"type": "string", "minLength": 1, "maxLength": 64,
                          "description": "fields: the field whose values are paged, or `source`."},
                "bucket_seconds": {"enum": [1, 60, 300, 900, 3600, 21600, 86400, 604800,
                                            2592000, 31536000],
                                   "description": "histogram: the bucket width; without it the smallest that draws the range in 100 buckets."},
                "projection": {
                    "type": "array", "uniqueItems": true, "minItems": 1,
                    "items": {"enum": ["id", "locator", "occurrences", "membership",
                                       "allocation", "explanation", "excerpt"]},
                    "description": "records: id, locator, occurrences, membership, and of a \
                                    final work set allocation. evidence: id, locator, \
                                    occurrences, membership, explanation and excerpt (not \
                                    projected by default)."
                },
                "limit": {"type": "integer", "minimum": 1, "maximum": MAX_ROWS,
                          "default": DEFAULT_ROWS},
                "cursor": {"type": "string", "maxLength": 64,
                           "description": "From `page.next_cursor` of the same request."},
                "sort": {"enum": [["record_id_ascending"], ["allocation"]],
                         "description": "A final work set is paged by `allocation` (its slots in order) unless record IDs are asked for."},
                "idempotency_key": key(),
                "record": {"type": "string", "pattern": "^r-[0-9a-f]{16}$",
                           "description": "evidence: a record handle from the records view."}
            }
        }),
        output(
            &[
                "ready",
                "running",
                "error",
                "time_unavailable",
                "projection_missing",
            ],
            json!({
                "view": {"type": "string"},
                "handle": {"type": "string"},
                "kind": {"enum": ["snapshot", "selection", "view", "final"]},
                "snapshot": {"type": "string"},
                "revision": {"type": "string"},
                "coverage": {"type": "object"},
                "applied_limits": {"type": "object"},
                "clipping": {"type": "object"},
                "page": {"type": ["object", "null"]},
                "rows": {"type": "array", "maxItems": MAX_ROWS},
                "regions": {"type": "array"},
                "unknown_regions": {"type": "array"},
                "record": {"type": "object"},
                "membership": {"type": "object"},
                "explanation": {"type": "array"},
                "excerpt": {"type": "object"},
                "excerpt_estimate": {
                    "type": "object",
                    "description": "evidence without an excerpt: what reading one takes at most."
                },
                "disclosure": {"type": "object"},
                "artifact": {"type": "object"},
                "dependencies_total": {"type": "integer",
                                       "description": "overview of a Venn selection: how many score sets it depends on; at most eight are listed, and clipping says when fewer are."},
                "dependencies": {"type": "array",
                                 "description": "regions, evidence and the overview of a Venn selection: the score sets made by the scorer revision the policy scored with."},
                "activity": {
                    "type": "object",
                    "description": "overview: the work the server did so far. Reads of \
                                    prepared sets leave archive_scans, bytes_unpacked and \
                                    rows_scored unchanged."
                },
                "session": {
                    "type": "object",
                    "description": "overview: calls answered, bytes returned, calls refused \
                                    as not served."
                },
                "tables": {
                    "type": "object",
                    "description": "overview of a set: whether its membership and scores \
                                    are kept on disk, and what they take."
                },
                "occurrences": {"type": "object",
                                "description": "overview of a field or time view: its matching occurrences and its occurrence filter."},
                "projection": {"type": "object"},
                "population": {"type": "object",
                               "description": "fields and histogram: the members and the occurrences counted."},
                "fields": {"type": "array"},
                "field": {"type": "object"},
                "time": {"type": "object"},
                "alternative": {"type": "object",
                                "description": "time_unavailable: the occurrences by archive entry, labelled as not time."},
                "missing": {"type": "object"},
                "projections": {"type": ["object", "null"]},
                "estimate": {"type": "object",
                             "description": "projection_missing: the scan that would provide it; nothing is scheduled."},
                "rescan": {"type": "object"},
                "unit": {"type": "string"},
                "cost": {"type": "object"}
            }),
        ),
    )
}

pub(super) fn job() -> Value {
    tool(
        "triager_job",
        "Follow or cancel a job",
        "Report the state of a job of this server, or ask it to stop. A completed job \
         carries its committed result; a cancelled, failed or interrupted one carries \
         none, and what was committed before stays usable.",
        json!({
            "type": "object",
            "additionalProperties": false,
            "required": ["v", "job", "action"],
            "properties": {
                "v": version(),
                "job": handle("The job a running call returned."),
                "action": {"enum": ["status", "cancel"]}
            }
        }),
        output(
            &[
                "waiting",
                "running",
                "cancel_requested",
                "cancelled",
                "completed",
                "interrupted",
                "failed",
                "error",
            ],
            json!({
                "tool": {"type": "string"},
                "phase": {"type": "string"},
                "progress": {"type": "object"},
                "admitted": {"type": "object"},
                "result": {"type": "object"}
            }),
        ),
    )
}
