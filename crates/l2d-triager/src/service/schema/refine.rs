//! The schema of `triager_refine`.

use serde_json::{Value, json};

use super::super::wire::{DEFAULT_ROWS, MAX_ROWS};
use super::{counts, handle, key, output, tool, version};

pub(super) fn refine(job_statuses: [&str; 3]) -> Value {
    tool(
        "triager_refine",
        "Drill into patterns, neighbours, field values and time buckets",
        "Group the members of a filter selection into patterns and refine them. `patterns` \
         (with `set`) builds the project's pattern catalogue for a literal, glob or regex \
         selection over a whole snapshot and returns a refinement revision with its groups. \
         The other actions take `refinement`: `list` pages the patterns, with templates when \
         projected; `split` (by a regex) and `merge` return a new revision with its parent \
         and the changed counts; `preview` counts what a proposed or given regex matches \
         among the members of a pattern and among the other members; `neighbours` returns \
         the selection of the members nearest to an exemplar, within its refinement or, \
         with `target`, also within the refinement of a wider selection. A pattern becomes a \
         set through `triager_select` with the filter syntax `pattern`. `field` and `time` \
         take `set` (a snapshot, selection or view) and make a child view of its members \
         with an occurrence that has a field value (`value`, or `missing: true`; the field \
         `source` is the archive entry) or falls in a time bucket (`start` and `end` as the \
         histogram states them, or `no_time: true`); they read the snapshot's occurrence \
         projection, never the source, and count matching occurrences apart from all \
         occurrences of the members (`matching_occurrences`).",
        json!({
            "type": "object",
            "additionalProperties": false,
            "required": ["v", "action"],
            "properties": {
                "v": version(),
                "set": handle("patterns: the filter selection to group; field and time: the snapshot, selection or view to drill into."),
                "refinement": handle("Every other action: a refinement revision."),
                "action": {
                    "type": "object",
                    "additionalProperties": false,
                    "required": ["kind"],
                    "properties": {
                        "kind": {"enum": ["patterns", "list", "split", "merge", "preview",
                                          "neighbours", "field", "time"]},
                        "field": {"type": "string", "minLength": 1, "maxLength": 64,
                                  "description": "field: a projected field, or `source`."},
                        "value": {"type": "string", "maxLength": 1024,
                                  "description": "field: a value the fields view listed; at most 256 bytes for a declared field (`value_too_long`), 1,024 for `source`."},
                        "missing": {"type": "boolean",
                                    "description": "field: the occurrences without a value."},
                        "start": {"type": "string",
                                  "description": "time: ISO 8601 with Z or an offset, inclusive."},
                        "end": {"type": "string",
                                "description": "time: ISO 8601 with Z or an offset, exclusive."},
                        "no_time": {"type": "boolean",
                                    "description": "time: the occurrences without a valid timestamp."},
                        "after": {"type": "integer", "minimum": 0,
                                  "description": "list: from `page.next_after`."},
                        "limit": {"type": "integer", "minimum": 1, "maximum": MAX_ROWS,
                                  "default": DEFAULT_ROWS},
                        "projection": {"const": ["template"],
                                       "description": "list: show templates; they count as evidence."},
                        "pattern": {"type": "integer", "minimum": 0},
                        "patterns": {"type": "array", "minItems": 2, "maxItems": 256,
                                     "items": {"type": "integer", "minimum": 0}},
                        "regex": {"type": "string", "minLength": 1},
                        "exemplar": {"type": "string", "pattern": "^r-[0-9a-f]{16}$"},
                        "method": {"enum": ["character_trigram", "vector"]},
                        "within": {"enum": ["pattern", "other_patterns", "all"], "default": "all"},
                        "top_k": {"type": "integer", "minimum": 1, "maximum": 1000},
                        "radius": {"type": "number", "minimum": 0, "maximum": 2},
                        "target": {"type": "string",
                                   "description": "neighbours: the refinement of a wider selection to search as well."}
                    }
                },
                "idempotency_key": key()
            }
        }),
        output(
            &job_statuses,
            json!({
                "refinement": {"type": "string"},
                "set": {"type": "string"},
                "snapshot": {"type": "string"},
                "revision": {"type": "string"},
                "parent": {"type": ["string", "null"]},
                "action": {"type": "string"},
                "groups": {"type": "integer"},
                "members": {"type": "object"},
                "ungrouped": {"type": "object"},
                "method": {"type": "object"},
                "patterns": {"type": "array", "maxItems": MAX_ROWS},
                "page": {"type": "object"},
                "changed": {"type": ["object", "null"]},
                "preview": {"type": "object"},
                "neighbours": {"type": "object"},
                "producer": {"type": "object"},
                "view": {"type": "string", "description": "field and time: the child view."},
                "operation": {"type": "object"},
                "matching_occurrences": {
                    "type": "object",
                    "description": "field and time: the parent's counted occurrences that pass \
                                    the drill (parent, in, out, retained_share)."
                },
                "occurrence_filter": {"type": "array"},
                "complete": {"type": "boolean"},
                "root": {"type": "object"},
                "counts": counts("distinct_originals"),
                "occurrence_counts": counts("occurrences"),
                "coverage": {"type": "object"},
                "clipping": {"type": "object"},
                "disclosure": {"type": "object"},
                "cost": {"type": "object"}
            }),
        ),
    )
}
