//! The schemas of `triager_open` and `triager_save`.

use serde_json::{Value, json};

use super::{handle, key, output, sets, tool, version};

pub(super) fn open(job_statuses: [&str; 3]) -> Value {
    tool(
        "triager_open",
        "Open a source as a snapshot",
        "Open one local ZIP archive as an immutable snapshot: a source the host registered \
         (`ref`) or an archive below a directory the host allowed (`path`), with optional \
         entry patterns. Returns the snapshot handle, both denominators (distinct originals \
         and occurrences), what was skipped with units and reasons, and the capabilities. \
         A large scan returns a job. With `receipt` instead of `source`, reopens a saved \
         candidate view or final work set without its source: a retained snapshot with \
         every set the receipt retained, their lineage, coverage, ordering and reasons; \
         nothing is read from the archive, scored or inferred. With `projections`, the same \
         job also reads the declared timestamp and field values of every occurrence (one \
         more read of the source); with `snapshot` and `projections` instead of `source`, it \
         is an explicit re-scan of an open snapshot that keeps every earlier declaration.",
        json!({
            "type": "object",
            "additionalProperties": false,
            "required": ["v"],
            "properties": {
                "v": version(),
                "snapshot": {"type": "string",
                             "description": "An explicit re-scan: the open snapshot to project; exclusive with `source` and `receipt`."},
                "projections": {
                    "type": "object",
                    "additionalProperties": false,
                    "description": "Occurrence projections: fields from `kv` (the record's key=value, keyed by the name) or `entry` (with `capture`, a regex over the entry path), and a timestamp from `text` (the leading one), `kv` (with `key`) or `entry` (with `capture`), read as `iso8601` with Z or an offset or as a `date` at 00:00 UTC. `source` is built in.",
                    "properties": {
                        "fields": {
                            "type": "array", "maxItems": 8,
                            "items": {
                                "type": "object", "additionalProperties": false,
                                "required": ["name", "from"],
                                "properties": {
                                    "name": {"type": "string", "pattern": "^[A-Za-z0-9_.-]{1,64}$"},
                                    "from": {"enum": ["kv", "entry"]},
                                    "capture": {"type": "string", "minLength": 1, "maxLength": 256}
                                }
                            }
                        },
                        "time": {
                            "type": "object", "additionalProperties": false,
                            "required": ["from"],
                            "properties": {
                                "from": {"enum": ["text", "kv", "entry"]},
                                "key": {"type": "string"},
                                "capture": {"type": "string", "minLength": 1, "maxLength": 256},
                                "format": {"enum": ["iso8601", "date"], "default": "iso8601"},
                                "timezone": {"const": "UTC"}
                            }
                        },
                        "max_values": {"type": "integer", "minimum": 1, "maximum": 100_000,
                                       "default": 10_000,
                                       "description": "Values a field retains in read order; the rest are counted as overflow."}
                    }
                },
                "receipt": {"type": "string", "pattern": "^rcpt-[0-9a-f]{32}$",
                            "description": "A receipt `triager_save` returned; exclusive with `source`."},
                "source": {
                    "type": "object",
                    "additionalProperties": false,
                    "description": "Exactly one of `ref` and `path`.",
                    "properties": {
                        "ref": {"type": "string", "description": "A source the host registered."},
                        "path": {"type": "string",
                                 "description": "Absolute path of an archive below an allowed directory."},
                        "adapter": {"const": "zip"},
                        "entries": {
                            "type": "array", "maxItems": 64,
                            "items": {"type": "string", "minLength": 1, "maxLength": 1024},
                            "description": "Glob patterns over entry paths, at most 1,024 bytes together; without them every entry."
                        },
                        "max_record_bytes": {"type": "integer", "minimum": 1, "maximum": 1_048_576}
                    }
                },
                "idempotency_key": key()
            }
        }),
        output(
            &job_statuses,
            json!({
                "snapshot": {"type": "string"},
                "revision": {"type": "string"},
                "source": {"type": "object"},
                "counts": {
                    "type": "object",
                    "properties": {
                        "distinct_originals": {"type": "integer"},
                        "occurrences": {"type": "integer"}
                    }
                },
                "completeness": {"type": "object"},
                "capabilities": {"type": "object"},
                "disclosure": {"type": "object"},
                "receipt": {"type": "string"},
                "kind": {"enum": ["candidate", "final"]},
                "set": {"type": "string", "description": "receipt: the reopened saved set."},
                "sets": {"type": "array", "description": "receipt: every reopened set with the handle it was saved as."},
                "retained": {"type": "object"},
                "origin": {"type": "object"},
                "lineage": {"type": "object"},
                "recipe": {"type": "object"},
                "projection": {"type": ["object", "string"],
                               "description": "projections: the projection with its revision, declarations and table; a re-scan returns its handle here."},
                "declared": {"type": "object"},
                "previous": {"type": ["string", "null"]},
                "fields": {"type": "object"},
                "time": {"type": ["object", "null"]},
                "cost": {"type": "object"}
            }),
        ),
    )
}

pub(super) fn save(job_statuses: [&str; 3]) -> Value {
    tool(
        "triager_save",
        "Save a receipt",
        "Save a candidate view or a final work set as a durable receipt in the host's \
         receipt directory, atomically: the source identity, the set and every set it was \
         made from with their producers, revisions, counts and coverage, every retained \
         original's record handle, locator, occurrences, states and slot, the allocation \
         and the recipe that makes it again. No source text and no host path. The \
         receipt is named by its content; `triager_open` with `receipt` reopens it in \
         this or another server.",
        json!({
            "type": "object",
            "additionalProperties": false,
            "required": ["v", "handle"],
            "properties": {
                "v": version(),
                "handle": handle("A candidate view or a final work set."),
                "sets": sets("Sets to retain beside it over its originals, such as a C to drill into after reopening."),
                "parent_receipt": {"type": "string", "pattern": "^rcpt-[0-9a-f]{32}$",
                                   "description": "The receipt whose recipe this set replays: recorded as lineage."},
                "idempotency_key": key()
            }
        }),
        output(
            &job_statuses,
            json!({
                "receipt": {"type": "string"},
                "kind": {"enum": ["candidate", "final"]},
                "snapshot": {"type": "string"},
                "set": {"type": "string"},
                "content_sha256": {"type": "string"},
                "rows_sha256": {"type": "string"},
                "retained": {"type": "object"},
                "recipe": {"type": "object"},
                "lineage": {"type": "object"},
                "contains": {"type": "array"},
                "excludes": {"type": "array"},
                "reopen": {"type": "object"},
                "cost": {"type": "object"}
            }),
        ),
    )
}
