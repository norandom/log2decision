//! The schema of `triager_select`, with its producers.

use serde_json::{Value, json};

use super::super::wire::{DEFAULT_ROWS, MAX_ROWS};
use super::{counts, handle, key, output, tool, version};

pub(super) fn select(job_statuses: [&str; 3]) -> Value {
    let pattern_producer = json!({
        "type": "object",
        "additionalProperties": false,
        "required": ["kind", "syntax", "refinement", "pattern"],
        "description": "The exact members of one pattern of a refinement revision: in for its members, out for the other members of the refined selection, not evaluated elsewhere.",
        "properties": {
            "kind": {"const": "filter"},
            "version": {"const": 1},
            "syntax": {"const": "pattern"},
            "refinement": {"type": "string"},
            "pattern": {"type": "integer", "minimum": 0}
        }
    });
    let venn_producer = json!({
        "type": "object",
        "additionalProperties": false,
        "required": ["kind", "method", "policy", "membership"],
        "description": "The routes of a saved Venn policy report the host registered. A route is a suggestion, never a review.",
        "properties": {
            "kind": {"const": "recommend"},
            "version": {"const": 1},
            "method": {"const": "venn"},
            "policy": {"type": "string"},
            "membership": {"enum": ["investigate_or_review", "investigate"]}
        }
    });
    let issued_producer = json!({
        "type": "object",
        "additionalProperties": false,
        "required": ["kind", "method", "action"],
        "description": "Issued batches for a model client. `issue` returns the next batch of the run over `scope` (a selection or view); `submit` takes judgments for the records of one batch under the revision the client saw and returns the set collected so far; `collect` returns the set of everything submitted for the run. A foreign or repeated ID, an unknown outcome, another model or prompt, or a stale revision refuses the whole submission.",
        "properties": {
            "kind": {"const": "recommend"},
            "version": {"const": 1},
            "method": {"const": "issued_batch"},
            "action": {"enum": ["issue", "submit", "collect"]},
            "run": {"type": "string", "pattern": "^[A-Za-z0-9._-]{1,64}$",
                    "description": "issue, collect: the run within the scope; `default` when absent."},
            "limit": {"type": "integer", "minimum": 1, "maximum": MAX_ROWS,
                      "default": DEFAULT_ROWS},
            "projection": {"type": "array", "uniqueItems": true, "minItems": 1,
                           "items": {"enum": ["id", "excerpt"]}},
            "batch": {"type": "string"},
            "expected_revision": {"type": "integer", "minimum": 1},
            "model": {"type": "string", "minLength": 1, "maxLength": 128,
                      "description": "Recorded as caller-reported."},
            "prompt_revision": {"type": "string", "minLength": 1, "maxLength": 64},
            "items": {
                "type": "array", "minItems": 1, "maxItems": MAX_ROWS,
                "items": {
                    "type": "object",
                    "additionalProperties": false,
                    "required": ["id", "outcome"],
                    "properties": {
                        "id": {"type": "string", "pattern": "^r-[0-9a-f]{16}$"},
                        "outcome": {"enum": ["recommend", "pass", "abstain"]},
                        "reason": {"type": "string", "maxLength": 200}
                    }
                }
            },
            "membership": {"const": "recommend"},
            "submissions_ref": {"type": "string",
                                "description": "collect: the submissions the client expects the run to hold."}
        }
    });
    tool(
        "triager_select",
        "Derive a named set",
        "Derive an immutable set inside a snapshot, a selection or a view. `score` takes a \
         frozen scorer with `top_k` and the tie rule `record_id_ascending`, or a \
         `threshold`. `filter` takes a `literal`, a whole-record `glob` or a `regex`. \
         `membership` takes a membership file the host registered: assessed in, assessed \
         out, abstained, and not assessed for every record it does not name. `filter` \
         with the syntax `pattern` takes one pattern of a refinement. `recommend` takes a \
         saved Venn policy report (`venn`) or the issued-batch protocol for a model client \
         (`issued_batch`); a recommendation is a suggestion and never a review. Outside its \
         scope a set is not evaluated. Returns member counts in both units, coverage, the \
         producer revision and the cost. A job: it reads the source once, unless a \
         prepared set of the same scorer revision, filter or membership supplies it.",
        json!({
            "type": "object",
            "additionalProperties": false,
            "required": ["v", "scope", "producer"],
            "properties": {
                "v": version(),
                "scope": handle("Snapshot, selection or view the producer is evaluated in."),
                "producer": {
                    "oneOf": [
                        {
                            "type": "object",
                            "additionalProperties": false,
                            "required": ["kind", "model"],
                            "properties": {
                                "kind": {"const": "score"},
                                "version": {"const": 1},
                                "model": {"type": "string", "minLength": 1, "maxLength": 128},
                                "top_k": {"type": "integer", "minimum": 1},
                                "threshold": {"type": "number"},
                                "ties": {"const": "record_id_ascending"}
                            }
                        },
                        {
                            "type": "object",
                            "additionalProperties": false,
                            "required": ["kind", "syntax", "query"],
                            "properties": {
                                "kind": {"const": "filter"},
                                "version": {"const": 1},
                                "syntax": {"enum": ["literal", "glob", "regex"]},
                                "query": {"type": "string", "minLength": 1},
                                "case_insensitive": {"type": "boolean"}
                            }
                        },
                        {
                            "type": "object",
                            "additionalProperties": false,
                            "required": ["kind", "ref"],
                            "properties": {
                                "kind": {"const": "membership"},
                                "version": {"const": 1},
                                "ref": {"type": "string", "description": "A membership file the host registered."}
                            }
                        },
                        pattern_producer,
                        venn_producer,
                        issued_producer
                    ]
                },
                "idempotency_key": key()
            }
        }),
        output(
            &job_statuses,
            json!({
                "set": {"type": "string"},
                "snapshot": {"type": "string"},
                "scope": {"type": "string"},
                "producer": {"type": "object"},
                "revision": {"type": "string"},
                "counts": counts("distinct_originals"),
                "occurrence_counts": counts("occurrences"),
                "coverage": {"type": "object"},
                "outside_scope": {"type": "object"},
                "complete": {"type": "boolean"},
                "evidence": {"type": "object"},
                "policy": {"type": "object"},
                "batch": {"type": "string"},
                "run": {"type": "object"},
                "records": {"type": "array", "maxItems": MAX_ROWS},
                "issued": {"type": "object"},
                "run_coverage": {"type": "object"},
                "disclosure": {"type": "object"},
                "cost": {"type": "object"}
            }),
        ),
    )
}
