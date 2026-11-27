//! The schema of `triager_compose`, with its expression and its allocation budget.

use serde_json::{Value, json};

use super::{counts, handle, key, output, sets, tool, version};

pub(super) fn compose(job_statuses: [&str; 3]) -> Value {
    let expr = json!({
        "description": "A set name, or one of union and intersection (two or more operands), \
                        difference (exactly two) and complement (one, within the parent); \
                        three-valued where a set was not evaluated.",
        "oneOf": [
            {"type": "string"},
            {"type": "object", "additionalProperties": false, "required": ["union"],
             "properties": {"union": {"type": "array", "minItems": 2}}},
            {"type": "object", "additionalProperties": false, "required": ["intersection"],
             "properties": {"intersection": {"type": "array", "minItems": 2}}},
            {"type": "object", "additionalProperties": false, "required": ["difference"],
             "properties": {"difference": {"type": "array", "minItems": 2, "maxItems": 2}}},
            {"type": "object", "additionalProperties": false, "required": ["complement"],
             "properties": {"complement": {"type": "array", "minItems": 1, "maxItems": 1}}},
            {"type": "object", "additionalProperties": false, "required": ["state"],
             "description": "In where the persisted state of the named set is `is`, out elsewhere: selects what a producer did not evaluate.",
             "properties": {"state": {
                 "type": "object", "additionalProperties": false, "required": ["set", "is"],
                 "properties": {"set": {"type": "string"},
                                "is": {"enum": ["in", "out", "not_evaluated"]}}}}}
        ]
    });
    let budget = json!({
        "type": "object",
        "additionalProperties": false,
        "required": ["total", "duplicate_rule", "shortfall", "pools"],
        "description": "allocate: one review budget over named pools, filled in their order. \
                        An original takes one slot, in the first pool that reaches it; a pool \
                        whose population runs short leaves its slots unused. The limits add up \
                        to `total`.",
        "properties": {
            "total": {"type": "integer", "minimum": 1, "maximum": 10_000},
            "duplicate_rule": {"const": "first_pool_wins"},
            "shortfall": {"const": "leave_unfilled"},
            "pools": {
                "type": "array", "minItems": 1, "maxItems": 8,
                "items": {
                    "type": "object",
                    "additionalProperties": false,
                    "required": ["name", "limit", "from", "order"],
                    "properties": {
                        "name": {"type": "string", "pattern": "^[a-z][a-z0-9_]{0,31}$"},
                        "limit": {"type": "integer", "minimum": 1},
                        "from": {"description": "The pool's population: an expression over `sets`; it may reach beyond the candidate expression."},
                        "order": {"type": "array", "minItems": 1, "maxItems": 3,
                                  "description": "Keys `score_desc` (or {\"score_desc\": NAME}), `seeded_hash` (the policy's FNV-1a key with `seed`) and `record_id_ascending`, which ends every order."},
                        "seed": {"type": "integer", "minimum": 0}
                    }
                }
            }
        }
    });
    tool(
        "triager_compose",
        "Compose a candidate view or allocate once",
        "Reduce a population by a set expression over named sets of one snapshot. \
         `mode=view` returns an immutable candidate view with its parent and the \
         reduction in both units: parent, in, out, unknown and the retained share. The \
         parent is `scope`, which defaults to the snapshot. `mode=allocate` spends one \
         review budget once: `expr` is the candidate expression, `budget` names the pools; \
         it returns a final work set with the pool, slot and reason of every member, the \
         deferred counts and the audit drawn outside the candidate expression.",
        json!({
            "type": "object",
            "additionalProperties": false,
            "required": ["v", "mode", "snapshot", "sets", "expr"],
            "properties": {
                "v": version(),
                "mode": {"enum": ["view", "allocate"]},
                "snapshot": handle("The snapshot every set belongs to."),
                "scope": handle("The parent population; defaults to the snapshot."),
                "sets": sets("Names for the selections and views the expression uses."),
                "expr": expr,
                "budget": budget,
                "idempotency_key": key()
            }
        }),
        output(
            &job_statuses,
            json!({
                "view": {"type": "string"},
                "set": {"type": "string", "description": "allocate: the final work set."},
                "kind": {"const": "final"},
                "snapshot": {"type": "string"},
                "parent": {"type": "string"},
                "operation": {"type": "object"},
                "revision": {"type": "string"},
                "counts": counts("distinct_originals"),
                "occurrence_counts": counts("occurrences"),
                "coverage": {"type": "object"},
                "complete": {"type": "boolean"},
                "root": {"type": "object"},
                "capacity": {"type": "integer"},
                "selected": {"type": "integer"},
                "allocation": {"type": "object",
                               "description": "allocate: the rule, every pool with its limit, selected, unused, eligible and deferred counts, the candidate and the audit outside it."},
                "cost": {"type": "object"}
            }),
        ),
    )
}
