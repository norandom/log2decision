//! The tools as `tools/list` advertises them: name, description and JSON Schema for
//! the arguments and for the structured result.
//!
//! The input schemas state what the service checks itself before it schedules
//! anything; they take no argument for the project or the disclosure profile, which
//! belong to the host. Every result is an object with `v` and `status`; an error
//! result carries `error` with a code, a bounded message and whether it was clipped.

use serde_json::{Value, json};

use super::state::MAX_KEY_BYTES;

mod compose;
mod inspect;
mod open;
mod refine;
mod select;

fn version() -> Value {
    json!({"const": 1, "description": "Version of the interface; every request carries it."})
}

fn key() -> Value {
    json!({
        "type": "string", "minLength": 1, "maxLength": MAX_KEY_BYTES,
        "description": "Idempotency key: the same key and payload return the original \
                        result or the job in progress; another payload conflicts."
    })
}

fn handle(description: &str) -> Value {
    json!({"type": "string", "minLength": 1, "maxLength": 80, "description": description})
}

fn sets(description: &str) -> Value {
    json!({
        "type": "object",
        "description": description,
        "propertyNames": {"pattern": "^[a-z][a-z0-9_]{0,15}$"},
        "additionalProperties": {"type": "string"},
        "maxProperties": 8
    })
}

fn counts(unit: &str) -> Value {
    json!({
        "type": "object",
        "description": "A reduction within the parent population: in + out + unknown = parent.",
        "properties": {
            "unit": {"const": unit},
            "parent": {"type": "integer"},
            "in": {"type": "integer"},
            "out": {"type": "integer"},
            "unknown": {"type": "integer"},
            "retained_share": {"type": ["number", "null"],
                               "description": "in / parent; null for an empty parent."}
        },
        "required": ["unit", "parent", "in", "out", "unknown", "retained_share"]
    })
}

/// The result schema of a tool: `v`, `status`, the tool's own fields, and the error
/// and job forms every tool can end in.
fn output(statuses: &[&str], own: Value) -> Value {
    let mut properties = json!({
        "v": {"const": 1},
        "status": {"enum": statuses},
        "job": {"type": "string",
                "description": "With status running: poll or cancel it with triager_job."},
        "error": {
            "type": "object",
            "properties": {
                "code": {"type": "string"},
                "message": {"type": "string", "maxLength": 1024},
                "clipped": {"type": "boolean"}
            },
            "required": ["code", "message", "clipped"]
        }
    });
    if let (Some(properties), Some(own)) = (properties.as_object_mut(), own.as_object()) {
        for (name, schema) in own {
            properties.insert(name.clone(), schema.clone());
        }
    }
    json!({"type": "object", "properties": properties, "required": ["v", "status"]})
}

fn tool(name: &str, title: &str, description: &str, input: Value, output: Value) -> Value {
    json!({
        "name": name,
        "title": title,
        "description": description,
        "inputSchema": input,
        "outputSchema": output,
    })
}

pub(crate) fn tools() -> Value {
    let job_statuses = ["ready", "running", "error"];
    let open = open::open(job_statuses);
    let select = select::select(job_statuses);
    let refine = refine::refine(job_statuses);
    let compose = compose::compose(job_statuses);
    let save = open::save(job_statuses);
    let inspect = inspect::inspect();
    let job = inspect::job();
    json!([open, select, refine, compose, inspect, save, job])
}

#[cfg(test)]
mod tests;
