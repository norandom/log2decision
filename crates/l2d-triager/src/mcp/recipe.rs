//! Running recipes of tool calls: one call per line with bound names substituted, a
//! recipe that returns what it bound, settling a running job, and the recipe a saved
//! receipt retains.

use std::collections::BTreeMap;
use std::io::{self, BufRead, BufReader, Read, Write};

use l2d_core::L2dError;
use serde_json::{Value, json};

use super::{
    Line, MAX_BINDINGS, MAX_REQUEST_BYTES, MAX_REQUEST_VALUES, read_line, too_many_values,
};
use crate::service::Service;

fn invalid(detail: String) -> L2dError {
    L2dError::InvalidInput { detail }
}

/// Replaces every argument string `"$NAME"` by the value bound to `NAME`.
pub(super) fn substitute(
    value: &mut Value,
    bound: &BTreeMap<String, Value>,
) -> Result<(), L2dError> {
    match value {
        Value::String(text) => {
            if let Some(name) = text.strip_prefix('$') {
                *value = bound
                    .get(name)
                    .ok_or_else(|| {
                        invalid(format!("the recipe uses `${name}` before a line binds it"))
                    })?
                    .clone();
            }
        }
        Value::Array(items) => {
            for item in items {
                substitute(item, bound)?;
            }
        }
        Value::Object(fields) => {
            for item in fields.values_mut() {
                substitute(item, bound)?;
            }
        }
        _ => {}
    }
    Ok(())
}

/// Runs a recipe of tool calls: see the module description. Every call waits for its
/// job when the service was configured to. The first failing call ends the recipe
/// with its error, after its line `{"tool", "error"}` was written; a line that cannot
/// be read ends it before anything is called for it.
pub fn run_requests(
    service: &Service,
    input: impl Read,
    output: impl Write,
) -> Result<(), L2dError> {
    run_requests_bound(service, input, output).map(drop)
}

/// [`run_requests`], returning what the recipe bound: the terminal workbench opens
/// at these handles (task 3.2). A call whose job outlasts the service's inline wait
/// is polled to its end, so a service configured for interactive clients runs a
/// recipe as one that waits.
pub fn run_requests_bound(
    service: &Service,
    input: impl Read,
    output: impl Write,
) -> Result<Vec<(String, Value)>, L2dError> {
    let mut input = BufReader::with_capacity(8 * 1024, input);
    run_calls(service, &mut input, None, None, output)
}

/// The reply of a call, or, when it returned a running job, the job's committed
/// result or its error once it has ended.
pub fn settle(service: &Service, reply: crate::service::Reply) -> crate::service::Reply {
    let payload: Value = match serde_json::from_str(&reply.json) {
        Ok(payload) if !reply.is_error => payload,
        _ => return reply,
    };
    let (Some("running"), Some(job)) = (payload["status"].as_str(), payload["job"].as_str()) else {
        return reply;
    };
    let job = job.to_string();
    loop {
        let status = service.call(
            "triager_job",
            &json!({"v": 1, "job": job, "action": "status"}),
        );
        if status.is_error {
            return status;
        }
        let value: Value = serde_json::from_str(&status.json).unwrap_or_default();
        match value["status"].as_str() {
            Some("completed") => {
                return crate::service::Reply {
                    json: value["result"].to_string(),
                    is_error: false,
                };
            }
            Some("failed" | "cancelled" | "interrupted") => {
                return crate::service::Reply {
                    json: json!({"v": 1, "status": "error", "error": value["error"].clone()})
                        .to_string(),
                    is_error: true,
                };
            }
            _ => std::thread::sleep(std::time::Duration::from_millis(10)),
        }
    }
}

/// Replays the recipe of the receipt `receipt` (task 2.2, requirement 3.3): its tool
/// calls run as [`run_requests`] runs a file, against the sources the host registers
/// now, and the receipt that the last call saves names `receipt` as its parent. On
/// the same input the new receipt has the content of the old one; on a changed
/// source it is a new revision with that lineage.
pub fn run_recipe(service: &Service, receipt: &str, output: impl Write) -> Result<(), L2dError> {
    let (mut input, steps) = service.recipe(receipt)?;
    run_calls(service, &mut input, Some(steps), Some(receipt), output).map(drop)
}

/// What a recipe bound, in the order the names were last bound.
fn ordered(mut bound: BTreeMap<String, Value>, order: &[String]) -> Vec<(String, Value)> {
    order
        .iter()
        .filter_map(|name| bound.remove(name).map(|value| (name.clone(), value)))
        .collect()
}

/// The calls of `input`, at most `most` of them; with `parent`, a `triager_save`
/// names it as `parent_receipt`.
fn run_calls(
    service: &Service,
    input: &mut impl BufRead,
    most: Option<usize>,
    parent: Option<&str>,
    mut output: impl Write,
) -> Result<Vec<(String, Value)>, L2dError> {
    let failed = |error: io::Error| L2dError::Runtime {
        detail: format!("the recipe's input or output failed: {error}"),
    };
    let mut line = Vec::new();
    let mut bound: BTreeMap<String, Value> = BTreeMap::new();
    let mut order: Vec<String> = Vec::new();
    let mut number = 0u64;
    loop {
        if most.is_some_and(|most| number as usize >= most) {
            return Ok(ordered(bound, &order));
        }
        number += 1;
        match read_line(input, &mut line).map_err(failed)? {
            Line::End => return Ok(ordered(bound, &order)),
            Line::TooLong => {
                return Err(invalid(format!(
                    "line {number} of the recipe is longer than {MAX_REQUEST_BYTES} bytes"
                )));
            }
            Line::Read if line.iter().all(u8::is_ascii_whitespace) => continue,
            Line::Read => {}
        }
        if too_many_values(&line) {
            return Err(invalid(format!(
                "line {number} of the recipe holds more than {MAX_REQUEST_VALUES} JSON values"
            )));
        }
        let mut call: Value = serde_json::from_slice(&line).map_err(|error| {
            invalid(format!("line {number} of the recipe is not JSON: {error}"))
        })?;
        let known = call.as_object().is_some_and(|fields| {
            fields
                .keys()
                .all(|field| matches!(field.as_str(), "tool" | "args" | "bind"))
        });
        let tool = call
            .get("tool")
            .and_then(Value::as_str)
            .filter(|tool| known && Service::knows(tool))
            .map(str::to_string)
            .ok_or_else(|| {
                invalid(format!(
                    "line {number} of the recipe is `{{\"tool\", \"args\", \"bind\"}}` with a \
                     triager tool"
                ))
            })?;
        let binds: Vec<(String, String)> = match call.get("bind") {
            None => Vec::new(),
            Some(Value::Object(binds)) => binds
                .iter()
                .map(|(name, field)| match field.as_str() {
                    Some(field) if !name.is_empty() && name.len() <= 32 => {
                        Ok((name.clone(), field.to_string()))
                    }
                    _ => Err(invalid(format!(
                        "`bind` on line {number} maps names of at most 32 bytes to result fields"
                    ))),
                })
                .collect::<Result<_, _>>()?,
            Some(_) => {
                return Err(invalid(format!(
                    "`bind` on line {number} maps names to result fields"
                )));
            }
        };
        let mut args = call
            .get_mut("args")
            .map(Value::take)
            .unwrap_or_else(|| json!({}));
        substitute(&mut args, &bound)
            .map_err(|error| invalid(format!("line {number}: {error}")))?;
        if let Some(parent) = parent
            && tool == "triager_save"
            && let Some(fields) = args.as_object_mut()
        {
            fields.insert("parent_receipt".into(), json!(parent));
        }
        let reply = settle(service, service.call(&tool, &args));
        if reply.is_error {
            writeln!(output, "{{\"tool\":\"{tool}\",\"error\":{}}}", reply.json).map_err(failed)?;
            let payload: Value = serde_json::from_str(&reply.json).unwrap_or_default();
            let message = payload["error"]["message"]
                .as_str()
                .unwrap_or("")
                .to_string();
            return Err(match payload["error"]["code"].as_str() {
                Some("invalid_arguments" | "unsupported_version" | "unsupported_operation") => {
                    invalid(format!("line {number}, `{tool}`: {message}"))
                }
                Some("runtime_failure") => L2dError::Runtime {
                    detail: format!("line {number}, `{tool}`: {message}"),
                },
                code => L2dError::Refused {
                    reason: format!(
                        "line {number}, `{tool}`: {} ({})",
                        message,
                        code.unwrap_or("error")
                    ),
                },
            });
        }
        if !binds.is_empty() {
            let payload: Value = serde_json::from_str(&reply.json).unwrap_or_default();
            for (name, field) in binds {
                let value = payload
                    .get(&field)
                    // A handle or another short scalar: what a later line can name.
                    .filter(|value| match value {
                        Value::String(text) => text.len() <= 256,
                        Value::Number(_) | Value::Bool(_) => true,
                        _ => false,
                    })
                    .ok_or_else(|| {
                        invalid(format!(
                            "line {number} binds `{name}` to the field `{field}`, which the \
                             result of `{tool}` does not have as a string of at most 256 \
                             bytes, a number or a truth value"
                        ))
                    })?;
                if bound.len() >= MAX_BINDINGS && !bound.contains_key(&name) {
                    return Err(invalid(format!(
                        "the recipe binds more than {MAX_BINDINGS} names"
                    )));
                }
                order.retain(|known| known != &name);
                order.push(name.clone());
                bound.insert(name, value.clone());
            }
        }
        writeln!(output, "{{\"tool\":\"{tool}\",\"result\":{}}}", reply.json).map_err(failed)?;
        output.flush().map_err(failed)?;
    }
}
