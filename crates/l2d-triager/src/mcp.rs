//! The two adapters in front of the shared operations of [`crate::service`]
//! (triager requirement 4.1): a local MCP server over stdio, and a line-oriented
//! reader of tool calls for a noninteractive CLI.
//!
//! # MCP
//!
//! [`serve`] speaks JSON-RPC 2.0 as the MCP stdio transport frames it: one message
//! per line, no embedded newlines, requests on the input and nothing but messages on
//! the output. It is a tools-only server: `initialize`, `ping`, `tools/list` and
//! `tools/call`; notifications are taken without a reply, and every other method is
//! answered as not found. A tool result carries the structured result and the same
//! JSON as its text form; an error of a tool, a refused argument included, is a
//! result with `isError`, so that the client's model can read it. Only a tool that
//! does not exist is a protocol error.
//!
//! A message is read into at most [`MAX_REQUEST_BYTES`] bytes: a longer line is
//! passed over without being kept and answered with an error. No batch arrays.
//!
//! # CLI
//!
//! [`run_requests`] reads one JSON object per line, `{"tool", "args", "bind"}`, calls
//! the same operation, and writes `{"tool", "result"}` per line. `bind` names
//! fields of the result (`{"S": "snapshot"}`); a later argument string `"$S"` is
//! replaced by the bound value, so a recipe can be written before its handles exist.
//! [`run_recipe`] runs the recipe a saved receipt retains in the same way.

use std::io::{self, BufRead, BufReader, Read, Write};

use serde_json::{Value, json};

use crate::service::{MAX_RESULT_BYTES, Service};

mod recipe;

pub use recipe::{run_recipe, run_requests, run_requests_bound, settle};

/// The MCP revision this server speaks.
pub const PROTOCOL_VERSION: &str = "2025-11-25";
/// Earlier revisions whose tools-only stdio exchange is the same.
const ALSO_SPOKEN: [&str; 1] = ["2025-06-18"];
/// The most bytes of one message on the input, its line end not counted.
pub const MAX_REQUEST_BYTES: usize = 64 * 1024;
/// The most bytes of a request ID that is echoed.
const MAX_ID_BYTES: usize = 128;
/// The most JSON values one message may hold, counted before it is parsed. A parsed
/// value takes many times the bytes that write it (an empty array is two bytes on the
/// line and a table of its own in memory), so the length of a line alone does not
/// bound its parsed form. A tool call has a few dozen values; with this limit the
/// parsed form of the densest admitted line is measured in `tests/service_memory.rs`.
pub const MAX_REQUEST_VALUES: usize = 1024;

/// Whether `line` holds more than [`MAX_REQUEST_VALUES`] values, by its structural
/// characters outside strings: every value of well-formed JSON follows an opening
/// bracket, an opening brace or a comma, or is the message itself. Nothing is
/// allocated. A line that is not JSON may be miscounted; it is refused by the parser.
fn too_many_values(line: &[u8]) -> bool {
    let (mut values, mut in_string, mut escaped) = (1usize, false, false);
    for byte in line {
        if in_string {
            match byte {
                _ if escaped => escaped = false,
                b'\\' => escaped = true,
                b'"' => in_string = false,
                _ => {}
            }
        } else {
            match byte {
                b'"' => in_string = true,
                b'[' | b'{' | b',' => values += 1,
                _ => {}
            }
        }
    }
    values > MAX_REQUEST_VALUES
}
/// The most values a recipe binds.
const MAX_BINDINGS: usize = 64;

const PARSE_ERROR: i64 = -32700;
const INVALID_REQUEST: i64 = -32600;
const METHOD_NOT_FOUND: i64 = -32601;
const INVALID_PARAMS: i64 = -32602;

enum Line {
    /// The input has ended.
    End,
    /// A line longer than [`MAX_REQUEST_BYTES`]; it was passed over.
    TooLong,
    /// The line is in the buffer.
    Read,
}

/// Reads one line into `line` (cleared first), without its line end, keeping at most
/// [`MAX_REQUEST_BYTES`] bytes: what a longer line has beyond them is consumed and
/// dropped.
fn read_line(input: &mut impl BufRead, line: &mut Vec<u8>) -> io::Result<Line> {
    line.clear();
    let mut too_long = false;
    let mut any = false;
    loop {
        let available = match input.fill_buf() {
            Ok(available) => available,
            Err(error) if error.kind() == io::ErrorKind::Interrupted => continue,
            Err(error) => return Err(error),
        };
        if available.is_empty() {
            return Ok(match (any, too_long) {
                (false, _) => Line::End,
                (true, true) => Line::TooLong,
                (true, false) => Line::Read,
            });
        }
        any = true;
        let (part, ended) = match available.iter().position(|byte| *byte == b'\n') {
            Some(at) => (&available[..at], true),
            None => (available, false),
        };
        if !too_long {
            if line.len() + part.len() > MAX_REQUEST_BYTES {
                too_long = true;
                line.clear();
            } else {
                line.extend_from_slice(part);
            }
        }
        let consumed = part.len() + usize::from(ended);
        input.consume(consumed);
        if ended {
            if line.last() == Some(&b'\r') {
                line.pop();
            }
            return Ok(if too_long { Line::TooLong } else { Line::Read });
        }
    }
}

fn error(id: &Value, code: i64, message: &str) -> String {
    json!({"jsonrpc": "2.0", "id": id, "error": {"code": code, "message": message}}).to_string()
}

fn result(id: &Value, result: &Value) -> String {
    json!({"jsonrpc": "2.0", "id": id, "result": result}).to_string()
}

/// The reply to one message; `None` for a notification.
fn reply(service: &Service, line: &[u8]) -> Option<String> {
    if too_many_values(line) {
        return Some(error(
            &Value::Null,
            INVALID_REQUEST,
            &format!(
                "a message holds at most {MAX_REQUEST_VALUES} JSON values; this one was not \
                 parsed"
            ),
        ));
    }
    let message: Value = match serde_json::from_slice(line) {
        Ok(message) => message,
        Err(_) => return Some(error(&Value::Null, PARSE_ERROR, "the message is not JSON")),
    };
    let Some(fields) = message.as_object() else {
        return Some(error(
            &Value::Null,
            INVALID_REQUEST,
            "a message is one JSON-RPC object; batches are not taken",
        ));
    };
    let id = match fields.get("id") {
        None => None,
        Some(id @ (Value::String(_) | Value::Number(_)))
            if id.to_string().len() <= MAX_ID_BYTES =>
        {
            Some(id)
        }
        Some(_) => {
            return Some(error(
                &Value::Null,
                INVALID_REQUEST,
                "a request ID is a string or a number of at most 128 bytes",
            ));
        }
    };
    let method = match (fields.get("jsonrpc"), fields.get("method")) {
        (Some(Value::String(version)), Some(Value::String(method))) if version == "2.0" => method,
        _ => {
            return Some(error(
                id.unwrap_or(&Value::Null),
                INVALID_REQUEST,
                "a message carries `jsonrpc` \"2.0\" and a `method`",
            ));
        }
    };
    // A notification is never answered, whatever it names.
    let id = id?;
    let params = fields.get("params");
    Some(match method.as_str() {
        "initialize" => {
            let asked = params
                .and_then(|params| params.get("protocolVersion"))
                .and_then(Value::as_str);
            let spoken = match asked {
                Some(asked) if ALSO_SPOKEN.contains(&asked) => asked,
                _ => PROTOCOL_VERSION,
            };
            result(
                id,
                &json!({
                    "protocolVersion": spoken,
                    "capabilities": {"tools": {"listChanged": false}},
                    "serverInfo": {
                        "name": "l2d-triager",
                        "title": "log2decision triager",
                        "version": env!("CARGO_PKG_VERSION"),
                    },
                    "instructions": "Reduce a local log archive by comparing named sets: \
                        open, select A and B, inspect counts and regions, compose a view, \
                        then read bounded pages and one record's evidence. Allocate one \
                        review budget once over named pools, save a candidate or a final \
                        work set as a receipt and reopen it in another session. Counts \
                        come first; every result states its denominators and limits.",
                }),
            )
        }
        "ping" => result(id, &json!({})),
        "tools/list" => result(id, &json!({"tools": Service::tools()})),
        "tools/call" => {
            let name = params
                .and_then(|params| params.get("name"))
                .and_then(Value::as_str);
            let Some(name) = name.filter(|name| Service::knows(name)) else {
                let named: String = name.unwrap_or("").chars().take(64).collect();
                return Some(error(id, INVALID_PARAMS, &format!("Unknown tool: {named}")));
            };
            let empty = json!({});
            let arguments = params
                .and_then(|params| params.get("arguments"))
                .unwrap_or(&empty);
            let reply = service.call(name, arguments);
            tool_result(id, &reply.json, reply.is_error)
        }
        _ => error(id, METHOD_NOT_FOUND, "the method is not served"),
    })
}

/// The reply that carries a tool result: the payload as structured content and, for
/// clients that read only text, the same JSON as text. The payload is written as it
/// is, not parsed again.
fn tool_result(id: &Value, payload: &str, is_error: bool) -> String {
    let text = Value::String(payload.to_string()).to_string();
    let result = format!(
        "{{\"content\":[{{\"type\":\"text\",\"text\":{text}}}],\"structuredContent\":{payload},\
         \"isError\":{is_error}}}"
    );
    if result.len() > MAX_RESULT_BYTES {
        // The operations size their results; this is the last line of that limit.
        return error(
            id,
            -32603,
            "the tool result exceeded the response limit and was not sent",
        );
    }
    format!("{{\"jsonrpc\":\"2.0\",\"id\":{id},\"result\":{result}}}")
}

/// Serves MCP on `input` and `output` until the input ends: see the module
/// description. Nothing but JSON-RPC messages is written to `output`.
pub fn serve(service: &Service, input: impl Read, mut output: impl Write) -> io::Result<()> {
    let mut input = BufReader::with_capacity(8 * 1024, input);
    let mut line = Vec::new();
    loop {
        let answer = match read_line(&mut input, &mut line)? {
            Line::End => return Ok(()),
            Line::TooLong => Some(error(
                &Value::Null,
                INVALID_REQUEST,
                &format!(
                    "a message is at most {MAX_REQUEST_BYTES} bytes; this one was passed over"
                ),
            )),
            Line::Read if line.iter().all(u8::is_ascii_whitespace) => None,
            Line::Read => reply(service, &line),
        };
        if let Some(answer) = answer {
            output.write_all(answer.as_bytes())?;
            output.write_all(b"\n")?;
            output.flush()?;
        }
    }
}

#[cfg(test)]
mod tests;
