//! Human and JSON rendering.
//!
//! Results and the JSON error envelope go to standard output; diagnostics go to standard
//! error. A failure always prints one line that states what failed.
//!
//! # A failure after output has begun
//!
//! `l2d baseline score` and `l2d triage` write their rows as they go, so that a result
//! of any size is never in memory as a whole. Everything that can be checked is checked
//! before the first byte is written (options, the models, the input, the memory for
//! scoring and printing); what can still fail afterwards is the scoring of a later
//! batch when the free memory of the host has fallen (`baseline score`), and writing
//! itself (a closed pipe, a full disk). A consumer must therefore check the exit code:
//! on a failed run standard output is not a valid document. With `--json` it is then
//! the beginning of the object, cut off, and after a line feed the error envelope on
//! the last line of its own, so the last line of standard output is always one whole
//! JSON document: the result, or the envelope. When standard output itself is closed
//! the envelope cannot be written and only the exit code and standard error say so.
//!
//! `l2d baseline score` on a zip archive can be refused long after its first row (a
//! partition of deduplication on disk whose keys do not fit, task 1.20). It ends the
//! document it began ([`JsonOut::cut_off`]): the rows written so far, then
//! `"incomplete":true` in place of the fields of a finished run, and the envelope on
//! the next line. Standard output then holds whole documents only.
//!
//! `l2d ingest` on a zip archive with a damaged entry is the one case of a whole result
//! followed by a failure (requirement 13.6): the report with the records of the other
//! entries is printed to its end, then the command fails. With `--json` standard output
//! then holds the report on one line and the envelope on the last.
//! Nothing here panics on a closed stream: every write to standard output and standard
//! error is a write whose failure is handled or ignored.

#[cfg(test)]
mod tests;

use std::io::{self, Write};
use std::sync::atomic::{AtomicBool, Ordering};

use l2d_core::L2dError;
use serde::Serialize;

pub(crate) fn report(
    context: &crate::cmd::common::Context,
    b: &l2d_core::MemoryBudget,
    value: &serde_json::Value,
) -> Result<(), L2dError> {
    report_with_text_limit(context, b, value, crate::cmd::common::TEXT_CHARS)
}
pub(crate) fn report_with_text_limit(
    context: &crate::cmd::common::Context,
    b: &l2d_core::MemoryBudget,
    value: &serde_json::Value,
    log_text_limit: usize,
) -> Result<(), L2dError> {
    let mut out = io::BufWriter::new(io::stdout().lock());
    let memory = context.memory_report(b, Vec::new());
    if context.json {
        let fields = value
            .as_object()
            .ok_or_else(|| output_failed(io::Error::other("result must be an object")))?;
        let mut json = JsonOut::begin(out).map_err(output_failed)?;
        for (key, value) in fields {
            json.field(key, value).map_err(output_failed)?;
        }
        if !fields.contains_key("memory") {
            json.field("memory", &memory).map_err(output_failed)?;
        }
        return json.end().map_err(output_failed);
    }
    human(&mut out, value, 0, log_text_limit).map_err(output_failed)?;
    if value.get("memory").is_none() {
        writeln!(out, "memory:").map_err(output_failed)?;
        let memory = serde_json::to_value(&memory).map_err(|e| output_failed(e.into()))?;
        human(&mut out, &memory, 2, log_text_limit).map_err(output_failed)?;
    }
    writeln!(out).map_err(output_failed)?;
    out.flush().map_err(output_failed)
}
fn human(
    out: &mut impl Write,
    value: &serde_json::Value,
    indent: usize,
    log_text_limit: usize,
) -> io::Result<()> {
    match value {
        serde_json::Value::Object(fields) => {
            for (name, value) in fields {
                write!(out, "{:indent$}{name}: ", "")?;
                if value.is_array() || value.is_object() {
                    writeln!(out)?;
                }
                if name == "text"
                    && let Some(text) = value.as_str()
                {
                    writeln!(out, "{}", shown_text(text, text.len().min(log_text_limit)))?;
                } else {
                    human(out, value, indent + 2, log_text_limit)?;
                }
            }
        }
        serde_json::Value::Array(rows) => {
            if rows.is_empty() {
                writeln!(out, "{:indent$}(none)", "")?;
            }
            for row in rows {
                writeln!(out, "{:indent$}-", "")?;
                human(out, row, indent + 2, log_text_limit)?;
            }
        }
        serde_json::Value::String(s) => writeln!(out, "{}", crate::output::shown_text(s, s.len()))?,
        other => writeln!(out, "{other}")?,
    }
    Ok(())
}
/// The failure of writing a result to standard output (a closed pipe, a full disk).
pub fn output_failed(error: io::Error) -> L2dError {
    L2dError::Runtime {
        detail: format!("writing the output failed: {error}"),
    }
}

/// `bytes` in the largest binary unit that keeps it at or above one, with one decimal.
pub fn human_bytes(bytes: u64) -> String {
    const UNITS: [&str; 4] = ["KiB", "MiB", "GiB", "TiB"];
    if bytes < 1024 {
        return format!("{bytes} B");
    }
    let mut value = bytes as f64 / 1024.0;
    let mut unit = 0;
    while value >= 1024.0 && unit + 1 < UNITS.len() {
        value /= 1024.0;
        unit += 1;
    }
    format!("{value:.1} {}", UNITS[unit])
}

use l2d_core::terminal_text::is_invisible_or_control;

/// A log text for the text output, on one line: control characters and invisible
/// format characters are shown escaped (log text is data, often an attacker's, and must
/// not reach the terminal as control sequences or reorder what is displayed), and a
/// text of more than `max_chars` characters is cut and ends in `...`.
pub fn shown_text(text: &str, max_chars: usize) -> String {
    let mut shown = String::with_capacity(text.len().min(max_chars * 2) + 3);
    for (index, character) in text.chars().enumerate() {
        if index == max_chars {
            shown.push_str("...");
            break;
        }
        if is_invisible_or_control(character) {
            shown.extend(character.escape_default());
        } else {
            shown.push(character);
        }
    }
    shown
}

/// One JSON object written piece by piece, so that a list of any length is never in
/// memory as a whole: fields in the order they are given, lists element by element.
/// The document is one line and ends in a line feed.
///
/// While a document is begun and not ended, [`report_error`] puts a line feed before
/// the error envelope (module documentation, "A failure after output has begun").
pub struct JsonOut<W: Write> {
    out: W,
    fields: usize,
    elements: usize,
    /// Whether a list was started and not ended.
    in_list: bool,
}

impl<W: Write> JsonOut<W> {
    /// Starts the object.
    pub fn begin(mut out: W) -> io::Result<Self> {
        DOCUMENT_OPEN.store(true, Ordering::Relaxed);
        out.write_all(b"{")?;
        Ok(Self {
            out,
            fields: 0,
            elements: 0,
            in_list: false,
        })
    }

    fn key(&mut self, key: &str) -> io::Result<()> {
        if self.fields > 0 {
            self.out.write_all(b",")?;
        }
        self.fields += 1;
        serde_json::to_writer(&mut self.out, key)?;
        self.out.write_all(b":")
    }

    /// Writes one field.
    pub fn field<T: Serialize + ?Sized>(&mut self, key: &str, value: &T) -> io::Result<()> {
        self.key(key)?;
        serde_json::to_writer(&mut self.out, value)?;
        Ok(())
    }

    /// Starts a field that is a list; follow with [`JsonOut::element`] and
    /// [`JsonOut::end_list`].
    pub fn begin_list(&mut self, key: &str) -> io::Result<()> {
        self.key(key)?;
        self.elements = 0;
        self.in_list = true;
        self.out.write_all(b"[")
    }

    /// Writes one element of the list that was started.
    pub fn element<T: Serialize + ?Sized>(&mut self, value: &T) -> io::Result<()> {
        if self.elements > 0 {
            self.out.write_all(b",")?;
        }
        self.elements += 1;
        serde_json::to_writer(&mut self.out, value)?;
        Ok(())
    }

    /// Ends the list that was started.
    pub fn end_list(&mut self) -> io::Result<()> {
        self.in_list = false;
        self.out.write_all(b"]")
    }

    /// Ends the object of a run that failed after it began its output, so that what
    /// was written is a whole document: the list that was started is ended, the field
    /// `incomplete` says that the fields of a finished run are missing, and the
    /// object and the line end. The error envelope follows on the next line.
    pub fn cut_off(mut self) -> io::Result<()> {
        if self.in_list {
            self.end_list()?;
        }
        self.field("incomplete", &true)?;
        self.end()
    }

    /// Ends the object and the line, and flushes.
    pub fn end(mut self) -> io::Result<()> {
        self.out.write_all(b"}\n")?;
        self.out.flush()?;
        DOCUMENT_OPEN.store(false, Ordering::Relaxed);
        Ok(())
    }
}

/// Whether a JSON document was begun on standard output and not ended.
static DOCUMENT_OPEN: AtomicBool = AtomicBool::new(false);

/// The `kind` of an error in JSON output; lower case, like the other enums in the JSON form.
fn error_kind(error: &L2dError) -> &'static str {
    match error {
        L2dError::Missing { .. } => "missing",
        L2dError::InvalidInput { .. } => "invalid_input",
        L2dError::Refused { .. } => "refused",
        L2dError::Runtime { .. } => "runtime",
    }
}

/// The error message on one line, whatever the underlying message contains.
fn error_message(error: &L2dError) -> String {
    error
        .to_string()
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
}

/// The one-line diagnostic for standard error.
pub fn error_line(error: &L2dError) -> String {
    format!("error: {}", shown_text(&error_message(error), 4096))
}

/// The machine-readable form of a failure: `{"error":{"kind":…,"message":…,"exit_code":…}}`.
pub fn error_json(error: &L2dError) -> serde_json::Value {
    serde_json::json!({
        "error": {
            "kind": error_kind(error),
            "message": error_message(error),
            "exit_code": error.exit_code(),
        }
    })
}

/// What a failure puts on standard output with `--json`: the envelope on a line of its
/// own. After a document that was begun and not ended, a line feed comes first.
fn error_document(error: &L2dError, document_open: bool) -> String {
    format!(
        "{}{}\n",
        if document_open { "\n" } else { "" },
        error_json(error)
    )
}

/// Reports a failure: always one line on standard error and, when `json` is set, the error
/// envelope as one JSON document on standard output.
///
/// A stream that cannot be written to (a closed pipe) is not a second failure: the
/// exit code still says what happened.
pub fn report_error(error: &L2dError, json: bool) {
    let _ = writeln!(io::stderr(), "{}", error_line(error));
    if json {
        let document = error_document(error, DOCUMENT_OPEN.load(Ordering::Relaxed));
        let mut out = io::stdout();
        let _ = out
            .write_all(document.as_bytes())
            .and_then(|()| out.flush());
    }
}
