//! The terminal workbench over the investigation service (triager task 3.2,
//! requirements 4.1, 5.1 to 5.4 and 6.3).
//!
//! The workbench makes the tool calls `l2d mcp` serves, with the same arguments, on
//! the same [`Service`]: a view it opens is the view an MCP client composes, an
//! allocation is `triager_compose` with `mode=allocate`, and a saved hunt is a
//! `triager-receipt` another client reopens. It starts from a recipe of tool calls
//! (the handles the recipe bound) or from a saved receipt.
//!
//! What is drawn comes from results already returned: a resize, a divider move or a
//! redraw makes no call, so the service's work counters (`activity`) stay where they
//! were. A call that starts a job returns at once; the workbench polls the job and
//! cancels it on Esc (an open search or budget input is left first). Every call, frame
//! and resize can be written to a trace (JSON lines) that keeps layout and drawing time
//! apart from the time of the calls.

// Declared in the order the blocks of `impl Workbench` had when they were one, which
// rustdoc lists them in; the blank lines keep rustfmt from sorting them.
mod draw;
mod frame;
mod op;
mod open;
mod start;

mod jobs;

mod apply;
mod keys;

mod browse;
mod values;

use std::collections::VecDeque;
use std::io::{self, IsTerminal};
use std::time::{Duration, Instant};

use crossterm::event::{self, EnableMouseCapture, Event, MouseEventKind};
use crossterm::execute;
use crossterm::terminal::{EnterAlternateScreen, enable_raw_mode};
use ratatui::layout::Rect;
use ratatui::{Terminal, backend::CrosstermBackend};
use serde_json::{Value, json};

use crate::service::{Reply, Service};
use crate::ui::layout::Panes;

use frame::Frame;
use op::{Divider, Focus, Mode, Op, Pending, Trace};

pub use start::Start;

/// Rows a records page asks for: the service's default page.
const PAGE_ROWS: u64 = 25;
/// Values a field menu lists.
const VALUE_ROWS: u64 = 50;
/// Named sets that get a membership column and a place in the regions table.
const REGION_SETS: usize = 3;
/// The most frames (views) one session keeps.
const MAX_FRAMES: usize = 256;

/// The workbench: see the module description.
pub struct Workbench {
    service: Service,
    snapshot: String,
    named: Vec<(String, String)>,
    origin: String,
    frames: Vec<Frame>,
    active: usize,
    queue: VecDeque<Op>,
    pending: Option<Pending>,
    mode: Mode,
    notice: String,
    sidebar: u16,
    search_rows: u16,
    panes: Panes,
    geometry: Option<(Rect, u16, u16)>,
    focus: Focus,
    region_index: usize,
    field_index: usize,
    drag: Option<Divider>,
    trace: Option<Trace>,
    last_call_ms: Option<f64>,
    last_layout_us: u64,
    /// The layout time of the frame being drawn, when its geometry was solved anew.
    solved_us: Option<u64>,
    last_draw_us: u64,
    activity: Option<Value>,
    /// The first error writing the trace.
    trace_error: Option<String>,
}

/// The payload of `reply` to a call of `tool`, and whether the call failed. A reply that
/// does not read as JSON is a failed call whose error says so, shown as the service's
/// own errors are, rather than an empty result.
fn read_reply(tool: &str, reply: &Reply) -> (Value, bool) {
    match serde_json::from_str(&reply.json) {
        Ok(value) => (value, reply.is_error),
        Err(error) => (
            json!({"status": "error", "error": {
                "code": "runtime_failure",
                "message": format!("the reply to `{tool}` does not read as JSON: {error}"),
            }}),
            true,
        ),
    }
}

fn pair(value: &Value) -> (u64, u64) {
    (
        value["distinct_originals"].as_u64().unwrap_or(0),
        value["occurrences"].as_u64().unwrap_or(0),
    )
}

fn fault(payload: &Value) -> String {
    let code = payload["error"]["code"].as_str().unwrap_or("error");
    let message = payload["error"]["message"].as_str().unwrap_or("");
    draw::excerpt(&format!("{code}: {message}"), 600)
}

/// Seconds since 1970 of `YYYY-MM-DDTHH:MM:SSZ`, the form histogram buckets state.
fn utc_seconds(text: &str) -> Option<i64> {
    let b = text.as_bytes();
    if b.len() != 20 || b[4] != b'-' || b[7] != b'-' || b[10] != b'T' || b[19] != b'Z' {
        return None;
    }
    let number = |from: usize, to: usize| text.get(from..to)?.parse::<i64>().ok();
    let (year, month, day) = (number(0, 4)?, number(5, 7)?, number(8, 10)?);
    let (hour, minute, second) = (number(11, 13)?, number(14, 16)?, number(17, 19)?);
    let (y, m) = if month <= 2 {
        (year - 1, month + 9)
    } else {
        (year, month - 3)
    };
    let era = y.div_euclid(400);
    let yoe = y - era * 400;
    let doy = (153 * m + 2) / 5 + day - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    let days = era * 146_097 + doe - 719_468;
    Some(days * 86_400 + hour * 3_600 + minute * 60 + second)
}

/// `YYYY-MM-DDTHH:MM:SSZ` of seconds since 1970.
fn utc_text(seconds: i64) -> String {
    let days = seconds.div_euclid(86_400);
    let rest = seconds.rem_euclid(86_400);
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1_460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = doy - (153 * mp + 2) / 5 + 1;
    let month = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = yoe + era * 400 + i64::from(month <= 2);
    format!(
        "{year:04}-{month:02}-{day:02}T{:02}:{:02}:{:02}Z",
        rest / 3_600,
        rest % 3_600 / 60,
        rest % 60
    )
}

/// Runs the workbench in the terminal until the analyst quits. The caller's terminal
/// modes are restored on a normal end, an error and an unwind.
pub fn run(mut bench: Workbench) -> Result<(), String> {
    if !io::stdin().is_terminal() || !io::stdout().is_terminal() {
        return Err(
            "The workbench requires an interactive terminal on stdin and stdout (use \
                    ssh -t for a remote command)."
                .into(),
        );
    }
    let _guard = crate::ui::RawTerminal::capture().map_err(|e| e.to_string())?;
    enable_raw_mode().map_err(|e| e.to_string())?;
    let mut stdout = io::stdout();
    // Not every terminal starts the alternate screen blank; what the recipe printed
    // before must not show through cells the first frame leaves empty. A plain clear
    // asks the terminal nothing (ratatui's own clear reads the cursor position, which
    // a terminal at the far end of SSH may not answer).
    execute!(
        stdout,
        EnterAlternateScreen,
        EnableMouseCapture,
        crossterm::terminal::Clear(crossterm::terminal::ClearType::All)
    )
    .map_err(|e| e.to_string())?;
    let mut terminal = Terminal::new(CrosstermBackend::new(stdout)).map_err(|e| e.to_string())?;
    loop {
        let started = Instant::now();
        let completed = terminal
            .draw(|frame| draw::screen(frame, &mut bench))
            .map_err(|e| e.to_string())?;
        let drawn_us = u64::try_from(started.elapsed().as_micros()).unwrap_or(u64::MAX);
        bench.frame_drawn(completed.area, drawn_us);
        // Calls are made between frames, one at a time, so input stays responsive.
        let wait = if let Some(poll) = bench.poll_interval() {
            poll
        } else if bench.queue.is_empty() {
            Duration::from_secs(3_600)
        } else {
            Duration::ZERO
        };
        if event::poll(wait).map_err(|e| e.to_string())? {
            match event::read().map_err(|e| e.to_string())? {
                Event::Key(key) => {
                    if bench.press(key) {
                        break;
                    }
                }
                Event::Mouse(mouse) if mouse.kind != MouseEventKind::Moved => bench.mouse(mouse),
                Event::Resize(width, height) => {
                    bench.trace(json!({"event": "resize", "width": width, "height": height}));
                }
                _ => {}
            }
            continue;
        }
        bench.tick();
    }
    bench.trace(json!({"event": "exit"}));
    match bench.trace_error {
        Some(error) => Err(error),
        None => Ok(()),
    }
}

#[cfg(test)]
mod tests;
