//! Opening the workbench and loading a frame: its trace, the active frame and the named
//! sets, and one tool call on the service.

use std::collections::VecDeque;
use std::io;
use std::path::Path;
use std::time::Instant;

use serde_json::{Map, Value, json};

use super::frame::{Frame, Load};
use super::op::{Focus, Mode, Op, Trace};
use super::start::Start;
use super::{Workbench, read_reply};
use crate::service::Service;
use crate::ui::layout::Panes;

impl Workbench {
    /// A workbench at `start` over `service`, writing a trace to `trace` when given.
    pub fn new(service: Service, start: Start, trace: Option<&Path>) -> Result<Self, String> {
        let trace = match trace {
            Some(path) => Some(Trace {
                out: io::BufWriter::new(
                    std::fs::File::create(path)
                        .map_err(|error| format!("creating the trace failed: {error}"))?,
                ),
                started: Instant::now(),
            }),
            None => None,
        };
        let root_title = if start.origin == "recipe" {
            "Snapshot".to_string()
        } else {
            format!("Receipt {}", start.origin)
        };
        let mut frames = vec![Frame::new(start.snapshot.clone(), root_title, None)];
        let mut active = 0;
        for (label, handle) in &start.views {
            frames.push(Frame::new(handle.clone(), label.clone(), Some(0)));
            if start.active.as_deref() == Some(handle.as_str()) {
                active = frames.len() - 1;
            }
        }
        let mut named = start.named;
        named.truncate(8);
        let mut bench = Self {
            service,
            snapshot: start.snapshot,
            named,
            origin: start.origin,
            frames,
            active,
            queue: VecDeque::new(),
            pending: None,
            mode: Mode::Browse,
            notice: String::new(),
            sidebar: 34,
            search_rows: 3,
            panes: Panes::default(),
            geometry: None,
            focus: Focus::Results,
            region_index: 0,
            field_index: 0,
            drag: None,
            trace,
            last_call_ms: None,
            last_layout_us: 0,
            solved_us: None,
            last_draw_us: 0,
            activity: None,
            trace_error: None,
        };
        bench.queue.push_back(Op::Overview { frame: 0 });
        bench.load(active);
        Ok(bench)
    }

    /// Writes a trace event. A trace that cannot be written ends there: the notice
    /// says so, and the session ends with that error.
    pub(super) fn trace(&mut self, event: Value) {
        if let Some(trace) = &mut self.trace
            && let Err(error) = trace.event(event)
        {
            self.trace = None;
            let error = format!("the trace could not be written: {error}");
            self.notice = error.clone();
            self.trace_error.get_or_insert(error);
        }
    }

    pub(super) fn frame(&self) -> &Frame {
        &self.frames[self.active]
    }

    pub(super) fn named_map(&self) -> Value {
        Value::Object(
            self.named
                .iter()
                .map(|(name, handle)| (name.clone(), json!(handle)))
                .collect::<Map<String, Value>>(),
        )
    }

    /// Queues what a view shows the first time it is opened.
    pub(super) fn load(&mut self, frame: usize) {
        let f = &mut self.frames[frame];
        if matches!(f.page, Load::Idle | Load::Cancelled) {
            f.page = Load::Loading;
            self.queue.push_back(Op::Records {
                frame,
                index: 0,
                cursor: None,
                select_last: false,
            });
        }
        let f = &mut self.frames[frame];
        if f.members.is_none() && f.reduction.is_none() && frame != 0 {
            self.queue.push_back(Op::Overview { frame });
        }
        let has_sets = !self.named.is_empty();
        let f = &mut self.frames[frame];
        if has_sets && matches!(f.regions, Load::Idle | Load::Cancelled) {
            f.regions = Load::Loading;
            self.queue.push_back(Op::Regions { frame });
        }
        let f = &mut self.frames[frame];
        if matches!(f.fields, Load::Idle | Load::Cancelled) {
            f.fields = Load::Loading;
            self.queue.push_back(Op::Fields { frame });
        }
        let f = &mut self.frames[frame];
        if matches!(f.histogram, Load::Idle | Load::Cancelled) {
            f.histogram = Load::Loading;
            self.queue.push_back(Op::Histogram { frame });
        }
    }

    /// The service the workbench calls: another client of the same session may call
    /// it too, as an MCP client beside the terminal would.
    pub fn service(&self) -> &Service {
        &self.service
    }

    /// The handle of the view shown.
    pub fn active_handle(&self) -> &str {
        &self.frame().handle
    }

    /// Whether a call is running or waiting to be made.
    pub fn busy(&self) -> bool {
        self.pending.is_some() || !self.queue.is_empty()
    }

    pub(super) fn call(&mut self, tool: &str, args: &Value) -> (Value, bool) {
        let started = Instant::now();
        let reply = self.service.call(tool, args);
        let ms = started.elapsed().as_secs_f64() * 1e3;
        let (value, is_error) = read_reply(tool, &reply);
        if tool != "triager_job" {
            self.last_call_ms = Some(ms);
        }
        self.trace(json!({
            "event": "call", "tool": tool,
            "view": args.get("view").or_else(|| args.get("mode")).cloned().unwrap_or(Value::Null),
            "action": args.get("action").cloned().unwrap_or(Value::Null),
            "ms": ms, "bytes": reply.json.len(),
            "status": value["status"].clone(), "error": is_error,
        }));
        (value, is_error)
    }
}
