//! The jobs of the workbench: the request of an operation, starting, polling, settling
//! and cancelling its job, and what an ended job leaves.

use std::time::{Duration, Instant};

use serde_json::{Map, Value, json};

use super::frame::Load;
use super::op::{Mode, Op, Pending};
use super::start::Kind;
use super::{PAGE_ROWS, REGION_SETS, VALUE_ROWS, Workbench, fault};

impl Workbench {
    fn request(&self, op: &Op) -> (&'static str, Value) {
        let handle = |frame: &usize| self.frames[*frame].handle.clone();
        match op {
            Op::Overview { frame } => (
                "triager_inspect",
                json!({"v": 1, "handle": handle(frame), "view": "overview"}),
            ),
            Op::Records { frame, cursor, .. } => {
                let mut projection = vec!["id", "locator", "occurrences", "membership"];
                if self.frames[*frame].kind == Kind::Final {
                    projection.push("allocation");
                }
                let mut args = json!({"v": 1, "handle": handle(frame), "view": "records",
                                      "limit": PAGE_ROWS, "projection": projection});
                if !self.named.is_empty() {
                    args["sets"] = self.named_map();
                }
                if let Some(cursor) = cursor {
                    args["cursor"] = json!(cursor);
                }
                ("triager_inspect", args)
            }
            Op::Regions { frame } => {
                let sets: Map<String, Value> = self
                    .named
                    .iter()
                    .take(REGION_SETS)
                    .map(|(name, handle)| (name.clone(), json!(handle)))
                    .collect();
                (
                    "triager_inspect",
                    json!({"v": 1, "handle": handle(frame), "view": "regions", "sets": sets}),
                )
            }
            Op::Fields { frame } => (
                "triager_inspect",
                json!({"v": 1, "handle": handle(frame), "view": "fields"}),
            ),
            Op::Histogram { frame } => (
                "triager_inspect",
                json!({"v": 1, "handle": handle(frame), "view": "histogram"}),
            ),
            Op::Values { frame, field } => (
                "triager_inspect",
                json!({"v": 1, "handle": handle(frame), "view": "fields", "field": field,
                       "limit": VALUE_ROWS}),
            ),
            Op::Evidence {
                frame,
                record,
                excerpt,
            } => {
                let mut args = json!({"v": 1, "handle": handle(frame), "view": "evidence",
                                      "record": record});
                if !self.named.is_empty() {
                    args["sets"] = self.named_map();
                }
                if *excerpt {
                    args["projection"] =
                        json!(["id", "locator", "occurrences", "membership", "excerpt"]);
                }
                ("triager_inspect", args)
            }
            Op::Select {
                from,
                syntax,
                query,
                ..
            } => (
                "triager_select",
                json!({"v": 1, "scope": handle(from),
                       "producer": {"kind": "filter", "syntax": syntax, "query": query}}),
            ),
            Op::Child { tool, args, .. } => (tool, args.clone()),
            Op::Save { frame } => {
                let mut args = json!({"v": 1, "handle": handle(frame)});
                if !self.named.is_empty() {
                    args["sets"] = self.named_map();
                }
                ("triager_save", args)
            }
        }
    }

    fn start(&mut self, op: Op) {
        let begun = Instant::now();
        let (tool, args) = self.request(&op);
        let (value, is_error) = self.call(tool, &args);
        if is_error {
            self.done(&op, begun, "error", &Value::Null);
            self.fail(&op, &value);
        } else if value["status"] == "running"
            && let Some(job) = value["job"].as_str()
        {
            self.pending = Some(Pending {
                op,
                job: job.to_string(),
                started: begun,
                cancel: false,
            });
        } else {
            self.done(&op, begun, "ready", &value);
            self.apply(op, &value);
        }
    }

    /// The trace event of an operation that ended: `ms` from its call to its result as
    /// the workbench saw it, with the polls of its job; `service_ms` and `queue_ms` as the
    /// service states them in the result's cost (the time of the work itself, apart from
    /// the polling).
    fn done(&mut self, op: &Op, begun: Instant, outcome: &str, result: &Value) {
        let ms = begun.elapsed().as_secs_f64() * 1e3;
        let cost = &result["cost"];
        self.trace(
            json!({"event": "op", "op": op.label(), "outcome": outcome, "ms": ms,
                          "service_ms": cost["elapsed_ms"], "queue_ms": cost["queue_ms"]}),
        );
    }

    /// How long the event loop waits before it polls the running job again: often at
    /// first, so a short job is seen soon after it ends, then at most every 100 ms.
    pub(super) fn poll_interval(&self) -> Option<Duration> {
        let pending = self.pending.as_ref()?;
        let age = pending.started.elapsed();
        Some((age / 4).clamp(Duration::from_millis(5), Duration::from_millis(100)))
    }

    /// Makes progress: polls the running job, or makes the next queued call. Returns
    /// whether anything that is drawn changed.
    pub fn tick(&mut self) -> bool {
        if let Some(pending) = &self.pending {
            let job = pending.job.clone();
            let (status, is_error) = self.call(
                "triager_job",
                &json!({"v": 1, "job": job, "action": "status"}),
            );
            if is_error {
                let pending = self.pending.take().expect("polled");
                self.done(&pending.op, pending.started, "error", &Value::Null);
                self.fail(&pending.op, &status);
                return true;
            }
            return match status["status"].as_str() {
                Some("completed") => {
                    let pending = self.pending.take().expect("polled");
                    let result = status["result"].clone();
                    self.done(&pending.op, pending.started, "ready", &result);
                    self.apply(pending.op, &result);
                    true
                }
                Some("cancelled") => {
                    let pending = self.pending.take().expect("polled");
                    self.done(&pending.op, pending.started, "cancelled", &Value::Null);
                    self.cancelled(&pending.op);
                    true
                }
                Some("failed" | "interrupted") => {
                    let pending = self.pending.take().expect("polled");
                    self.done(&pending.op, pending.started, "failed", &Value::Null);
                    self.fail(&pending.op, &json!({"error": status["error"].clone()}));
                    true
                }
                // The clock of the running job is drawn.
                _ => true,
            };
        }
        match self.queue.pop_front() {
            Some(op) => {
                self.start(op);
                true
            }
            None => false,
        }
    }

    /// Runs every queued call and job to its end: for `--json` and for tests.
    pub fn settle(&mut self) {
        while self.busy() {
            if self.pending.is_some() {
                std::thread::sleep(Duration::from_millis(5));
            }
            self.tick();
        }
    }

    /// Asks the service to cancel the running job.
    pub(super) fn cancel(&mut self) -> bool {
        let Some(pending) = &mut self.pending else {
            return false;
        };
        if pending.cancel {
            return true;
        }
        pending.cancel = true;
        let job = pending.job.clone();
        let label = pending.op.label();
        let (value, is_error) = self.call(
            "triager_job",
            &json!({"v": 1, "job": job, "action": "cancel"}),
        );
        self.notice = if is_error {
            fault(&value)
        } else {
            format!("Cancelling {label}…")
        };
        true
    }

    /// A cancelled job commits nothing, and what is queued behind it still runs: a
    /// search's follow-up is queued only when the search succeeded. A cancelled pane
    /// is idle again, so revisiting the view or `r` loads it.
    fn cancelled(&mut self, op: &Op) {
        self.unload(op, "cancelled");
        self.idle(op);
        self.notice = format!(
            "Cancelled {}; nothing was changed. r loads it again.",
            op.label()
        );
    }

    /// The pane of a pane op, back to idle.
    fn idle(&mut self, op: &Op) {
        match op {
            Op::Records { frame, .. } if self.frames[*frame].page.ready().is_none() => {
                self.frames[*frame].page = Load::Cancelled
            }
            Op::Regions { frame } => self.frames[*frame].regions = Load::Cancelled,
            Op::Fields { frame } => self.frames[*frame].fields = Load::Cancelled,
            Op::Histogram { frame } => self.frames[*frame].histogram = Load::Cancelled,
            _ => {}
        }
    }

    /// Loads again every pane of the active view that was cancelled or refused.
    pub(super) fn reload(&mut self) {
        let frame = &mut self.frames[self.active];
        if matches!(frame.page, Load::Unavailable(_)) {
            frame.page = Load::Idle;
        }
        if matches!(frame.regions, Load::Unavailable(_)) {
            frame.regions = Load::Idle;
        }
        if matches!(frame.fields, Load::Unavailable(_)) {
            frame.fields = Load::Idle;
        }
        if matches!(frame.histogram, Load::Unavailable(_)) {
            frame.histogram = Load::Idle;
        }
        self.notice.clear();
        self.load(self.active);
    }

    fn unload(&mut self, op: &Op, why: &str) {
        let why = why.to_string();
        match op {
            Op::Records { frame, .. } if self.frames[*frame].page.ready().is_none() => {
                self.frames[*frame].page = Load::Unavailable(why)
            }
            Op::Regions { frame } => self.frames[*frame].regions = Load::Unavailable(why),
            Op::Fields { frame } => self.frames[*frame].fields = Load::Unavailable(why),
            Op::Histogram { frame } => self.frames[*frame].histogram = Load::Unavailable(why),
            Op::Evidence {
                excerpt, record, ..
            } => {
                if let Mode::Evidence {
                    record: shown,
                    data,
                    excerpt: shown_excerpt,
                    ..
                } = &mut self.mode
                    && shown == record
                {
                    if *excerpt {
                        *shown_excerpt = Load::Unavailable(why);
                    } else {
                        *data = Load::Unavailable(why);
                    }
                }
            }
            _ => {}
        }
    }

    fn fail(&mut self, op: &Op, payload: &Value) {
        let message = fault(payload);
        match op {
            Op::Fields { .. } | Op::Histogram { .. } | Op::Regions { .. } | Op::Evidence { .. } => {
                self.unload(op, &message)
            }
            Op::Records { .. } => {
                self.unload(op, &message);
                self.notice = message;
            }
            Op::Overview { .. } => {}
            // A failed search, drill, values page or save commits nothing and has no
            // follow-up queued; the panes queued behind it still load.
            _ => self.notice = message,
        }
    }
}
