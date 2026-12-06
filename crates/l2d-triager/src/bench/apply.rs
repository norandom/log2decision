//! Applying a result to the frames, a row of a records page, refining a view, and going
//! to a view or announcing one.

use serde_json::{Value, json};

use super::draw;
use super::frame::{Bucket, FieldRow, Frame, Histogram, Load, Page, Reduction, RegionRow, Row};
use super::op::{Action, Item, Mode, Op};
use super::start::Kind;
use super::{MAX_FRAMES, REGION_SETS, Workbench, pair, utc_seconds};

impl Workbench {
    pub(super) fn apply(&mut self, op: Op, result: &Value) {
        match op {
            Op::Overview { frame } => {
                self.frames[frame].members = Some(pair(&result["members"]));
                if result["activity"].is_object() {
                    self.activity = Some(result["activity"].clone());
                }
            }
            Op::Records {
                frame,
                index,
                cursor,
                select_last,
            } => {
                let rows: Vec<Row> = result["rows"]
                    .as_array()
                    .into_iter()
                    .flatten()
                    .map(|row| self.row(row))
                    .collect();
                let mut cursors = match &self.frames[frame].page {
                    Load::Ready(page) => page.cursors.clone(),
                    _ => Vec::new(),
                };
                cursors.truncate(index);
                cursors.push(cursor);
                let last = rows.len().saturating_sub(1);
                let f = &mut self.frames[frame];
                f.selected = if select_last { last } else { 0 };
                f.page = Load::Ready(Page {
                    rows,
                    index,
                    cursors,
                    next: result["page"]["next_cursor"].as_str().map(str::to_string),
                    total: pair(&result["page"]["total"]),
                });
            }
            Op::Regions { frame } => {
                let parse = |rows: &Value| -> Vec<RegionRow> {
                    rows.as_array()
                        .into_iter()
                        .flatten()
                        .map(|row| {
                            let (originals, occurrences) = pair(row);
                            RegionRow {
                                states: self
                                    .named
                                    .iter()
                                    .take(REGION_SETS)
                                    .enumerate()
                                    .filter_map(|(index, (name, _))| {
                                        Some((index, row["membership"][name].as_str()?.to_string()))
                                    })
                                    .collect(),
                                originals,
                                occurrences,
                            }
                        })
                        .collect()
                };
                let known = parse(&result["regions"]);
                let unknown = parse(&result["unknown_regions"]);
                self.frames[frame].regions = Load::Ready((known, unknown));
            }
            Op::Fields { frame } => {
                self.frames[frame].fields = match result["status"].as_str() {
                    Some("ready") => Load::Ready(
                        result["fields"]
                            .as_array()
                            .into_iter()
                            .flatten()
                            .map(|field| FieldRow {
                                name: field["field"].as_str().unwrap_or("").to_string(),
                                distinct: field["distinct_values"]["count"].as_u64().unwrap_or(0),
                                exact: field["distinct_values"]["exact"] == true,
                                with_value: pair(&field["with_value"]),
                                missing: pair(&field["missing"]),
                            })
                            .collect(),
                    ),
                    Some("projection_missing") => Load::Unavailable(
                        "No field is projected: open the source with `projections`.".into(),
                    ),
                    other => Load::Unavailable(format!("fields: {}", other.unwrap_or("?"))),
                };
            }
            Op::Histogram { frame } => {
                self.frames[frame].histogram = match result["status"].as_str() {
                    Some("ready") => {
                        let time = &result["time"];
                        Load::Ready(Histogram {
                            bucket_seconds: time["bucket_seconds"].as_i64().unwrap_or(3_600),
                            buckets: time["buckets"]
                                .as_array()
                                .into_iter()
                                .flatten()
                                .filter_map(|bucket| {
                                    let start = bucket["start"].as_str()?.to_string();
                                    Some(Bucket {
                                        start_seconds: utc_seconds(&start)?,
                                        start,
                                        originals: bucket["distinct_originals"]
                                            .as_u64()
                                            .unwrap_or(0),
                                        occurrences: bucket["occurrences"].as_u64().unwrap_or(0),
                                    })
                                })
                                .collect(),
                            with_time: pair(&time["with_time"]),
                            missing: pair(&time["missing_time"]),
                            invalid: pair(&time["invalid_time"]),
                            timezone: time["timezone"].as_str().unwrap_or("UTC").to_string(),
                        })
                    }
                    Some("projection_missing") => Load::Unavailable(
                        "No timestamp is projected: open the source with a `time` projection."
                            .into(),
                    ),
                    Some("time_unavailable") => Load::Unavailable(
                        "No occurrence has a valid timestamp; by archive entry instead (not \
                         time): press Tab to the fields and open `source`."
                            .into(),
                    ),
                    other => Load::Unavailable(format!("histogram: {}", other.unwrap_or("?"))),
                };
            }
            Op::Values { frame, field } => {
                let mut items: Vec<Item> = result["field"]["values"]
                    .as_array()
                    .into_iter()
                    .flatten()
                    .filter_map(|value| {
                        let text = value["value"].as_str()?.to_string();
                        let (originals, occurrences) = pair(value);
                        Some(Item {
                            label: format!(
                                "{:<24} {occurrences:>9} occ. {originals:>8} orig.",
                                draw::excerpt(&text, 24)
                            ),
                            action: Action::Op(self.refine(
                                frame,
                                format!("{field} = {text}"),
                                json!({"kind": "field", "field": field, "value": text}),
                            )),
                        })
                    })
                    .collect();
                let (originals, occurrences) = pair(&result["field"]["missing"]);
                if originals > 0 {
                    items.push(Item {
                        label: format!(
                            "{:<24} {occurrences:>9} occ. {originals:>8} orig.",
                            "(missing)"
                        ),
                        action: Action::Op(self.refine(
                            frame,
                            format!("{field} missing"),
                            json!({"kind": "field", "field": field, "missing": true}),
                        )),
                    });
                }
                let total = result["page"]["values_total"].as_u64().unwrap_or(0);
                let ranking = if result["field"]["ranking_exact"] == false {
                    ", ranked among retained values"
                } else {
                    ""
                };
                // A menu opens only where the analyst asked for it.
                if !self.waiting_on(frame) {
                    self.notice = format!(
                        "The values of {} are ready; Enter on the field opens them.",
                        draw::safe(&field)
                    );
                    return;
                }
                self.mode = Mode::Menu {
                    title: format!(
                        "{} · {} of {total} values by occurrences{ranking}",
                        draw::safe(&field),
                        items.len()
                    ),
                    items,
                    selected: 0,
                };
            }
            Op::Evidence {
                record, excerpt, ..
            } => {
                if let Mode::Evidence {
                    record: shown,
                    data,
                    excerpt: shown_excerpt,
                    ..
                } = &mut self.mode
                    && *shown == record
                {
                    if excerpt {
                        *shown_excerpt = Load::Ready(result.clone());
                    } else {
                        *data = Load::Ready(result.clone());
                    }
                }
            }
            Op::Select { from, title, .. } => {
                let Some(set) = result["set"].as_str() else {
                    self.notice = "the search returned no set".into();
                    return;
                };
                let parent = &self.frames[from];
                let args = if parent.kind == Kind::Snapshot {
                    json!({"v": 1, "mode": "view", "snapshot": self.snapshot,
                           "sets": {"s": set}, "expr": "s"})
                } else {
                    json!({"v": 1, "mode": "view", "snapshot": self.snapshot,
                           "scope": parent.handle, "sets": {"p": parent.handle, "s": set},
                           "expr": {"intersection": ["p", "s"]}})
                };
                self.queue.push_front(Op::Child {
                    from,
                    title,
                    tool: "triager_compose",
                    args,
                    key: "view",
                });
            }
            Op::Child {
                from, title, key, ..
            } => {
                let Some(handle) = result[key].as_str() else {
                    self.notice = format!("the result names no `{key}`");
                    return;
                };
                // The analyst may have gone on while the job ran: then the view is kept
                // and announced, and nothing switches under them.
                let follow = self.waiting_on(from);
                if let Some(known) = self.frames.iter().position(|f| f.handle == handle) {
                    if follow {
                        self.go(known);
                    } else {
                        self.announce(known);
                    }
                    return;
                }
                if self.frames.len() >= MAX_FRAMES {
                    self.notice = format!("This session keeps at most {MAX_FRAMES} views.");
                    return;
                }
                let mut frame = Frame::new(handle.to_string(), title, Some(from));
                let counts = &result["counts"];
                if counts.is_object() {
                    let occurrences = &result["occurrence_counts"];
                    frame.reduction = Some(Reduction {
                        originals: (
                            counts["in"].as_u64().unwrap_or(0),
                            counts["parent"].as_u64().unwrap_or(0),
                        ),
                        occurrences: (
                            occurrences["in"].as_u64().unwrap_or(0),
                            occurrences["parent"].as_u64().unwrap_or(0),
                        ),
                        unknown: counts["unknown"].as_u64().unwrap_or(0),
                    });
                    frame.members = Some((
                        counts["in"].as_u64().unwrap_or(0),
                        occurrences["in"].as_u64().unwrap_or(0),
                    ));
                }
                frame.matching = result["matching_occurrences"]["in"].as_u64();
                self.frames.push(frame);
                let index = self.frames.len() - 1;
                if follow {
                    self.go(index);
                } else {
                    self.announce(index);
                }
            }
            Op::Save { .. } => {
                let receipt = result["receipt"].as_str().unwrap_or("?");
                self.notice = format!(
                    "Saved receipt {receipt} ({} originals, {} occurrences retained); reopen \
                     it with l2d tui --receipt {receipt}",
                    result["retained"]["distinct_originals"], result["retained"]["occurrences"]
                );
                self.trace(json!({"event": "saved", "receipt": receipt}));
            }
        }
    }

    fn row(&self, row: &Value) -> Row {
        let locator = &row["locator"];
        Row {
            id: row["id"].as_str().unwrap_or("").to_string(),
            locator: match (locator["entry"].as_str(), locator["line"].as_u64()) {
                (Some(entry), Some(line)) => format!("{}:{line}", draw::safe(entry)),
                (Some(entry), None) => draw::safe(entry),
                _ => String::new(),
            },
            occurrences: row["occurrences"].as_u64().unwrap_or(0),
            states: self
                .named
                .iter()
                .map(|(name, _)| match row["membership"][name].as_str() {
                    Some("in") => '+',
                    Some("out") => '-',
                    Some(_) => '?',
                    None => ' ',
                })
                .collect(),
            allocation: row["allocation"]["pool"].as_str().map(|pool| {
                let outside = if row["allocation"]["outside_candidate"] == true {
                    "*"
                } else {
                    ""
                };
                format!(
                    "{} #{}{outside}",
                    draw::excerpt(pool, 10),
                    row["allocation"]["slot"]
                )
            }),
        }
    }

    pub(super) fn refine(&self, frame: usize, title: String, action: Value) -> Op {
        Op::Child {
            from: frame,
            title,
            tool: "triager_refine",
            args: json!({"v": 1, "set": self.frames[frame].handle, "action": action}),
            key: "view",
        }
    }

    /// Whether the analyst is still where a result of `from` was asked for: on that
    /// view, browsing (not typing a search, a budget or reading evidence or a menu).
    fn waiting_on(&self, from: usize) -> bool {
        self.active == from && matches!(self.mode, Mode::Browse)
    }

    /// Announces a view that ended after the analyst moved on.
    fn announce(&mut self, frame: usize) {
        self.notice = format!(
            "View ready: {} (#{frame}); v lists it.",
            draw::excerpt(&self.frames[frame].title, 48)
        );
        let handle = self.frames[frame].handle.clone();
        self.trace(json!({"event": "ready", "handle": handle}));
    }

    pub(super) fn go(&mut self, frame: usize) {
        self.active = frame;
        self.mode = Mode::Browse;
        self.load(frame);
        let handle = self.frames[frame].handle.clone();
        self.trace(json!({"event": "view", "handle": handle}));
    }
}
