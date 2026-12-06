//! Browsing keys, the regions table, the time menu, evidence, moving rows and the
//! mouse, and what the workbench shows as JSON and text.

use crossterm::event::{KeyCode, MouseButton, MouseEvent, MouseEventKind};
use ratatui::Terminal;
use ratatui::layout::{Position, Rect};
use serde_json::{Map, Value, json};

use super::draw;
use super::frame::{Load, RegionRow};
use super::op::{Action, Divider, Focus, Item, Mode, Op};
use super::start::Kind;
use super::{Workbench, utc_text};

impl Workbench {
    pub(super) fn browse(&mut self, code: KeyCode) -> Result<bool, String> {
        let region: Option<&[(usize, &str)]> = match code {
            KeyCode::Char('1') => Some(&[(0, "in"), (1, "out")]),
            KeyCode::Char('2') => Some(&[(0, "in"), (1, "in")]),
            KeyCode::Char('3') => Some(&[(0, "out"), (1, "in")]),
            KeyCode::Char('4') => Some(&[(0, "out"), (1, "out")]),
            KeyCode::Char('i') => Some(&[(2, "in")]),
            KeyCode::Char('o') => Some(&[(2, "out")]),
            KeyCode::Char('u') => Some(&[(2, "not_evaluated")]),
            _ => None,
        };
        if let Some(states) = region {
            self.region(states)?;
            return Ok(false);
        }
        let final_view = self.frame().kind == Kind::Final;
        match code {
            KeyCode::Char('q') => return Ok(true),
            KeyCode::Char('?') => self.mode = Mode::Help(0),
            KeyCode::Char('/') if final_view => {
                return Err("Already allocated: press b to return to the candidate.".into());
            }
            KeyCode::Char('/') => {
                self.mode = Mode::Search;
                self.notice.clear();
            }
            KeyCode::Char('v') => {
                let items = self
                    .frames
                    .iter()
                    .enumerate()
                    .map(|(index, frame)| Item {
                        label: format!(
                            "{index:>3} {}{}",
                            draw::excerpt(&frame.title, 50),
                            frame
                                .parent
                                .map_or(String::new(), |parent| format!("  (from #{parent})"))
                        ),
                        action: Action::Go(index),
                    })
                    .collect();
                self.mode = Mode::Menu {
                    title: "Views of this session".into(),
                    items,
                    selected: self.active,
                };
            }
            KeyCode::Char('t') => self.time_menu()?,
            KeyCode::Char('r') => self.reload(),
            KeyCode::Char('w') => {
                // The status line shows the counters once the notice is gone.
                self.notice.clear();
                self.queue.push_back(Op::Overview { frame: 0 });
            }
            KeyCode::Char('f') if final_view => {
                return Err("Already allocated: press b to return to the candidate.".into());
            }
            KeyCode::Char('f') => {
                self.mode = Mode::Allocate("2 1 1 5".into());
                self.notice.clear();
            }
            KeyCode::Char('s') => self.queue.push_back(Op::Save { frame: self.active }),
            KeyCode::Char('b') | KeyCode::Backspace | KeyCode::Esc => match self.frame().parent {
                Some(parent) => {
                    self.go(parent);
                    self.notice.clear();
                }
                None => self.notice = "At the investigation root.".into(),
            },
            KeyCode::Tab if self.panes.fields.width > 0 => {
                self.focus = match self.focus {
                    Focus::Results => Focus::Regions,
                    Focus::Regions => Focus::Fields,
                    Focus::Fields => Focus::Results,
                };
            }
            KeyCode::Enter => match self.focus {
                Focus::Results => self.open_evidence()?,
                Focus::Regions => {
                    let rows = self.region_rows();
                    let states: Vec<(usize, String)> = rows
                        .get(self.region_index)
                        .ok_or("No region is selected.")?
                        .states
                        .clone();
                    let states: Vec<(usize, &str)> =
                        states.iter().map(|(i, s)| (*i, s.as_str())).collect();
                    self.region(&states)?;
                }
                Focus::Fields => {
                    let field = self
                        .frame()
                        .fields
                        .ready()
                        .and_then(|fields| fields.get(self.field_index))
                        .map(|field| field.name.clone())
                        .ok_or("No field is selected.")?;
                    self.queue.push_back(Op::Values {
                        frame: self.active,
                        field,
                    });
                }
            },
            KeyCode::Char('[') => self.sidebar = self.sidebar.saturating_sub(2).max(20),
            KeyCode::Char(']') => self.sidebar = (self.sidebar + 2).min(68),
            KeyCode::Char('-') => self.search_rows = self.search_rows.saturating_sub(1).max(3),
            KeyCode::Char('+') => self.search_rows = (self.search_rows + 1).min(10),
            _ => {
                if let Some(by) = crate::ui::motion(code) {
                    match self.focus {
                        Focus::Results => self.move_rows(by),
                        Focus::Regions => {
                            let last = self.region_rows().len().saturating_sub(1);
                            self.region_index =
                                self.region_index.saturating_add_signed(by).min(last);
                        }
                        Focus::Fields => {
                            let last = self
                                .frame()
                                .fields
                                .ready()
                                .map_or(0, |fields| fields.len().saturating_sub(1));
                            self.field_index = self.field_index.saturating_add_signed(by).min(last);
                        }
                    }
                }
            }
        }
        Ok(false)
    }

    /// The regions of the active view: fully evaluated first, then with unknowns.
    fn region_rows(&self) -> Vec<RegionRow> {
        match self.frame().regions.ready() {
            Some((known, unknown)) => known.iter().chain(unknown).cloned().collect(),
            None => Vec::new(),
        }
    }

    fn time_menu(&mut self) -> Result<(), String> {
        let frame = self.active;
        let histogram = match &self.frames[frame].histogram {
            Load::Ready(histogram) => histogram.clone(),
            Load::Unavailable(why) => return Err(why.clone()),
            _ => return Err("The histogram is still loading.".into()),
        };
        let mut items: Vec<Item> = histogram
            .buckets
            .iter()
            .map(|bucket| {
                let end = utc_text(bucket.start_seconds + histogram.bucket_seconds);
                Item {
                    label: format!(
                        "{}  {:>9} occ. {:>8} orig.",
                        bucket.start, bucket.occurrences, bucket.originals
                    ),
                    action: Action::Op(self.refine(
                        frame,
                        format!("time {} +{}s", bucket.start, histogram.bucket_seconds),
                        json!({"kind": "time", "start": bucket.start, "end": end}),
                    )),
                }
            })
            .collect();
        let (originals, occurrences) = (
            histogram.missing.0 + histogram.invalid.0,
            histogram.missing.1 + histogram.invalid.1,
        );
        if occurrences > 0 {
            items.push(Item {
                label: format!("no valid time          {occurrences:>9} occ. {originals:>8} orig."),
                action: Action::Op(self.refine(
                    frame,
                    "no valid time".into(),
                    json!({"kind": "time", "no_time": true}),
                )),
            });
        }
        self.mode = Mode::Menu {
            title: format!(
                "Time buckets of {} s ({}), occurrences with their originals",
                histogram.bucket_seconds, histogram.timezone
            ),
            items,
            selected: 0,
        };
        Ok(())
    }

    fn open_evidence(&mut self) -> Result<(), String> {
        let frame = self.frame();
        let row = frame
            .page
            .ready()
            .and_then(|page| page.rows.get(frame.selected))
            .ok_or("No original is selected.")?;
        let record = row.id.clone();
        self.mode = Mode::Evidence {
            record: record.clone(),
            data: Load::Loading,
            excerpt: Load::Idle,
            scroll: 0,
        };
        self.queue.push_back(Op::Evidence {
            frame: self.active,
            record,
            excerpt: false,
        });
        Ok(())
    }

    fn move_rows(&mut self, by: isize) {
        let active = self.active;
        let Load::Ready(page) = &self.frames[active].page else {
            return;
        };
        let selected = self.frames[active].selected;
        let last = page.rows.len().saturating_sub(1);
        let wanted = selected as isize + by.clamp(-1_000_000, 1_000_000);
        if wanted > last as isize && by != isize::MAX && page.next.is_some() && selected == last {
            let cursor = page.next.clone();
            let index = page.index + 1;
            self.queue.push_back(Op::Records {
                frame: active,
                index,
                cursor,
                select_last: false,
            });
            return;
        }
        if wanted < 0 && by != isize::MIN && page.index > 0 && selected == 0 {
            let index = page.index - 1;
            let cursor = page.cursors.get(index).cloned().flatten();
            self.queue.push_back(Op::Records {
                frame: active,
                index,
                cursor,
                select_last: true,
            });
            return;
        }
        self.frames[active].selected = selected.saturating_add_signed(by).min(last);
    }

    pub(super) fn mouse(&mut self, event: MouseEvent) {
        if !matches!(self.mode, Mode::Browse) {
            return;
        }
        let point = Position::new(event.column, event.row);
        let panes = self.panes;
        match event.kind {
            MouseEventKind::Down(MouseButton::Left)
                if panes.search.contains(point) && event.row + 1 == panes.search.bottom() =>
            {
                self.drag = Some(Divider::Search)
            }
            MouseEventKind::Down(MouseButton::Left)
                if panes.fields.contains(point) && event.column + 1 == panes.fields.right() =>
            {
                self.drag = Some(Divider::Fields)
            }
            MouseEventKind::Drag(MouseButton::Left) => match self.drag {
                Some(Divider::Fields) => {
                    self.sidebar = (event.column.saturating_sub(panes.fields.x) + 1).clamp(20, 68)
                }
                Some(Divider::Search) => {
                    self.search_rows = (event.row.saturating_sub(panes.search.y) + 1).clamp(3, 10)
                }
                None => {}
            },
            MouseEventKind::Up(_) => self.drag = None,
            MouseEventKind::ScrollDown => self.move_rows(3),
            MouseEventKind::ScrollUp => self.move_rows(-3),
            MouseEventKind::Down(MouseButton::Left) if panes.results.contains(point) => {
                self.focus = Focus::Results;
                let first = panes.results.y + 2;
                if event.row >= first && event.row + 1 < panes.results.bottom() {
                    let visible = usize::from(panes.results.height.saturating_sub(3)).max(1);
                    let frame = &mut self.frames[self.active];
                    let rows = frame.page.ready().map_or(0, |page| page.rows.len());
                    let index = frame.selected / visible * visible + usize::from(event.row - first);
                    if index < rows {
                        frame.selected = index;
                    }
                }
            }
            _ => {}
        }
    }

    /// What the workbench shows, as JSON: the active view, its counts, its first page
    /// and the regions of the named sets. Runs the calls it needs to its end.
    pub fn summary(&mut self) -> Value {
        self.settle();
        let frame = self.frame();
        let page = frame.page.ready();
        json!({
            "origin": self.origin,
            "snapshot": self.snapshot,
            "named": self.named_map(),
            "view": {"handle": frame.handle, "title": frame.title,
                     "kind": format!("{:?}", frame.kind).to_lowercase()},
            "members": frame.members.map(|(o, c)| json!({"distinct_originals": o, "occurrences": c})),
            "page": page.map(|page| json!({
                "total": {"distinct_originals": page.total.0, "occurrences": page.total.1},
                "rows": page.rows.iter().map(|row| json!({
                    "id": row.id, "occurrences": row.occurrences,
                    "membership": row.states.iter().collect::<String>(),
                    "allocation": row.allocation,
                })).collect::<Vec<_>>(),
                "more": page.next.is_some(),
            })),
            "regions": frame.regions.ready().map(|(known, unknown)| {
                known.iter().chain(unknown).map(|region| json!({
                    "membership": region.states.iter().map(|(i, s)| (self.named[*i].0.clone(), json!(s))).collect::<Map<String, Value>>(),
                    "distinct_originals": region.originals, "occurrences": region.occurrences,
                })).collect::<Vec<_>>()
            }),
            "activity": self.activity,
            "notice": self.notice,
        })
    }

    /// Draws the workbench into a frame of `width` × `height` cells and returns its
    /// text: for tests and for checking a layout without a terminal.
    pub fn render_text(&mut self, width: u16, height: u16) -> String {
        let mut terminal = Terminal::new(ratatui::backend::TestBackend::new(width, height))
            .expect("a test backend");
        terminal
            .draw(|frame| draw::screen(frame, self))
            .expect("drawing into a test backend");
        let buffer = terminal.backend().buffer();
        (0..height)
            .map(|y| {
                (0..width)
                    .map(|x| buffer[(x, y)].symbol())
                    .collect::<String>()
            })
            .collect::<Vec<_>>()
            .join("\n")
    }

    /// The trace event of one drawn frame.
    pub(super) fn frame_drawn(&mut self, area: Rect, draw_us: u64) {
        self.last_draw_us = draw_us;
        let layout_us = self.solved_us.take();
        let (sidebar, search_rows) = (self.panes.fields.width, self.panes.search.height);
        self.trace(
            json!({"event": "frame", "width": area.width, "height": area.height,
                          "sidebar": sidebar, "search_rows": search_rows,
                          "layout_us": layout_us, "draw_us": draw_us}),
        );
    }
}
