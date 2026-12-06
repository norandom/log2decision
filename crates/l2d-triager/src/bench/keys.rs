//! Regions of the named sets and the allocation of a final work set, and the keys of
//! the workbench by mode.

use crossterm::event::{KeyCode, KeyEvent, KeyEventKind, KeyModifiers};
use serde_json::{Map, Value, json};

use super::Workbench;
use super::frame::Load;
use super::op::{Action, Mode, Op, SYNTAXES};
use super::start::Kind;

impl Workbench {
    /// The region of the named sets in `states` as a child view of the active one.
    pub(super) fn region(&mut self, states: &[(usize, &str)]) -> Result<(), String> {
        if states.iter().any(|(index, _)| *index >= self.named.len()) {
            return Err("This hunt names fewer sets; see the regions table (Tab).".into());
        }
        let from = self.active;
        let parent = &self.frames[from];
        if parent.kind == Kind::Final {
            return Err("Already allocated: press b to return to the candidate.".into());
        }
        let mut sets = Map::new();
        let selectors: Vec<Value> = states
            .iter()
            .map(|(index, state)| {
                let (name, handle) = &self.named[*index];
                sets.insert(name.clone(), json!(handle));
                json!({"state": {"set": name, "is": state}})
            })
            .collect();
        let expr = if selectors.len() == 1 {
            selectors.into_iter().next().expect("one")
        } else {
            json!({"intersection": selectors})
        };
        let title = states
            .iter()
            .map(|(index, state)| {
                let word = match *state {
                    "in" => "in",
                    "out" => "out",
                    _ => "not evaluated",
                };
                format!("{} {word}", self.named[*index].0)
            })
            .collect::<Vec<_>>()
            .join(" · ");
        let mut args = json!({"v": 1, "mode": "view", "snapshot": self.snapshot,
                              "sets": sets, "expr": expr});
        if parent.kind != Kind::Snapshot {
            args["scope"] = json!(parent.handle);
        }
        self.queue.push_back(Op::Child {
            from,
            title,
            tool: "triager_compose",
            args,
            key: "view",
        });
        Ok(())
    }

    fn allocate(&mut self, input: &str) -> Result<(), String> {
        let numbers = input
            .split_whitespace()
            .map(str::parse::<u64>)
            .collect::<Result<Vec<_>, _>>()
            .map_err(|_| "Enter slot counts as whole numbers.")?;
        let (general, unfamiliar, audit, seed) = match numbers.as_slice() {
            [g, u, a] => (*g, *u, *a, 5),
            [g, u, a, s] => (*g, *u, *a, *s),
            _ => {
                return Err(
                    "Enter general, unfamiliar and audit slots and an optional seed, \
                            for example 18 4 2 5."
                        .into(),
                );
            }
        };
        let frame = self.frame();
        if frame.kind != Kind::View {
            return Err("Reduce to a view first: allocation fills slots from a view.".into());
        }
        let d = frame.handle.clone();
        let total = general + unfamiliar + audit;
        let c = self
            .named
            .iter()
            .find(|(name, _)| name == "c")
            .map(|(_, handle)| handle.clone());
        let (sets, expr, pools) = match c {
            Some(c) => {
                let mut pools = Vec::new();
                for (name, limit, from, order) in [
                    (
                        "general",
                        general,
                        json!({"intersection": ["d", "c"]}),
                        json!(["score_desc", "record_id_ascending"]),
                    ),
                    (
                        "unfamiliar",
                        unfamiliar,
                        json!({"intersection": ["d", {"state": {"set": "c", "is": "not_evaluated"}}]}),
                        json!(["record_id_ascending"]),
                    ),
                    (
                        "audit",
                        audit,
                        json!({"difference": ["d", "c"]}),
                        json!(["seeded_hash", "record_id_ascending"]),
                    ),
                ] {
                    if limit == 0 {
                        continue;
                    }
                    let mut pool = json!({"name": name, "limit": limit, "from": from,
                                          "order": order});
                    if name == "audit" {
                        pool["seed"] = json!(seed);
                    }
                    pools.push(pool);
                }
                (
                    json!({"d": d, "c": c}),
                    json!({"intersection": ["d", "c"]}),
                    pools,
                )
            }
            None if unfamiliar == 0 && audit == 0 => (
                json!({"d": d}),
                json!("d"),
                vec![json!({"name": "general", "limit": general, "from": "d",
                            "order": ["score_desc", "record_id_ascending"]})],
            ),
            None => {
                return Err("Unfamiliar and audit slots need a set named c.".into());
            }
        };
        let args = json!({"v": 1, "mode": "allocate", "snapshot": self.snapshot, "sets": sets,
                          "expr": expr, "budget": {"total": total,
                          "duplicate_rule": "first_pool_wins", "shortfall": "leave_unfilled",
                          "pools": pools}});
        self.queue.push_back(Op::Child {
            from: self.active,
            title: format!("Analyst work set {general}+{unfamiliar}+{audit}"),
            tool: "triager_compose",
            args,
            key: "set",
        });
        self.mode = Mode::Browse;
        Ok(())
    }

    /// Handles a key; returns whether the workbench ends.
    pub fn press(&mut self, key: KeyEvent) -> bool {
        if !matches!(key.kind, KeyEventKind::Press | KeyEventKind::Repeat) {
            return false;
        }
        self.trace(json!({"event": "key", "code": format!("{:?}", key.code)}));
        if key.code == KeyCode::Char('c') && key.modifiers.contains(KeyModifiers::CONTROL) {
            return true;
        }
        match self.key(key) {
            Ok(quit) => quit,
            Err(error) => {
                self.notice = error;
                false
            }
        }
    }

    fn key(&mut self, key: KeyEvent) -> Result<bool, String> {
        let code = key.code;
        // Esc in an input (a search, a budget) leaves it and the running job goes on;
        // nothing typed is run. Elsewhere Esc cancels the running job first, then closes
        // what is open, and in browse mode goes back.
        if code == KeyCode::Esc && !self.mode.is_input() && self.cancel() {
            return Ok(false);
        }
        if !matches!(self.mode, Mode::Browse) && code == KeyCode::Esc {
            self.mode = Mode::Browse;
            return Ok(false);
        }
        let active = self.active;
        match &mut self.mode {
            Mode::Search => {
                let frame = &mut self.frames[active];
                match code {
                    KeyCode::Tab => frame.syntax = (frame.syntax + 1) % SYNTAXES.len(),
                    KeyCode::Enter if frame.draft.trim().is_empty() => {
                        return Err("Enter a search.".into());
                    }
                    KeyCode::Enter => {
                        let query = frame.draft.clone();
                        let syntax = SYNTAXES[frame.syntax];
                        self.queue.push_back(Op::Select {
                            from: active,
                            title: format!("search {syntax} {query}"),
                            syntax,
                            query,
                        });
                        self.mode = Mode::Browse;
                    }
                    _ => crate::ui::edit(&mut frame.draft, key),
                }
            }
            Mode::Menu {
                items, selected, ..
            } => match code {
                KeyCode::Enter if !items.is_empty() => {
                    let action = items[*selected].action.clone();
                    self.mode = Mode::Browse;
                    match action {
                        Action::Op(op) => self.queue.push_back(op),
                        Action::Go(frame) => self.go(frame),
                    }
                }
                KeyCode::Char('q' | 'b') => self.mode = Mode::Browse,
                _ => {
                    if let Some(by) = crate::ui::motion(code) {
                        *selected = selected
                            .saturating_add_signed(by)
                            .min(items.len().saturating_sub(1));
                    }
                }
            },
            Mode::Evidence {
                record,
                excerpt,
                scroll,
                ..
            } => match code {
                KeyCode::Char('x') if matches!(excerpt, Load::Idle | Load::Unavailable(_)) => {
                    *excerpt = Load::Loading;
                    let record = record.clone();
                    self.queue.push_back(Op::Evidence {
                        frame: active,
                        record,
                        excerpt: true,
                    });
                }
                KeyCode::Enter | KeyCode::Char('b' | 'q') => self.mode = Mode::Browse,
                _ => {
                    if let Some(by) = crate::ui::motion(code) {
                        *scroll = usize::from(*scroll)
                            .saturating_add_signed(by)
                            .min(usize::from(u16::MAX)) as u16;
                    }
                }
            },
            Mode::Allocate(input) => match code {
                KeyCode::Enter => {
                    let input = input.clone();
                    self.allocate(&input)?;
                }
                _ => crate::ui::edit(input, key),
            },
            Mode::Help(scroll) => {
                if let Some(by) = crate::ui::motion(code) {
                    *scroll = usize::from(*scroll)
                        .saturating_add_signed(by)
                        .min(usize::from(u16::MAX)) as u16;
                } else {
                    self.mode = Mode::Browse;
                }
            }
            Mode::Browse => return self.browse(code),
        }
        Ok(false)
    }
}
