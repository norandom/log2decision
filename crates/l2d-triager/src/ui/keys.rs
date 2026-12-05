//! The keys of the terminal adapter by mode, the browsing keys, and the mouse.

use std::path::PathBuf;

use crossterm::event::{KeyCode, KeyEvent, MouseButton, MouseEvent, MouseEventKind};
use ratatui::layout::Position;

use super::draw;
use super::raw::RawBrowser;
use super::{App, Divider, Menu, Mode, REGIONS, SEARCH_MODES, edit, motion, search_kind};
use crate::flow::{Budget, Search, Step};

impl App {
    pub(super) fn key(&mut self, key: KeyEvent) -> Result<bool, String> {
        let code = key.code;
        if !matches!(self.mode, Mode::Browse | Mode::Raw { .. }) && code == KeyCode::Esc {
            self.mode = Mode::Browse;
            self.notice.clear();
            return Ok(false);
        }
        match &mut self.mode {
            Mode::Search => {
                let local = self.local_mut();
                match code {
                    KeyCode::Tab => local.syntax = (local.syntax + 1) % SEARCH_MODES.len(),
                    KeyCode::Enter => {
                        let search = Search {
                            kind: search_kind(local.syntax),
                            query: local.draft.clone(),
                        };
                        self.drill(Step::Search(search))?;
                    }
                    _ => edit(&mut local.draft, key),
                }
            }
            Mode::Menu(menu, selected) => {
                let (menu, mut selected) = (*menu, *selected);
                let len = self.menu_len(menu);
                match code {
                    KeyCode::Enter if len > 0 => self.choose(menu, selected)?,
                    KeyCode::Char('i' | 'o' | 'u') if menu == Menu::Coverage => {
                        let idx = match code {
                            KeyCode::Char('i') => 0,
                            KeyCode::Char('o') => 1,
                            _ => 2,
                        };
                        self.choose(menu, idx)?;
                    }
                    _ => {
                        if let Some(by) = motion(code) {
                            selected = selected
                                .saturating_add_signed(by)
                                .min(len.saturating_sub(1));
                            self.mode = Mode::Menu(menu, selected);
                        }
                    }
                }
            }
            Mode::Allocate(input) if code == KeyCode::Enter => {
                let numbers = input
                    .split_whitespace()
                    .map(str::parse::<usize>)
                    .collect::<Result<Vec<_>, _>>()
                    .map_err(|_| "Enter three nonnegative slot counts.")?;
                let [general, unfamiliar, audit] = numbers.as_slice() else {
                    return Err(
                        "Enter slots for general, unfamiliar and audit, for example 2 1 1.".into(),
                    );
                };
                general
                    .checked_add(*unfamiliar)
                    .and_then(|n| n.checked_add(*audit))
                    .ok_or("The total exceeds the supported budget.")?;
                self.drill(Step::Allocate(Budget {
                    general: *general,
                    unfamiliar: *unfamiliar,
                    audit: *audit,
                    ..Default::default()
                }))?;
            }
            Mode::SaveAs(input) if code == KeyCode::Enter => {
                if input.trim().is_empty() {
                    return Err("Enter a receipt path.".into());
                }
                let path = PathBuf::from(&*input);
                self.save(path, None)?;
            }
            Mode::Allocate(input) | Mode::SaveAs(input) => edit(input, key),
            Mode::Evidence { scroll, .. } => {
                if code == KeyCode::Char('r') {
                    let evidence_scroll = Some(*scroll);
                    self.mode = Mode::Raw {
                        browser: RawBrowser::new(self.local().selected),
                        evidence_scroll,
                    };
                } else if matches!(code, KeyCode::Enter | KeyCode::Char('b' | 'q')) {
                    self.mode = Mode::Browse;
                } else if let Some(by) = motion(code) {
                    *scroll = usize::from(*scroll)
                        .saturating_add_signed(by)
                        .min(u16::MAX.into()) as u16;
                }
            }
            Mode::Raw {
                browser,
                evidence_scroll,
            } => {
                if matches!(code, KeyCode::Esc | KeyCode::Char('b' | 'q' | 'r')) {
                    self.mode = match *evidence_scroll {
                        Some(scroll) => Mode::Evidence {
                            scroll,
                            lines: draw::evidence_lines(self),
                        },
                        None => Mode::Browse,
                    };
                } else {
                    browser.handle(code, &self.flow);
                }
            }
            Mode::Help(scroll) => {
                if let Some(by) = motion(code) {
                    *scroll = usize::from(*scroll)
                        .saturating_add_signed(by)
                        .min(u16::MAX.into()) as u16;
                } else {
                    self.mode = Mode::Browse;
                }
            }
            Mode::Browse => return self.browse(code),
        }
        Ok(false)
    }

    fn browse(&mut self, code: KeyCode) -> Result<bool, String> {
        let region = match code {
            KeyCode::Char(ch) => REGIONS.iter().find(|r| r.0 == ch),
            _ => None,
        };
        if self.flow.view().is_final()
            && (region.is_some() || matches!(code, KeyCode::Char('f' | '/' | 'h' | 't' | 'c')))
        {
            return Err("Already allocated. Press b to return to the candidate and change its budget or filters.".into());
        }
        if let Some((_, region, _)) = region {
            self.drill(Step::Region(*region))?;
            return Ok(false);
        }
        match code {
            KeyCode::Char('q') => return Ok(true),
            KeyCode::Char('r') => {
                if self.flow.view().members.is_empty() {
                    return Err("No originals in this view.".into());
                }
                self.mode = Mode::Raw {
                    browser: RawBrowser::new(self.local().selected),
                    evidence_scroll: None,
                };
                self.notice.clear();
            }
            KeyCode::Char('?') => self.mode = Mode::Help(0),
            KeyCode::Char('/') => {
                self.mode = Mode::Search;
                self.notice.clear();
            }
            KeyCode::Char('h') => self.open_menu(Menu::Hosts)?,
            KeyCode::Char('t') => self.open_menu(Menu::Hours)?,
            KeyCode::Char('c') => self.open_menu(Menu::Coverage)?,
            KeyCode::Char('v') => self.open_menu(Menu::Branches)?,
            KeyCode::Esc | KeyCode::Backspace | KeyCode::Char('b') => {
                if self.flow.back() {
                    self.local_mut();
                    self.notice.clear();
                } else {
                    self.notice = "At the investigation root.".into();
                }
            }
            KeyCode::Char('f') => {
                self.mode = Mode::Allocate("2 1 1".into());
                self.notice.clear();
            }
            KeyCode::Char(ch @ ('s' | 'S')) => match (&self.session, ch) {
                (Some(path), 's') => self.save(path.clone(), self.revision.clone())?,
                _ => {
                    self.mode = Mode::SaveAs(String::new());
                    self.notice.clear();
                }
            },
            KeyCode::Tab if self.panes.fields.width > 0 && !self.flow.view().is_final() => {
                self.fields_focused = !self.fields_focused
            }
            KeyCode::Enter if self.fields_focused && !self.flow.view().is_final() => {
                self.drill(Step::Region(REGIONS[self.region_index].1))?
            }
            KeyCode::Enter if !self.flow.view().members.is_empty() => {
                self.mode = Mode::Evidence {
                    scroll: 0,
                    lines: draw::evidence_lines(self),
                }
            }
            KeyCode::Char('[') => self.sidebar = self.sidebar.saturating_sub(2).max(20),
            KeyCode::Char(']') => self.sidebar = (self.sidebar + 2).min(68),
            KeyCode::Char('-') => self.search_rows = self.search_rows.saturating_sub(1).max(3),
            KeyCode::Char('+') => self.search_rows = (self.search_rows + 1).min(10),
            _ => {
                if let Some(by) = motion(code) {
                    if self.fields_focused {
                        self.region_index = self.region_index.saturating_add_signed(by).min(6);
                    } else {
                        self.move_rows(by);
                    }
                }
            }
        }
        Ok(false)
    }

    pub(super) fn mouse(&mut self, event: MouseEvent) {
        if let Mode::Raw { browser, .. } = &mut self.mode {
            match event.kind {
                MouseEventKind::ScrollDown => browser.handle(KeyCode::Down, &self.flow),
                MouseEventKind::ScrollUp => browser.handle(KeyCode::Up, &self.flow),
                _ => {}
            }
            return;
        }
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
                self.fields_focused = false;
                let first_row = panes.results.y + 2;
                if event.row >= first_row && event.row + 1 < panes.results.bottom() {
                    let page = usize::from(panes.results.height.saturating_sub(3)).max(1);
                    let index =
                        self.local().selected / page * page + usize::from(event.row - first_row);
                    if index < self.flow.view().members.len() {
                        self.local_mut().selected = index;
                    }
                }
            }
            _ => {}
        }
    }
}
