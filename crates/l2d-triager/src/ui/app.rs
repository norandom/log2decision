//! The state of the terminal adapter over a workflow: the frame of each view, drills,
//! menus and their choices, moving rows, saving, and handling a key.

use std::{
    collections::HashMap,
    path::{Path, PathBuf},
};

use crossterm::event::{KeyCode, KeyEvent, KeyEventKind, KeyModifiers};

use super::layout::Panes;
use super::{App, Menu, Mode, REGIONS, ViewFrame};
use crate::flow::{Step, Workflow};

impl App {
    pub(super) fn new(flow: Workflow, session: Option<&Path>) -> Self {
        let mut frames = HashMap::new();
        frames.insert(flow.view().id, ViewFrame::default());
        Self {
            flow,
            frames,
            mode: Mode::Browse,
            session: session.map(Path::to_owned),
            revision: None,
            notice: String::new(),
            sidebar: 30,
            search_rows: 3,
            panes: Panes::default(),
            geometry: None,
            drag: None,
            fields_focused: false,
            region_index: 0,
        }
    }

    pub(super) fn local(&self) -> &ViewFrame {
        &self.frames[&self.flow.view().id]
    }
    pub(super) fn local_mut(&mut self) -> &mut ViewFrame {
        self.frames.entry(self.flow.view().id).or_default()
    }

    pub(super) fn drill(&mut self, step: Step) -> Result<(), String> {
        self.flow.drill(step)?;
        self.local_mut();
        self.mode = Mode::Browse;
        self.notice.clear();
        Ok(())
    }

    fn go_to(&mut self, view: usize) -> Result<(), String> {
        self.flow.goto(view)?;
        self.local_mut();
        self.mode = Mode::Browse;
        self.notice.clear();
        Ok(())
    }

    pub(super) fn menu_len(&self, kind: Menu) -> usize {
        match kind {
            Menu::Hosts => self.flow.view().hosts.len(),
            Menu::Hours => self.flow.view().hours.len(),
            Menu::Branches => self.flow.views().len(),
            Menu::Coverage => 3,
        }
    }

    pub(super) fn open_menu(&mut self, menu: Menu) -> Result<(), String> {
        if matches!(menu, Menu::Hosts | Menu::Hours) && !self.flow.dataset().occurrences_known {
            return Err("Occurrence locations are unavailable in this source.".into());
        }
        let selected = if menu == Menu::Branches {
            self.flow.view().id
        } else {
            0
        };
        self.mode = Mode::Menu(menu, selected);
        Ok(())
    }

    pub(super) fn choose(&mut self, menu: Menu, index: usize) -> Result<(), String> {
        let view = self.flow.view();
        let step = match menu {
            Menu::Branches => return self.go_to(index),
            Menu::Coverage => Step::Region(REGIONS[4 + index].1),
            Menu::Hosts => Step::Host(
                view.hosts
                    .keys()
                    .nth(index)
                    .cloned()
                    .ok_or("There are no host values in this view.")?,
            ),
            Menu::Hours => Step::Hour(
                view.hours
                    .keys()
                    .nth(index)
                    .cloned()
                    .ok_or("There are no hour values in this view.")?,
            ),
        };
        self.drill(step)
    }

    pub(super) fn move_rows(&mut self, by: isize) {
        let last = self.flow.view().members.len().saturating_sub(1);
        let frame = self.local_mut();
        frame.selected = frame.selected.saturating_add_signed(by).min(last);
    }

    pub(super) fn save(&mut self, path: PathBuf, expected: Option<String>) -> Result<(), String> {
        let revision = crate::session::save(&path, &self.flow.receipt(), expected.as_deref())?;
        self.revision = Some(revision);
        self.notice = format!("Saved {} to {}", self.flow.view().title, path.display());
        self.session = Some(path);
        self.mode = Mode::Browse;
        Ok(())
    }

    // User input errors stay on screen and keep the current immutable view alive.
    pub(super) fn handle(&mut self, key: KeyEvent) -> bool {
        if !matches!(key.kind, KeyEventKind::Press | KeyEventKind::Repeat) {
            return false;
        }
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
}
