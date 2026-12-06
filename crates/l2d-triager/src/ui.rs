//! Keyboard and terminal adapter over the same immutable views used for receipts.
mod app;
pub(crate) mod draw;
mod keys;
pub(crate) mod layout;
mod raw;

use std::{
    collections::HashMap,
    io::{self, IsTerminal},
    path::{Path, PathBuf},
};

use crossterm::{
    cursor::Show,
    event::{
        self, DisableMouseCapture, EnableMouseCapture, Event, KeyCode, KeyEvent, KeyEventKind,
        KeyModifiers, MouseEventKind,
    },
    execute,
    terminal::{EnterAlternateScreen, LeaveAlternateScreen, enable_raw_mode},
};
use ratatui::{Terminal, backend::CrosstermBackend};

use crate::flow::{Region, SearchKind, Workflow};
use layout::Panes;
use raw::RawBrowser;

const REGIONS: [(char, Region, &str); 7] = [
    ('1', Region::AOnly, "A minus B"),
    ('2', Region::Both, "A and B"),
    ('3', Region::BOnly, "B minus A"),
    ('4', Region::Neither, "Neither A nor B"),
    ('i', Region::Recommended, "C recommended"),
    ('o', Region::Pass, "C pass"),
    ('u', Region::Unknown, "C unknown"),
];

#[derive(Clone, Copy, PartialEq)]
enum Menu {
    Hosts,
    Hours,
    Branches,
    Coverage,
}

enum Mode {
    Browse,
    Search,
    Menu(Menu, usize),
    Evidence {
        scroll: u16,
        lines: Vec<ratatui::text::Line<'static>>,
    },
    Raw {
        browser: RawBrowser,
        evidence_scroll: Option<u16>,
    },
    Help(u16),
    Allocate(String),
    SaveAs(String),
}

#[derive(Default)]
struct ViewFrame {
    selected: usize,
    draft: String,
    syntax: usize,
}

#[derive(Clone, Copy)]
enum Divider {
    Fields,
    Search,
}

struct App {
    flow: Workflow,
    mode: Mode,
    frames: HashMap<usize, ViewFrame>,
    session: Option<PathBuf>,
    revision: Option<String>,
    notice: String,
    sidebar: u16,
    search_rows: u16,
    panes: Panes,
    geometry: Option<(ratatui::layout::Rect, u16, u16)>,
    drag: Option<Divider>,
    fields_focused: bool,
    region_index: usize,
}

pub(crate) fn motion(code: KeyCode) -> Option<isize> {
    Some(match code {
        KeyCode::Down | KeyCode::Char('j') => 1,
        KeyCode::Up | KeyCode::Char('k') => -1,
        KeyCode::PageDown => 10,
        KeyCode::PageUp => -10,
        KeyCode::Home => isize::MIN,
        KeyCode::End => isize::MAX,
        _ => return None,
    })
}

const SEARCH_MODES: [SearchKind; 4] = [
    SearchKind::Spl,
    SearchKind::Literal,
    SearchKind::Glob,
    SearchKind::Regex,
];

fn search_kind(index: usize) -> SearchKind {
    SEARCH_MODES[index]
}

pub(crate) fn edit(input: &mut String, key: KeyEvent) {
    let chord = key
        .modifiers
        .intersects(KeyModifiers::CONTROL | KeyModifiers::ALT);
    match key.code {
        KeyCode::Char('u') if chord => input.clear(),
        // Many terminals send Ctrl+H (0x08) for Backspace, as an SSH PTY may.
        KeyCode::Backspace | KeyCode::Char('h') if key.code == KeyCode::Backspace || chord => {
            input.pop();
        }
        // Any other chord is a command, not text.
        KeyCode::Char(_) if chord => {}
        KeyCode::Char(ch) if !ch.is_control() && input.len() + ch.len_utf8() <= 4096 => {
            input.push(ch)
        }
        _ => {}
    }
}

// A failed initialization, draw, read or unwind still releases terminal ownership.
pub(crate) struct RawTerminal {
    #[cfg(not(windows))]
    restore_cooked: bool,
    #[cfg(windows)]
    console: [(std::os::windows::io::RawHandle, u32); 2],
}

impl RawTerminal {
    pub(crate) fn capture() -> io::Result<Self> {
        #[cfg(windows)]
        {
            use std::os::windows::io::AsRawHandle;
            use windows_sys::Win32::System::Console::GetConsoleMode;
            let mut console = [
                (io::stdin().as_raw_handle(), 0),
                (io::stdout().as_raw_handle(), 0),
            ];
            for (handle, mode) in &mut console {
                // The standard handles are borrowed for the process lifetime; mode is writable.
                if unsafe { GetConsoleMode(*handle, mode) } == 0 {
                    return Err(io::Error::last_os_error());
                }
            }
            Ok(Self { console })
        }
        #[cfg(not(windows))]
        {
            Ok(Self {
                restore_cooked: !crossterm::terminal::is_raw_mode_enabled()?,
            })
        }
    }
}
impl Drop for RawTerminal {
    fn drop(&mut self) {
        let _ = execute!(
            io::stdout(),
            DisableMouseCapture,
            LeaveAlternateScreen,
            Show
        );
        #[cfg(windows)]
        for &(handle, mode) in &self.console {
            // Reapply every caller-owned flag, including echo, mouse input and VT processing.
            unsafe { windows_sys::Win32::System::Console::SetConsoleMode(handle, mode) };
        }
        #[cfg(not(windows))]
        if self.restore_cooked {
            let _ = crossterm::terminal::disable_raw_mode();
        }
    }
}

pub fn run(
    workflow: Workflow,
    session: Option<&Path>,
    revision: Option<String>,
) -> Result<(), String> {
    if !io::stdin().is_terminal() || !io::stdout().is_terminal() {
        return Err(
            "The workbench requires an interactive terminal on stdin and stdout (use \
             ssh -t for a remote command)."
                .into(),
        );
    }
    let _guard = RawTerminal::capture().map_err(|e| e.to_string())?;
    enable_raw_mode().map_err(|e| e.to_string())?;
    let mut stdout = io::stdout();
    execute!(stdout, EnterAlternateScreen, EnableMouseCapture).map_err(|e| e.to_string())?;
    let mut terminal = Terminal::new(CrosstermBackend::new(stdout)).map_err(|e| e.to_string())?;
    let mut app = App::new(workflow, session);
    app.revision = revision;
    'workbench: loop {
        terminal
            .draw(|frame| draw::screen(frame, &mut app))
            .map_err(|e| e.to_string())?;
        loop {
            match event::read().map_err(|e| e.to_string())? {
                Event::Key(key)
                    if matches!(key.kind, KeyEventKind::Press | KeyEventKind::Repeat) =>
                {
                    if app.handle(key) {
                        break 'workbench;
                    }
                    break;
                }
                Event::Mouse(mouse) if mouse.kind != MouseEventKind::Moved => {
                    app.mouse(mouse);
                    break;
                }
                Event::Resize(_, _) => break,
                _ => {}
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests;
