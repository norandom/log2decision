//! Drawing the terminal browser's screen, and the escaping of source text that the
//! workbench shares.

use std::fmt::Write as _;

use ratatui::{
    Frame,
    style::{Color, Modifier, Style},
    text::{Line, Span},
    widgets::{Block, Borders, Paragraph, Wrap},
};

use super::{App, Mode, Panes};
use crate::flow::{CProducer, Counts, SearchKind};

mod dialog;
mod panes;

use dialog::{menu, pane};
use panes::{fields, results, timeline};

pub(super) use dialog::evidence_lines;

#[cfg(test)]
mod tests;

const ACCENT: Color = Color::Cyan;
const MUTED: Color = Color::DarkGray;
fn style(color: Color) -> Style {
    Style::default().fg(color)
}
fn block(title: &str, focus: bool) -> Block<'_> {
    Block::default()
        .borders(Borders::ALL)
        .title(format!(" {title} "))
        .border_style(style(if focus { ACCENT } else { MUTED }))
}

// Escape terminal commands and bidi overrides in source material, including titles and filenames.
pub(crate) fn safe(value: &str) -> String {
    let mut s = String::new();
    for ch in value.chars() {
        if l2d_core::terminal_text::is_invisible_or_control(ch) {
            s.extend(ch.escape_default());
        } else {
            s.push(ch);
        }
    }
    s
}

pub(crate) fn excerpt(value: &str, limit: usize) -> String {
    let end = value
        .char_indices()
        .nth(limit)
        .map_or(value.len(), |(i, _)| i);
    let mut s = safe(&value[..end]);
    if end < value.len() {
        s.push('…');
    }
    s
}

fn label(kind: &SearchKind) -> &'static str {
    match kind {
        SearchKind::Spl => "SPL",
        SearchKind::Literal => "literal",
        SearchKind::Glob => "glob",
        SearchKind::Regex => "regex",
    }
}

// Both report adapters project the saved diagnostic MarkSet ratio into A.
fn score_labels(source: CProducer) -> (&'static str, &'static str) {
    match source {
        CProducer::Fixture => ("Score", "Score"),
        CProducer::Unavailable | CProducer::PolicyInvestigateOrReview => {
            ("Diag.", "Diagnostic MarkSet")
        }
    }
}

fn scope(count: &Counts, known: bool) -> String {
    let originals = if count.originals == 1 {
        "original"
    } else {
        "originals"
    };
    if known {
        let occurrences = if count.occurrences == 1 {
            "occurrence"
        } else {
            "occurrences"
        };
        format!(
            "{} {originals} · {} {occurrences}",
            count.originals, count.occurrences
        )
    } else {
        format!("{} {originals} · occurrences unavailable", count.originals)
    }
}

pub(super) fn screen(frame: &mut Frame, app: &mut App) {
    if let Mode::Raw { browser, .. } = &mut app.mode {
        browser.draw(frame, &app.flow);
        return;
    }
    let area = frame.area();
    if area.width < 32 || area.height < 8 {
        app.fields_focused = false;
        app.panes = Panes::default();
        app.geometry = None;
        frame.render_widget(
            Paragraph::new("Triager · enlarge terminal to 32×8 or press q to exit.")
                .wrap(Wrap { trim: false }),
            area,
        );
        return;
    }
    let geometry = (area, app.sidebar, app.search_rows);
    if app.geometry != Some(geometry) {
        let Ok(panes) = Panes::solve(area, app.sidebar, app.search_rows) else {
            frame.render_widget("Unable to lay out terminal panes. Press q to exit.", area);
            return;
        };
        app.panes = panes;
        app.geometry = Some(geometry);
    }
    let p = app.panes;
    if p.fields.width == 0 || app.flow.view().is_final() {
        app.fields_focused = false;
    }
    let flow = &app.flow;
    let view = flow.view();
    let dataset = flow.dataset();
    frame.render_widget(
        Line::from(vec![
            Span::styled(
                " TRIAGER ",
                style(Color::Black).bg(ACCENT).add_modifier(Modifier::BOLD),
            ),
            Span::raw(format!(
                "  {}",
                excerpt(&dataset.title, usize::from(area.width))
            )),
        ]),
        p.header,
    );

    let local = app.local();
    let editing = matches!(app.mode, Mode::Search);
    let parent_filter = flow.root_search();
    let applied_search = match &view.step {
        Some(crate::flow::Step::Search(search)) => Some(search),
        _ => None,
    };
    let search_title = if view.is_final() {
        "Final work set · allocation"
    } else if editing {
        "Search in current view · Tab syntax · Enter apply · Esc keep draft"
    } else if applied_search.is_some() && local.draft.is_empty() {
        "Applied search · / narrow these results"
    } else {
        "Search in current view  /"
    };
    let search = if let Some(crate::flow::Step::Allocate(budget)) = &view.step {
        format!(
            "General {} · unfamiliar {} · audit {} · seed {}",
            budget.general, budget.unfamiliar, budget.audit, budget.seed
        )
    } else if editing || !local.draft.is_empty() {
        format!(
            "{}  {}{}",
            label(&super::search_kind(local.syntax)),
            safe(&local.draft),
            if editing { "▏" } else { "" }
        )
    } else if let Some(search) = applied_search {
        format!("{}  {}", label(&search.kind), safe(&search.query))
    } else {
        format!(
            "A  top {} by {}    B  {}  {}",
            flow.top_k(),
            score_labels(dataset.c_producer).1,
            label(&parent_filter.kind),
            safe(&parent_filter.query)
        )
    };
    let editor = Paragraph::new(search)
        .wrap(Wrap { trim: false })
        .block(block(search_title, editing));
    let scroll = if editing {
        editor
            .line_count(p.search.width)
            .saturating_sub(usize::from(p.search.height))
    } else {
        0
    };
    frame.render_widget(editor.scroll((scroll as u16, 0)), p.search);
    if p.time.height > 0 {
        timeline(frame, app, p.time);
    }
    if p.fields.width > 0 {
        fields(frame, app, p.fields);
    }
    results(frame, app, p.results);

    let parent = view.parent.map(|id| &flow.views()[id]).unwrap_or(view);
    let root = &flow.views()[0];
    let status = if app.notice.is_empty() {
        let mut text = format!(
            "#{} {}  ·  parent #{} {}/{} originals  ·  universe {}/{} originals",
            view.id,
            if view.is_final() {
                "final"
            } else {
                "candidate"
            },
            parent.id,
            view.counts.originals,
            parent.counts.originals,
            view.counts.originals,
            root.counts.originals
        );
        if dataset.occurrences_known {
            let _ = write!(
                text,
                " · parent {}/{} occ",
                view.counts.occurrences, parent.counts.occurrences
            );
        }
        if view.is_final() {
            let _ = write!(
                text,
                " · {} deferred",
                parent
                    .counts
                    .originals
                    .saturating_sub(view.counts.originals)
            );
        }
        text
    } else {
        safe(&app.notice)
    };
    let hints = if view.is_final() {
        "r raw logs   Enter evidence   b candidate   v branches   s save   ? keys   q quit"
    } else if area.width < 78 {
        "? keys   r raw logs   1 A−B   c coverage   Enter evidence   b back   q quit"
    } else {
        "? keys  / search  r raw logs  Enter evidence  h host  t hour  b back  v branches  f allocate  s save  q quit"
    };
    frame.render_widget(
        Paragraph::new(vec![Line::styled(status, style(ACCENT)), Line::raw(hints)]),
        p.status,
    );
    match &app.mode {
        Mode::Browse | Mode::Search | Mode::Raw { .. } => {}
        Mode::Menu(kind, selected) => menu(frame, app, *kind, *selected),
        Mode::Evidence { scroll, lines } => pane(
            frame,
            "Record evidence  ·  r raw logs  ·  ↑/↓ scroll  ·  Esc close",
            lines.clone(),
            *scroll,
        ),
        Mode::Help(scroll) => {
            let lines = [
                "1  A minus B       2  overlap       3  B minus A       4  neither",
                "c  C coverage      i  recommended   o  assessed pass   u  unknown",
                "h  host            t  UTC hour      /  search in current view",
                "Search in SPL, literal, glob or regex. Tab changes syntax. Enter applies.",
                "Try (rejected OR declined) score>=0.5 | sort - score | head 5 in SPL.",
                "Terms match whole tokens as in Splunk: fail* finds failed. Fields: user=bob.",
                "Pipe to search, where, regex, rex, head, tail, sort, dedup or fields.",
                "Up / Down or k / j select. PgUp / PgDn page. Home / End jump.",
                "Tab switches results / regions. Enter opens evidence or drills.",
                "r opens raw logs in current view order. Esc returns to the original selection.",
                "Esc or b goes back. v opens any retained branch.",
                "f allocates named pools. Edit slot counts, then Enter to confirm.",
                "s saves a receipt. S chooses another path. Ctrl+u clears input.",
                "[ / ] resize fields. - / + resize search. Drag borders with a mouse.",
                "Run the same command with --session PATH to reopen a receipt.",
                "q quits from the workbench. Esc closes help.",
            ];
            pane(
                frame,
                "Keyboard  ↑/↓ scroll · Esc close",
                lines.iter().map(|s| Line::raw(*s)).collect(),
                *scroll,
            );
        }
        Mode::Allocate(input) => {
            pane(
                frame,
                "Allocate final work set",
                vec![
                    Line::raw(format!(
                        "Source #{} · {}",
                        view.id,
                        scope(&view.counts, dataset.occurrences_known)
                    )),
                    Line::raw(
                        "New analyst allocation. Slots in order: general, unfamiliar, audit.",
                    ),
                    Line::styled(format!("{}▏", safe(input)), style(ACCENT)),
                    Line::raw(
                        "General selects C recommended by score. Unfamiliar reserves C unknown, including unavailable input. Audit samples C pass with seed 5. Shortfalls stay open.",
                    ),
                    Line::raw("Enter confirms one allocation. Ctrl+u clears. Esc cancels."),
                    Line::styled(safe(&app.notice), style(Color::Yellow)),
                ],
                0,
            );
        }
        Mode::SaveAs(input) => pane(
            frame,
            "Save receipt as",
            vec![
                Line::raw("Receipt path · Enter saves · Esc cancels"),
                Line::styled(format!("{}▏", safe(input)), style(ACCENT)),
                Line::styled(safe(&app.notice), style(Color::Yellow)),
            ],
            0,
        ),
    }
}
