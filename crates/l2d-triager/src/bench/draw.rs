//! Drawing the workbench: every pane reads what earlier calls returned and nothing
//! else, so drawing makes no call.

use std::time::Instant;

use ratatui::{
    Frame,
    layout::Rect,
    style::{Color, Modifier, Style},
    text::{Line, Span},
    widgets::{Block, Borders, Clear, Paragraph, Wrap},
};

use super::Workbench;
use super::op::{Focus, Mode};
use crate::ui::layout::Panes;

pub(super) use crate::ui::draw::{excerpt, safe};

mod dialog;
mod panes;

use super::{PAGE_ROWS, REGION_SETS, utc_text};
use dialog::{dialog_area, evidence_lines, list_dialog, status};
use panes::{results, search, sidebar, timeline};

/// What a pane whose job the analyst cancelled shows.
const CANCELLED: &str = "cancelled · r loads it";

/// The columns the results pane keeps beside the fields pane.
const MIN_RESULTS: u16 = 58;

const ACCENT: Color = Color::Cyan;
const MUTED: Color = Color::DarkGray;
const WARN: Color = Color::Yellow;

fn style(color: Color) -> Style {
    Style::default().fg(color)
}

fn block(title: String, focus: bool) -> Block<'static> {
    Block::default()
        .borders(Borders::ALL)
        .title(format!(" {title} "))
        .border_style(style(if focus { ACCENT } else { MUTED }))
}

/// `1,234,567`.
fn grouped(value: u64) -> String {
    let digits = value.to_string();
    let mut out = String::with_capacity(digits.len() + digits.len() / 3);
    for (index, digit) in digits.chars().enumerate() {
        if index > 0 && (digits.len() - index).is_multiple_of(3) {
            out.push(',');
        }
        out.push(digit);
    }
    out
}

fn share(part: u64, whole: u64) -> String {
    if whole == 0 {
        "share undefined".into()
    } else {
        format!("{:.1}%", part as f64 * 100.0 / whole as f64)
    }
}

fn plural(count: u64, one: &str, many: &str) -> String {
    format!("{} {}", grouped(count), if count == 1 { one } else { many })
}

pub(super) fn screen(frame: &mut Frame, bench: &mut Workbench) {
    let area = frame.area();
    if area.width < 32 || area.height < 8 {
        bench.panes = Panes::default();
        bench.geometry = None;
        frame.render_widget(
            Paragraph::new("Triager · enlarge the terminal to 32×8 or press q to exit.")
                .wrap(Wrap { trim: false }),
            area,
        );
        return;
    }
    // The results keep room for a record handle, its counts and membership columns: a
    // fields pane wider than that leaves is drawn narrower, and the analyst's width
    // comes back when the terminal is wide again.
    let width = bench
        .sidebar
        .min(area.width.saturating_sub(MIN_RESULTS))
        .max(20);
    let geometry = (area, width, bench.search_rows);
    if bench.geometry != Some(geometry) {
        let started = Instant::now();
        let Ok(panes) = Panes::solve(area, width, bench.search_rows) else {
            frame.render_widget("Unable to lay out the panes. Press q to exit.", area);
            return;
        };
        bench.last_layout_us = started.elapsed().as_micros() as u64;
        bench.solved_us = Some(bench.last_layout_us);
        bench.panes = panes;
        bench.geometry = Some(geometry);
        if panes.fields.width == 0 && bench.focus != Focus::Results {
            bench.focus = Focus::Results;
        }
    }
    let p = bench.panes;
    header(frame, bench, p.header);
    search(frame, bench, p.search);
    if p.time.height > 0 {
        timeline(frame, bench, p.time);
    }
    if p.fields.width > 0 {
        sidebar(frame, bench, p.fields);
    }
    results(frame, bench, p.results);
    status(frame, bench, p.status);
    match &bench.mode {
        Mode::Menu {
            title,
            items,
            selected,
        } => {
            let lines: Vec<String> = items.iter().map(|item| item.label.clone()).collect();
            list_dialog(
                frame,
                area,
                title,
                &lines,
                *selected,
                "Enter opens · Esc closes",
            );
        }
        Mode::Evidence {
            record,
            data,
            excerpt,
            scroll,
        } => {
            let lines = evidence_lines(record, data, excerpt);
            let dialog = dialog_area(area, 100, area.height.saturating_sub(2));
            frame.render_widget(Clear, dialog);
            frame.render_widget(
                Paragraph::new(lines)
                    .wrap(Wrap { trim: false })
                    .scroll((*scroll, 0))
                    .block(block(
                        format!("Evidence {} · x excerpt · Esc back", safe(record)),
                        true,
                    )),
                dialog,
            );
        }
        Mode::Allocate(input) => {
            let dialog = dialog_area(area, 72, 7);
            frame.render_widget(Clear, dialog);
            let c = if bench.named.iter().any(|(name, _)| name == "c") {
                "general from view ∩ c by score, unfamiliar from c not evaluated, audit from \
                 view − c by the policy's seeded key"
            } else {
                "general from the view by score (unfamiliar and audit need a set named c)"
            };
            frame.render_widget(
                Paragraph::new(vec![
                    Line::from(format!("Slots: general unfamiliar audit [seed]: {input}▏")),
                    Line::from(Span::styled(c, style(MUTED))),
                    Line::from(Span::styled(
                        "Enter allocates once · Esc leaves",
                        style(MUTED),
                    )),
                ])
                .wrap(Wrap { trim: false })
                .block(block("Allocate final work set".into(), true)),
                dialog,
            );
        }
        Mode::Help(scroll) => {
            let dialog = dialog_area(area, 84, area.height.saturating_sub(2));
            frame.render_widget(Clear, dialog);
            frame.render_widget(
                Paragraph::new(HELP.lines().map(Line::from).collect::<Vec<_>>())
                    .scroll((*scroll, 0))
                    .wrap(Wrap { trim: false })
                    .block(block("Keys · any other key closes".into(), true)),
                dialog,
            );
        }
        Mode::Browse | Mode::Search => {}
    }
}

const HELP: &str = "\
/            search inside this view (Tab: glob, literal, regex; Enter runs)
1 2 3 4      a in·b out, a and b, b in·a out, neither (the first two named sets)
i o u        c in, c out, c not evaluated (the third named set)
Tab          focus results, regions, fields; Enter drills the selected region or field
Enter        evidence of the selected original; x in the evidence reads its excerpt
t            time buckets of the histogram; Enter drills one
v            every view of this session; b, Backspace or Esc goes back to the parent
f            allocate the final work set once; s saves a receipt of the view
w            refresh the work counters (archive scans, rows scored, encoded, GenAI)
r            load again what was cancelled or refused in this view
[ ]          narrow or widen the fields pane; - + shrink or grow the search pane
Mouse        drag a pane edge, click a row, scroll the results
Esc          leaves a search or budget input; otherwise cancels a running job
             first (nothing it did is committed), then closes or goes back
q            quit (the terminal is restored)

Counts are distinct originals and occurrences; a share names its parent.
Drawing, resizing and paging make no new archive read, scoring or model call.";

fn breadcrumb(bench: &Workbench) -> String {
    let mut titles = Vec::new();
    let mut at = Some(bench.active);
    while let Some(index) = at {
        titles.push(excerpt(&bench.frames[index].title, 28));
        at = bench.frames[index].parent;
        if titles.len() > 6 {
            titles.push("…".into());
            break;
        }
    }
    titles.reverse();
    titles.join(" > ")
}

fn header(frame: &mut Frame, bench: &Workbench, area: Rect) {
    let f = bench.frame();
    let counts = match (f.reduction, f.members) {
        (Some(r), _) => {
            let mut text = format!(
                "{}/{} originals {} · {}/{} occurrences",
                grouped(r.originals.0),
                grouped(r.originals.1),
                share(r.originals.0, r.originals.1),
                grouped(r.occurrences.0),
                grouped(r.occurrences.1)
            );
            if r.unknown > 0 {
                text.push_str(&format!(" · {} unknown", grouped(r.unknown)));
            }
            if let Some(matching) = f.matching {
                text.push_str(&format!(" · {} matching occ.", grouped(matching)));
            }
            text
        }
        (None, Some((originals, occurrences))) => format!(
            "{} · {}",
            plural(originals, "original", "originals"),
            plural(occurrences, "occurrence", "occurrences")
        ),
        (None, None) => "counting…".into(),
    };
    // The counts first: a narrow terminal clips the path, not the denominators.
    let line = Line::from(vec![
        Span::styled("Triager ", style(ACCENT).add_modifier(Modifier::BOLD)),
        Span::styled(format!("{counts}  "), style(MUTED)),
        Span::raw(breadcrumb(bench)),
    ]);
    frame.render_widget(Paragraph::new(line), area);
}
