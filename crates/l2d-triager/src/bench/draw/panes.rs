//! Drawing the panes of the workbench: the search bar, the timeline, the sidebar of
//! regions and fields, and the results.

use ratatui::{
    Frame,
    layout::{Constraint, Rect},
    style::{Modifier, Style},
    text::{Line, Span},
    widgets::{Paragraph, Row as TableRow, Table, Wrap},
};

use super::{ACCENT, CANCELLED, MUTED, WARN, block, grouped, plural, style};
use super::{excerpt, safe};
use crate::bench::Workbench;
use crate::bench::frame::Load;
use crate::bench::op::{Focus, Mode, SYNTAXES};
use crate::bench::start::Kind;

pub(super) fn search(frame: &mut Frame, bench: &Workbench, area: Rect) {
    let f = bench.frame();
    let editing = matches!(bench.mode, Mode::Search);
    let title = if editing {
        format!(
            "Search [{}] · Tab syntax · Enter runs · Esc leaves",
            SYNTAXES[f.syntax]
        )
    } else {
        format!("Search [{}]", SYNTAXES[f.syntax])
    };
    let text = if editing {
        Line::from(format!("{}▏", safe(&f.draft)))
    } else if f.draft.is_empty() {
        Line::from(Span::styled(
            "/ searches the originals of this view (a filter selection, then the overlap)",
            style(MUTED),
        ))
    } else {
        Line::from(safe(&f.draft))
    };
    frame.render_widget(
        Paragraph::new(text)
            .wrap(Wrap { trim: false })
            .block(block(title, editing)),
        area,
    );
}

pub(super) fn timeline(frame: &mut Frame, bench: &Workbench, area: Rect) {
    let inner_width = usize::from(area.width.saturating_sub(2)).max(1);
    let (title, lines) = match &bench.frame().histogram {
        Load::Ready(h) if !h.buckets.is_empty() => {
            let first = h.buckets[0].start_seconds;
            let last = h.buckets[h.buckets.len() - 1].start_seconds;
            let slots = ((last - first) / h.bucket_seconds.max(1) + 1).max(1) as usize;
            let width = inner_width.min(slots).max(1);
            let mut columns = vec![0u64; width];
            for bucket in &h.buckets {
                let slot = ((bucket.start_seconds - first) / h.bucket_seconds.max(1)) as usize;
                columns[(slot * width / slots).min(width - 1)] += bucket.occurrences;
            }
            let peak = columns.iter().copied().max().unwrap_or(1).max(1);
            const BARS: [char; 8] = ['▁', '▂', '▃', '▄', '▅', '▆', '▇', '█'];
            let bars: String = columns
                .iter()
                .map(|count| {
                    if *count == 0 {
                        ' '
                    } else {
                        BARS[((count * 7) / peak) as usize]
                    }
                })
                .collect();
            let end = super::utc_text(last + h.bucket_seconds);
            (
                format!(
                    "Time {} · {} s buckets · {} occ. with time · missing {} · invalid {}",
                    h.timezone,
                    h.bucket_seconds,
                    grouped(h.with_time.1),
                    grouped(h.missing.1),
                    grouped(h.invalid.1)
                ),
                vec![
                    Line::from(Span::styled(bars, style(ACCENT))),
                    Line::from(Span::styled(
                        format!("{} … {end} · t drills a bucket", h.buckets[0].start),
                        style(MUTED),
                    )),
                ],
            )
        }
        Load::Ready(h) => (
            format!("Time {} · no bucket in this view", h.timezone),
            vec![Line::from(format!(
                "missing {} · invalid {} occurrences",
                grouped(h.missing.1),
                grouped(h.invalid.1)
            ))],
        ),
        Load::Unavailable(why) => ("Time".into(), vec![Line::from(safe(why))]),
        Load::Cancelled => ("Time".into(), vec![Line::from(CANCELLED)]),
        Load::Loading | Load::Idle => ("Time".into(), vec![Line::from("loading…")]),
    };
    frame.render_widget(
        Paragraph::new(lines)
            .wrap(Wrap { trim: true })
            .block(block(title, false)),
        area,
    );
}

pub(super) fn sidebar(frame: &mut Frame, bench: &Workbench, area: Rect) {
    let f = bench.frame();
    let mut lines: Vec<Line> = Vec::new();
    let mut focus_line = 0usize;
    let names: Vec<&str> = bench
        .named
        .iter()
        .take(super::REGION_SETS)
        .map(|(name, _)| name.as_str())
        .collect();
    lines.push(Line::from(Span::styled(
        format!("Regions of {} · orig. · occ.", names.join(" ")),
        style(MUTED),
    )));
    match &f.regions {
        Load::Ready((known, unknown)) => {
            for (index, region) in known.iter().chain(unknown).enumerate() {
                let marks: String = region
                    .states
                    .iter()
                    .map(|(set, state)| {
                        let mark = match state.as_str() {
                            "in" => '+',
                            "out" => '-',
                            _ => '?',
                        };
                        format!("{}{mark} ", excerpt(&bench.named[*set].0, 6))
                    })
                    .collect();
                let selected = bench.focus == Focus::Regions && index == bench.region_index;
                if selected {
                    focus_line = lines.len();
                }
                let text = format!(
                    "{marks:<12}{:>9} {:>9}",
                    grouped(region.originals),
                    grouped(region.occurrences)
                );
                lines.push(Line::from(Span::styled(
                    text,
                    if selected {
                        Style::default().add_modifier(Modifier::REVERSED)
                    } else if index >= known.len() {
                        style(WARN)
                    } else {
                        Style::default()
                    },
                )));
            }
        }
        Load::Unavailable(why) => lines.push(Line::from(safe(why))),
        Load::Cancelled => lines.push(Line::from(CANCELLED)),
        Load::Idle if bench.named.is_empty() => {
            lines.push(Line::from("no named sets in this hunt"))
        }
        _ => lines.push(Line::from("loading…")),
    }
    lines.push(Line::from(""));
    lines.push(Line::from(Span::styled(
        "Fields · values · with value",
        style(MUTED),
    )));
    match &f.fields {
        Load::Ready(fields) => {
            for (index, field) in fields.iter().enumerate() {
                let selected = bench.focus == Focus::Fields && index == bench.field_index;
                if selected {
                    focus_line = lines.len();
                }
                let exact = if field.exact { "" } else { "+" };
                let text = format!(
                    "{:<12}{:>7}{exact} {:>9}{}",
                    excerpt(&field.name, 12),
                    grouped(field.distinct),
                    grouped(field.with_value.1),
                    if field.missing.1 > 0 {
                        format!(" ({} missing)", grouped(field.missing.1))
                    } else {
                        String::new()
                    }
                );
                lines.push(Line::from(Span::styled(
                    text,
                    if selected {
                        Style::default().add_modifier(Modifier::REVERSED)
                    } else {
                        Style::default()
                    },
                )));
            }
        }
        Load::Unavailable(why) => lines.push(Line::from(safe(why))),
        Load::Cancelled => lines.push(Line::from(CANCELLED)),
        _ => lines.push(Line::from("loading…")),
    }
    let visible = usize::from(area.height.saturating_sub(2)).max(1);
    let scroll = focus_line.saturating_sub(visible.saturating_sub(1));
    let focused = matches!(bench.focus, Focus::Regions | Focus::Fields);
    frame.render_widget(
        Paragraph::new(lines)
            .scroll((scroll.min(usize::from(u16::MAX)) as u16, 0))
            .block(block("Regions & fields · Tab".into(), focused)),
        area,
    );
}

pub(super) fn results(frame: &mut Frame, bench: &Workbench, area: Rect) {
    let f = bench.frame();
    let focused = bench.focus == Focus::Results && matches!(bench.mode, Mode::Browse);
    let page = match &f.page {
        Load::Ready(page) => page,
        Load::Unavailable(why) => {
            frame.render_widget(
                Paragraph::new(safe(why))
                    .wrap(Wrap { trim: false })
                    .block(block("Results".into(), focused)),
                area,
            );
            return;
        }
        Load::Cancelled => {
            frame.render_widget(
                Paragraph::new(CANCELLED).block(block("Results".into(), focused)),
                area,
            );
            return;
        }
        _ => {
            frame.render_widget(
                Paragraph::new("loading…").block(block("Results".into(), focused)),
                area,
            );
            return;
        }
    };
    let first = page.index * super::PAGE_ROWS as usize;
    let title = if page.rows.is_empty() {
        "Results · no original in this view".to_string()
    } else {
        format!(
            "Results {}–{} of {} · {}",
            grouped(first as u64 + 1),
            grouped((first + page.rows.len()) as u64),
            plural(page.total.0, "original", "originals"),
            plural(page.total.1, "occurrence", "occurrences")
        )
    };
    let visible = usize::from(area.height.saturating_sub(3)).max(1);
    let offset = f.selected / visible * visible;
    let named: Vec<String> = bench
        .named
        .iter()
        .map(|(name, _)| excerpt(name, 3))
        .collect();
    let final_view = f.kind == Kind::Final;
    let mut header_cells = vec!["Record".to_string(), "Locator".into(), "Occ.".into()];
    header_cells.extend(named.iter().cloned());
    if final_view {
        header_cells.push("Slot (* outside)".into());
    }
    let rows: Vec<TableRow> = page
        .rows
        .iter()
        .enumerate()
        .skip(offset)
        .take(visible)
        .map(|(index, row)| {
            let mut cells = vec![
                row.id.clone(),
                row.locator.clone(),
                grouped(row.occurrences),
            ];
            cells.extend(row.states.iter().map(char::to_string));
            if final_view {
                cells.push(row.allocation.clone().unwrap_or_default());
            }
            let style = if index == f.selected && focused {
                Style::default().add_modifier(Modifier::REVERSED)
            } else if index == f.selected {
                Style::default().add_modifier(Modifier::UNDERLINED)
            } else {
                Style::default()
            };
            TableRow::new(cells).style(style)
        })
        .collect();
    let mut widths = vec![
        Constraint::Length(18),
        Constraint::Min(6),
        Constraint::Length(6),
    ];
    widths.extend(named.iter().map(|_| Constraint::Length(3)));
    if final_view {
        widths.push(Constraint::Length(16));
    }
    frame.render_widget(
        Table::new(rows, widths)
            .header(TableRow::new(header_cells).style(style(MUTED)))
            .block(block(title, focused)),
        area,
    );
}
