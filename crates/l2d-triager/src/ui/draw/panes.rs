//! Drawing the panes of the terminal adapter: the fields, the timeline and the results.

use std::fmt::Write as _;

use ratatui::{
    Frame,
    layout::{Constraint, Rect},
    style::Color,
    text::Line,
    widgets::{Paragraph, Row, Table, Wrap},
};

use super::super::{App, REGIONS};
use super::{ACCENT, MUTED, block, excerpt, scope, score_labels, style};
use crate::flow::{Recommendation, Region};

pub(super) fn fields(frame: &mut Frame, app: &App, area: Rect) {
    let view = app.flow.view();
    let mut lines = vec![Line::styled("  Membership       originals", style(MUTED))];
    for (i, &(key, region, name)) in REGIONS.iter().enumerate() {
        let n = view.regions.get(&region).map_or(0, |c| c.originals);
        let color = if app.fields_focused && app.region_index == i {
            Color::Yellow
        } else if region == Region::Unknown {
            Color::LightYellow
        } else {
            Color::Reset
        };
        let key = if view.is_final() { ' ' } else { key };
        lines.push(Line::styled(
            format!("{key}  {name:<16} {n:>5}"),
            style(color),
        ));
    }
    if app.flow.dataset().occurrences_known {
        let title = if view.is_final() {
            "   Hosts"
        } else {
            "h  Hosts"
        };
        lines.extend([Line::raw(""), Line::styled(title, style(ACCENT))]);
        for (host, count) in view
            .hosts
            .iter()
            .take(usize::from(area.height.saturating_sub(12)))
        {
            lines.push(Line::raw(format!(
                "   {} · {}",
                excerpt(host.as_deref().unwrap_or("(missing)"), 17),
                count.occurrences
            )));
        }
    }
    frame.render_widget(
        Paragraph::new(lines).block(block("Regions & fields", app.fields_focused)),
        area,
    );
}

pub(super) fn timeline(frame: &mut Frame, app: &App, area: Rect) {
    let view = app.flow.view();
    let max_cells = usize::from(area.width.saturating_sub(2)) / 16;
    let buckets = view.hours.iter().take(max_cells).collect::<Vec<_>>();
    let text = if !app.flow.dataset().occurrences_known {
        vec![Line::raw(
            "Occurrence timestamps unavailable in this source.",
        )]
    } else if buckets.is_empty() {
        vec![Line::raw("No matching occurrences.")]
    } else {
        let peak = buckets
            .iter()
            .map(|(_, c)| c.occurrences)
            .max()
            .unwrap_or(1)
            .max(1);
        let mut bars = String::new();
        let mut labels = String::new();
        for (hour, count) in buckets {
            let n = (u128::from(count.occurrences) * 7).div_ceil(u128::from(peak)) as usize;
            let _ = write!(
                bars,
                "{:<16}",
                format!("{} {}", "▮".repeat(n), count.occurrences)
            );
            let shown = hour.as_deref().unwrap_or("missing");
            let hour = shown.strip_suffix(":00Z").unwrap_or(shown);
            let _ = write!(labels, "{:<16}", excerpt(hour, 14));
        }
        vec![Line::styled(bars, style(ACCENT)), Line::raw(labels)]
    };
    let title = if app.flow.dataset().occurrences_known {
        let key = if view.is_final() { "" } else { "  t" };
        format!(
            "UTC hour · occurrences{key} · showing {} of {} buckets",
            max_cells.min(view.hours.len()),
            view.hours.len()
        )
    } else {
        "UTC hour · occurrences unavailable".into()
    };
    frame.render_widget(Paragraph::new(text).block(block(&title, false)), area);
}

pub(super) fn results(frame: &mut Frame, app: &App, area: Rect) {
    let flow = &app.flow;
    let view = flow.view();
    let n = view.members.len();
    let page = usize::from(area.height.saturating_sub(3)).max(1);
    let selected = app.local().selected;
    let start = selected / page * page;
    let title = format!(
        "{} · {}",
        scope(&view.counts, flow.dataset().occurrences_known),
        excerpt(&view.title, usize::from(area.width))
    );
    let edge = block(&title, !app.fields_focused);
    if n == 0 {
        frame.render_widget(
            Paragraph::new("No matching originals. Press b to revisit the parent.")
                .wrap(Wrap { trim: false })
                .block(edge),
            area,
        );
        return;
    }
    let compact = area.width < 72;
    let id_width = if compact { 5 } else { 13 };
    let mut widths = vec![
        Constraint::Fill(1),
        Constraint::Length(id_width),
        Constraint::Length(5),
        Constraint::Length(4),
    ];
    let mut headings = vec![
        "Raw log (_raw)",
        if compact { "ID" } else { "Original ID" },
        score_labels(flow.dataset().c_producer).0,
        "AB C",
    ];
    let show_counts = !compact && flow.dataset().occurrences_known && !view.is_final();
    if view.is_final() {
        headings.push("Pool");
        widths.push(Constraint::Length(12));
    } else if show_counts {
        headings.push("Occ.");
        let digits = view.counts.occurrences.to_string().len() as u16;
        widths.push(Constraint::Length(digits.max(4)));
    }
    let rows = view
        .members
        .iter()
        .skip(start)
        .take(page)
        .enumerate()
        .map(|(i, member)| {
            let record = &flow.dataset().records[member.record];
            let (a, b, c) = flow.membership(member.record);
            let membership = format!(
                "{}{} {}",
                if a { 'A' } else { '-' },
                if b { 'B' } else { '-' },
                match c {
                    Recommendation::In => '+',
                    Recommendation::Out => '-',
                    Recommendation::Unknown => '?',
                }
            );
            let mut cells = vec![
                excerpt(&record.text, usize::from(area.width)),
                excerpt(&record.id, usize::from(id_width - 1)),
                format!("{:.3}", record.score),
                membership,
            ];
            if let Some(pool) = member.allocation {
                cells.push(format!("[{}]", pool.label()));
            } else if show_counts {
                cells.push(member.occurrences.to_string());
            }
            let row = Row::new(cells);
            if start + i == selected {
                row.style(style(Color::Black).bg(Color::Cyan))
            } else {
                row
            }
        });
    let table = Table::new(rows, widths)
        .header(Row::new(headings).style(style(MUTED)))
        .block(edge)
        .column_spacing(1);
    frame.render_widget(table, area);
}
