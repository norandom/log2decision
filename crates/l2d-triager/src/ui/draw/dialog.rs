//! Drawing the dialogs of the terminal adapter: a pane of lines, the menus, and the
//! bounded evidence of a record.

use ratatui::{
    Frame,
    layout::Rect,
    style::Color,
    text::Line,
    widgets::{Clear, Paragraph, Wrap},
};

use super::super::{App, Menu, REGIONS};
use super::{ACCENT, block, excerpt, safe, scope, score_labels, style};
use crate::flow::Recommendation;

fn dialog_area(area: Rect) -> Rect {
    let width = area.width.saturating_sub(4).min(98);
    let height = area.height.saturating_sub(4).min(25);
    Rect::new(
        area.x + (area.width - width) / 2,
        area.y + (area.height - height) / 2,
        width,
        height,
    )
}

pub(super) fn pane(frame: &mut Frame, title: &str, lines: Vec<Line<'_>>, scroll: u16) {
    let area = dialog_area(frame.area());
    frame.render_widget(Clear, area);
    let body = Paragraph::new(lines)
        .block(block(title, true))
        .wrap(Wrap { trim: false });
    // For near-empty details, scrolling never moves all content off screen.
    let max = body
        .line_count(area.width)
        .saturating_sub(usize::from(area.height));
    frame.render_widget(
        body.scroll((scroll.min(u16::try_from(max).unwrap_or(u16::MAX)), 0)),
        area,
    );
}

pub(super) fn menu(frame: &mut Frame, app: &App, kind: Menu, selected: usize) {
    let area = dialog_area(frame.area());
    let n = usize::from(area.height.saturating_sub(4)).max(1);
    let start = selected / n * n;
    let view = app.flow.view();
    let total = app.menu_len(kind);
    let mut lines = vec![Line::raw(format!(
        "Up / Down · Enter drills · Esc closes    {}/{}",
        (selected + 1).min(total),
        total
    ))];
    let title = match kind {
        Menu::Hosts | Menu::Hours => {
            let facet = if kind == Menu::Hosts {
                &view.hosts
            } else {
                &view.hours
            };
            for (key, counts) in facet.iter().skip(start).take(n) {
                lines.push(Line::raw(format!(
                    "{}   {}",
                    safe(key.as_deref().unwrap_or("(missing)")),
                    scope(counts, true)
                )));
            }
            if kind == Menu::Hosts {
                "Choose host"
            } else {
                "Choose UTC hour"
            }
        }
        Menu::Branches => {
            for v in app.flow.views().iter().skip(start).take(n) {
                let parent = v
                    .parent
                    .map_or_else(|| "root".into(), |id| format!("from #{id}"));
                lines.push(Line::raw(format!(
                    "#{} · {} · {} · {} originals",
                    v.id,
                    safe(&v.title),
                    parent,
                    v.counts.originals
                )));
            }
            "Retained branches"
        }
        Menu::Coverage => {
            for (key, region, name) in REGIONS[4..].iter() {
                if let Some(count) = view.regions.get(region) {
                    lines.push(Line::raw(format!(
                        "{key}  {name}    {}",
                        scope(count, app.flow.dataset().occurrences_known)
                    )));
                }
            }
            "Prepared C coverage"
        }
    };
    if let Some(line) = lines.get_mut(1 + selected - start) {
        line.style = style(Color::Black).bg(ACCENT);
    }
    pane(frame, title, lines, 0);
}

// Inspect once on opening the record. A resize or a scroll only repaints this bounded projection.
pub(in crate::ui) fn evidence_lines(app: &App) -> Vec<Line<'static>> {
    const LOCATION_PREVIEW: usize = 24;
    let flow = &app.flow;
    let view = flow.view();
    let Some(member) = view.members.get(app.local().selected) else {
        return vec![];
    };
    let record = &flow.dataset().records[member.record];
    let (a, b, c) = flow.membership(member.record);
    let membership = match c {
        Recommendation::In => "recommended",
        Recommendation::Out => "pass",
        Recommendation::Unknown => "unknown",
    };
    let mut lines = vec![
        Line::styled(excerpt(&record.id, 1024), style(ACCENT)),
        Line::raw(format!(
            "{} {:.4}   A {}   B {}   C {}",
            score_labels(flow.dataset().c_producer).1,
            record.score,
            if a { "in" } else { "out" },
            if b { "in" } else { "out" },
            membership
        )),
        Line::raw(format!("Reason  {}", excerpt(&record.reason, 2048))),
        Line::raw(format!("Original  {}", excerpt(&record.text, 2048))),
    ];
    if let Some(pool) = &member.allocation {
        lines.push(Line::styled(
            format!("Allocated pool  {}", pool.label()),
            style(ACCENT),
        ));
    }
    if flow.dataset().occurrences_known {
        lines.push(Line::raw(format!(
            "Matching occurrences  {}",
            member.occurrences
        )));
        let mut locations = flow.locations(member.record);
        for e in locations.by_ref().take(LOCATION_PREVIEW) {
            lines.push(Line::raw(format!(
                "  {}  ·  {}  ×{}",
                excerpt(e.host.as_deref().unwrap_or("(missing host)"), 160),
                excerpt(e.time.as_deref().unwrap_or("(missing time)"), 64),
                e.count
            )));
        }
        if locations.next().is_some() {
            lines.push(Line::raw(
                "Showing the first 24 matching locations. The source retains the full list.",
            ));
        }
    } else {
        lines.push(Line::raw(
            "Occurrence counts and locations unavailable in this source.",
        ));
    }
    lines.push(Line::raw(format!(
        "Provenance  {}",
        excerpt(&flow.dataset().provenance, 2048)
    )));
    lines.push(Line::raw(format!(
        "Source revision  {}",
        excerpt(&flow.dataset().source_revision, 512)
    )));
    lines
}
