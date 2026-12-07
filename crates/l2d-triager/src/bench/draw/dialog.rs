//! Drawing the status line with the work counters, and the dialogs: lists to choose
//! from and the evidence of a record.

use ratatui::{
    Frame,
    layout::Rect,
    style::{Modifier, Style},
    text::{Line, Span},
    widgets::{Clear, Paragraph},
};
use serde_json::Value;

use super::{ACCENT, MUTED, WARN, block, grouped, style};
use super::{excerpt, safe};
use crate::bench::Workbench;
use crate::bench::frame::Load;
use crate::bench::op::WORK;

fn work(activity: Option<&Value>) -> String {
    match activity {
        Some(activity) => {
            let get = |key: &str| activity[key].as_u64().unwrap_or(0);
            format!(
                "work: scans {} · unpacked {} · scored {} · encoded {} · genai {} · excerpt bytes {}",
                grouped(get(WORK[0])),
                grouped(get(WORK[1])),
                grouped(get(WORK[2])),
                grouped(get(WORK[3])),
                grouped(get(WORK[4])),
                grouped(get(WORK[5]))
            )
        }
        None => "work: w to read".into(),
    }
}

pub(super) fn status(frame: &mut Frame, bench: &Workbench, area: Rect) {
    let first = match &bench.pending {
        Some(pending) => Line::from(Span::styled(
            format!(
                "Running {} · {:.1} s · {} · {}",
                pending.op.label(),
                pending.started.elapsed().as_secs_f64(),
                if pending.cancel {
                    "cancel requested"
                } else {
                    "job"
                },
                // In an input Esc leaves it, and a cancel already asked for is not
                // offered there again.
                match (bench.mode.is_input(), pending.cancel) {
                    (true, false) => "Esc leaves the input, a second Esc cancels",
                    (true, true) => "Esc leaves the input",
                    (false, _) => "Esc cancels",
                }
            ),
            style(WARN),
        )),
        None if !bench.queue.is_empty() => Line::from(Span::styled("Working…", style(WARN))),
        None if !bench.notice.is_empty() => {
            Line::from(Span::styled(excerpt(&bench.notice, 600), style(WARN)))
        }
        None => Line::from(work(bench.activity.as_ref())),
    };
    let timing = format!(
        "layout {} µs · draw {} µs · call {}",
        bench.last_layout_us,
        bench.last_draw_us,
        bench
            .last_call_ms
            .map_or("–".into(), |ms| format!("{ms:.1} ms"))
    );
    let second = Line::from(vec![
        Span::styled(
            format!(
                "{} · {} · ",
                excerpt(&bench.snapshot, 20),
                excerpt(&bench.origin, 24)
            ),
            style(MUTED),
        ),
        Span::styled(timing, style(MUTED)),
        Span::styled(" · ? keys · q quit", style(MUTED)),
    ]);
    frame.render_widget(Paragraph::new(vec![first, second]), area);
}

pub(super) fn dialog_area(area: Rect, width: u16, height: u16) -> Rect {
    let width = width.min(area.width.saturating_sub(2)).max(10);
    let height = height.min(area.height.saturating_sub(2)).max(3);
    Rect::new(
        area.x + (area.width.saturating_sub(width)) / 2,
        area.y + (area.height.saturating_sub(height)) / 2,
        width,
        height,
    )
}

pub(super) fn list_dialog(
    frame: &mut Frame,
    area: Rect,
    title: &str,
    lines: &[String],
    selected: usize,
    hint: &str,
) {
    let height = (lines.len() as u16)
        .saturating_add(3)
        .min(area.height.saturating_sub(2));
    let dialog = dialog_area(area, 90, height);
    let visible = usize::from(dialog.height.saturating_sub(3)).max(1);
    let offset = selected / visible * visible;
    let mut shown: Vec<Line> = lines
        .iter()
        .enumerate()
        .skip(offset)
        .take(visible)
        .map(|(index, line)| {
            Line::from(Span::styled(
                line.clone(),
                if index == selected {
                    Style::default().add_modifier(Modifier::REVERSED)
                } else {
                    Style::default()
                },
            ))
        })
        .collect();
    if lines.is_empty() {
        shown.push(Line::from("nothing to choose"));
    }
    shown.push(Line::from(Span::styled(hint.to_string(), style(MUTED))));
    frame.render_widget(Clear, dialog);
    frame.render_widget(
        Paragraph::new(shown).block(block(safe(title), true)),
        dialog,
    );
}

pub(super) fn evidence_lines(
    record: &str,
    data: &Load<Value>,
    excerpt_load: &Load<Value>,
) -> Vec<Line<'static>> {
    let mut lines = vec![Line::from(Span::styled(
        safe(record),
        Style::default().add_modifier(Modifier::BOLD),
    ))];
    let evidence = match data {
        Load::Ready(evidence) => evidence,
        Load::Unavailable(why) => {
            lines.push(Line::from(safe(why)));
            return lines;
        }
        _ => {
            lines.push(Line::from("loading…"));
            return lines;
        }
    };
    let found = &evidence["record"];
    lines.push(Line::from(format!(
        "First locator  {}:{}",
        safe(found["locator"]["entry"].as_str().unwrap_or("?")),
        found["locator"]["line"]
    )));
    lines.push(Line::from(format!(
        "Occurrences    {}",
        found["occurrences"]
            .as_u64()
            .or_else(|| found["occurrence_list"]["listed"].as_u64())
            .map_or("?".into(), grouped)
    )));
    lines.push(Line::from(""));
    lines.push(Line::from(Span::styled(
        "Why it is here (memberships and producers)",
        style(ACCENT),
    )));
    for item in evidence["explanation"].as_array().into_iter().flatten() {
        let name = item["set"].as_str().unwrap_or("?");
        let name = if name == "handle" { "this view" } else { name };
        let mut text = format!(
            "  {:<10} {:<14} {}",
            excerpt(name, 10),
            item["state"].as_str().unwrap_or("?"),
            item["producer"]["kind"].as_str().unwrap_or("")
        );
        if let Some(score) = item["score"].as_f64() {
            text.push_str(&format!(" · score {score:.4}"));
        }
        if let (Some(rank), Some(among)) = (item["rank"].as_u64(), item["ranked_among"].as_u64()) {
            text.push_str(&format!(" · rank {} of {}", grouped(rank), grouped(among)));
        }
        if let Some(matched) = item["matched"].as_bool() {
            text.push_str(if matched {
                " · matched"
            } else {
                " · not matched"
            });
        }
        for key in ["reason", "route", "outcome", "distance"] {
            if let Some(value) = item.get(key).filter(|value| !value.is_null()) {
                let shown = value
                    .as_str()
                    .map_or_else(|| value.to_string(), str::to_string);
                text.push_str(&format!(" · {key} {}", excerpt(&shown, 80)));
            }
        }
        if let Some(allocation) = item.get("allocation").filter(|value| value.is_object()) {
            text.push_str(&format!(" · {}", excerpt(&allocation.to_string(), 160)));
        }
        lines.push(Line::from(text));
    }
    let list = &found["occurrence_list"];
    if let Some(rows) = list["rows"].as_array() {
        lines.push(Line::from(""));
        lines.push(Line::from(Span::styled(
            format!(
                "Occurrences ({} listed{})",
                list["listed"],
                if list["clipped"] == true {
                    ", clipped"
                } else {
                    ""
                }
            ),
            style(ACCENT),
        )));
        for row in rows.iter().take(25) {
            let in_view = match row["in_view"].as_bool() {
                Some(true) => "in view ",
                Some(false) => "elsewhere",
                None => "",
            };
            lines.push(Line::from(format!(
                "  {in_view} {}:{} {}",
                safe(row["entry"].as_str().unwrap_or("?")),
                row["line"],
                safe(row["time"].as_str().unwrap_or(""))
            )));
        }
    }
    lines.push(Line::from(""));
    match excerpt_load {
        Load::Ready(value) => {
            lines.push(Line::from(Span::styled(
                format!(
                    "Excerpt ({} of {} bytes{}; controls escaped)",
                    value["excerpt"]["bytes"],
                    value["excerpt"]["source_bytes"],
                    if value["excerpt"]["clipped"] == true {
                        ", clipped"
                    } else {
                        ""
                    }
                ),
                style(ACCENT),
            )));
            lines.push(Line::from(
                value["excerpt"]["text"]
                    .as_str()
                    .map_or(String::new(), safe),
            ));
        }
        Load::Loading => lines.push(Line::from("Reading the excerpt… Esc cancels")),
        Load::Unavailable(why) => lines.push(Line::from(format!("Excerpt: {}", safe(why)))),
        Load::Idle | Load::Cancelled => {
            let estimate = &evidence["excerpt_estimate"];
            lines.push(Line::from(Span::styled(
                format!(
                    "x reads the excerpt: {}",
                    estimate["requires"]
                        .as_str()
                        .unwrap_or("one read of the source")
                ),
                style(MUTED),
            )));
        }
    }
    lines
}
