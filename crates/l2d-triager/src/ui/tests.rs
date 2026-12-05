//! Tests of the terminal adapter: keyboard and raw navigation, allocation, report
//! forms, record previews, and what stays local to a view.

use super::*;
use crate::flow::Search;
use ratatui::backend::TestBackend;

fn demo() -> App {
    let flow = Workflow::new(
        crate::input::demo(),
        8,
        Search {
            kind: SearchKind::Glob,
            query: "*login*".into(),
        },
    )
    .unwrap();
    App::new(flow, None)
}

fn press(app: &mut App, code: KeyCode) {
    assert!(!app.handle(KeyEvent::new(code, KeyModifiers::NONE)));
}

fn snapshot(app: &mut App, width: u16, height: u16) -> String {
    let mut term = Terminal::new(TestBackend::new(width, height)).unwrap();
    term.draw(|f| draw::screen(f, app)).unwrap();
    let buf = term.backend().buffer();
    (0..height)
        .map(|y| (0..width).map(|x| buf[(x, y)].symbol()).collect::<String>())
        .collect::<Vec<_>>()
        .join("\n")
}

#[test]
fn keyboard_walkthrough_keeps_parent_denominators_and_scopes_evidence() {
    let mut app = demo();
    press(&mut app, KeyCode::Char('1'));
    let d = snapshot(&mut app, 120, 32);
    assert!(d.contains("6 originals · 11 occurrences"));
    assert!(d.contains("6/12 originals"));
    press(&mut app, KeyCode::Char('i'));
    let c = snapshot(&mut app, 120, 32);
    assert!(c.contains("3/6 originals") && c.contains("3/12 originals"));
    press(&mut app, KeyCode::Char('h'));
    let host_index = app
        .flow
        .view()
        .hosts
        .keys()
        .position(|k| k.as_deref() == Some("edge-01"))
        .unwrap();
    for _ in 0..host_index {
        press(&mut app, KeyCode::Down);
    }
    press(&mut app, KeyCode::Enter);
    press(&mut app, KeyCode::Enter);
    let evidence = snapshot(&mut app, 120, 32);
    assert!(evidence.contains("Matching occurrences  2"));
    assert!(evidence.contains("edge-01") && !evidence.contains("idp-01"));
    press(&mut app, KeyCode::Esc);
    press(&mut app, KeyCode::Char('b'));
    press(&mut app, KeyCode::Char('b'));
    press(&mut app, KeyCode::Char('u'));
    press(&mut app, KeyCode::Enter);
    let abstention = snapshot(&mut app, 120, 32);
    assert!(abstention.contains("R08") && abstention.contains("abstained"));
}

#[test]
fn raw_navigation_restores_record_selection_evidence_scroll_and_receipt() {
    let mut app = demo();
    press(&mut app, KeyCode::Char('1'));
    press(&mut app, KeyCode::Down);
    let original_receipt = serde_json::to_value(app.flow.receipt()).unwrap();

    press(&mut app, KeyCode::Enter);
    press(&mut app, KeyCode::Down);
    press(&mut app, KeyCode::Char('r'));
    assert!(snapshot(&mut app, 80, 24).contains("Original 2 of 6"));
    press(&mut app, KeyCode::Down);
    assert!(snapshot(&mut app, 80, 24).contains("Original 3 of 6"));
    press(&mut app, KeyCode::Esc);
    let Mode::Evidence { scroll, lines } = &app.mode else {
        panic!("raw browser should return to the evidence that opened it");
    };
    assert_eq!(*scroll, 1);
    assert_eq!(lines[0].to_string(), "R04");
    press(&mut app, KeyCode::Esc);
    press(&mut app, KeyCode::Char('r'));
    press(&mut app, KeyCode::End);
    press(&mut app, KeyCode::Char('b'));
    assert!(matches!(app.mode, Mode::Browse));
    assert_eq!(app.local().selected, 1);
    assert_eq!(
        serde_json::to_value(app.flow.receipt()).unwrap(),
        original_receipt
    );
}

#[test]
fn a_second_allocation_keeps_the_final_work_set_and_pool_attribution() {
    let mut app = demo();
    for key in [KeyCode::Char('1'), KeyCode::Char('f'), KeyCode::Enter] {
        press(&mut app, key);
    }
    let original = serde_json::to_value(app.flow.receipt()).unwrap();
    assert!(
        app.flow
            .view()
            .members
            .iter()
            .all(|m| m.allocation.is_some())
    );
    let screen = snapshot(&mut app, 120, 32);
    assert!(screen.contains("b candidate") && !screen.contains("f allocate"));
    for key in ['f', 'f', '1', '/', 'h', 't', 'c'] {
        press(&mut app, KeyCode::Char(key));
        assert!(matches!(app.mode, Mode::Browse));
        assert!(app.notice.contains("Already allocated"));
    }
    press(&mut app, KeyCode::Enter);
    assert!(snapshot(&mut app, 120, 32).contains("Allocated pool"));
    assert_eq!(original, serde_json::to_value(app.flow.receipt()).unwrap());
    press(&mut app, KeyCode::Esc);
    press(&mut app, KeyCode::Char('b'));
    press(&mut app, KeyCode::Char('f'));
    assert!(matches!(app.mode, Mode::Allocate(_)));
}

#[test]
fn report_forms_label_the_diagnostic_markset_even_when_the_source_title_is_clipped() {
    use crate::flow::{CProducer, Recommendation};
    for producer in [CProducer::Unavailable, CProducer::PolicyInvestigateOrReview] {
        let mut data = crate::input::demo();
        data.c_producer = producer;
        data.title = "long source name ".repeat(12);
        for record in &mut data.records {
            record.recommendation = Recommendation::Unknown;
        }
        let flow = Workflow::new(
            data,
            8,
            Search {
                kind: SearchKind::Glob,
                query: "*login*".into(),
            },
        )
        .unwrap();
        let mut app = App::new(flow, None);
        assert!(snapshot(&mut app, 62, 18).contains("Diag."));
        press(&mut app, KeyCode::Enter);
        let evidence = snapshot(&mut app, 62, 18);
        assert!(evidence.contains("Diagnostic MarkSet") && evidence.contains("C unknown"));
    }
}

#[test]
fn record_preview_bounds_untrusted_text_and_location_projection() {
    let mut data = crate::input::demo();
    let item = &mut data.records[0];
    let location = item.occurrences[0].clone();
    item.text = "\u{1b}[31m".repeat(3000);
    item.occurrences = vec![location; 100];
    let flow = Workflow::new(
        data,
        8,
        Search {
            kind: SearchKind::Glob,
            query: "*login*".into(),
        },
    )
    .unwrap();
    let mut app = App::new(flow, None);
    let idx = app
        .flow
        .view()
        .members
        .iter()
        .position(|m| m.record == 0)
        .unwrap();
    app.local_mut().selected = idx;
    press(&mut app, KeyCode::Enter);
    let Mode::Evidence { lines, .. } = &app.mode else {
        panic!("expected evidence")
    };
    let preview = lines
        .iter()
        .map(ToString::to_string)
        .collect::<Vec<_>>()
        .join("\n");
    assert!(preview.contains("first 24 matching locations"));
    assert!(preview.contains("\\u{1b}") && !preview.contains('\u{1b}'));
    assert!(preview.len() < 12_000);
    assert!(lines.len() < 36);
}

#[test]
fn search_drafts_selection_and_resizes_are_local_to_their_view() {
    let mut app = demo();
    press(&mut app, KeyCode::Char('1'));
    press(&mut app, KeyCode::Down);
    press(&mut app, KeyCode::Char('/'));
    for c in "no matching fixture".chars() {
        press(&mut app, KeyCode::Char(c));
    }
    press(&mut app, KeyCode::Esc);
    let id = app.flow.view().id;
    let views = app.flow.views().len();
    snapshot(&mut app, 120, 32);
    let previous = app.panes;
    press(&mut app, KeyCode::Char(']'));
    press(&mut app, KeyCode::Char('+'));
    snapshot(&mut app, 120, 32);
    assert!(
        app.panes.fields.width > previous.fields.width
            && app.panes.search.height > previous.search.height
    );
    assert_eq!(app.panes.fields.right(), app.panes.results.x);
    assert_eq!(app.flow.views().len(), views);
    press(&mut app, KeyCode::Char('/'));
    press(&mut app, KeyCode::Enter);
    let empty = snapshot(&mut app, 80, 24);
    assert!(empty.contains("No matching originals"));
    press(&mut app, KeyCode::Char('r'));
    assert!(matches!(app.mode, Mode::Browse));
    assert_eq!(app.notice, "No originals in this view.");
    press(&mut app, KeyCode::Char('b'));
    let narrow = snapshot(&mut app, 62, 18);
    assert!(narrow.contains("no matching fixture"));
    assert_eq!(app.flow.view().id, id);
    assert_eq!(app.local().selected, 1);
    assert_eq!(app.panes.fields.width, 0);
}
