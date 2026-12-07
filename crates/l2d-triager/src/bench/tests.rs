//! Tests of the workbench: UTC times of histogram buckets, line editing chords, the
//! start a recipe binds, and a reply that does not read.

use super::*;
use crossterm::event::{KeyCode, KeyEvent, KeyModifiers};

#[test]
fn utc_text_and_seconds_round_trip() {
    for text in [
        "1970-01-01T00:00:00Z",
        "2026-01-01T00:00:00Z",
        "2026-02-28T23:59:59Z",
        "2024-02-29T12:00:00Z",
        "2026-12-31T23:00:00Z",
    ] {
        let seconds = utc_seconds(text).unwrap();
        assert_eq!(utc_text(seconds), text);
    }
    assert_eq!(utc_seconds("2026-01-01T01:00:00Z"), Some(1_767_229_200));
    assert_eq!(utc_seconds("2026-01-01 01:00:00"), None);
}

#[test]
fn ctrl_h_deletes_and_other_chords_are_not_text() {
    let mut text = "2 1 1".to_string();
    let key = |code, modifiers| KeyEvent::new(code, modifiers);
    crate::ui::edit(&mut text, key(KeyCode::Char('h'), KeyModifiers::CONTROL));
    crate::ui::edit(&mut text, key(KeyCode::Char('x'), KeyModifiers::CONTROL));
    crate::ui::edit(&mut text, key(KeyCode::Char('f'), KeyModifiers::ALT));
    assert_eq!(text, "2 1 ");
    crate::ui::edit(&mut text, key(KeyCode::Backspace, KeyModifiers::NONE));
    crate::ui::edit(&mut text, key(KeyCode::Char('h'), KeyModifiers::NONE));
    crate::ui::edit(&mut text, key(KeyCode::Char('H'), KeyModifiers::SHIFT));
    assert_eq!(text, "2 1hH");
}

#[test]
fn a_recipe_start_names_its_sets_and_opens_at_the_last_view() {
    let bound = vec![
        ("S".to_string(), json!("snap-1")),
        ("A".to_string(), json!("set-a")),
        ("B".to_string(), json!("set-b")),
        ("D".to_string(), json!("view-d")),
        ("n".to_string(), json!(3)),
    ];
    let start = Start::from_bindings(&bound).unwrap();
    assert_eq!(start.snapshot, "snap-1");
    assert_eq!(
        start.named,
        [("a".into(), "set-a".into()), ("b".into(), "set-b".into())]
    );
    assert_eq!(start.views, [("D".to_string(), "view-d".to_string())]);
    assert_eq!(start.active.as_deref(), Some("view-d"));
    assert!(Start::from_bindings(&bound[1..2]).is_err());
}

/// A reply that does not read as JSON is a failed call, and what the status line shows
/// of it is the parse error, not an empty result; a reply that reads is taken as it is.
#[test]
fn a_reply_that_does_not_read_is_a_failed_call_that_states_why() {
    let unreadable = Reply {
        json: "{\"status\": \"ready\"".into(),
        is_error: false,
    };
    let (value, is_error) = read_reply("triager_inspect", &unreadable);
    assert!(is_error, "{value}");
    let shown = fault(&value);
    assert!(
        shown.starts_with(
            "runtime_failure: the reply to `triager_inspect` does not read as JSON: EOF"
        ),
        "{shown}"
    );
    let readable = Reply {
        json: r#"{"status":"ready","n":1}"#.into(),
        is_error: false,
    };
    assert_eq!(
        read_reply("triager_inspect", &readable),
        (json!({"status": "ready", "n": 1}), false)
    );
}
