//! Check command output formatting, streamed
//! JSON and error envelopes.

use super::*;
use std::path::PathBuf;

#[test]
fn error_line_stays_on_one_line() {
    let error = L2dError::Runtime {
        detail: "database error:\n  disk full\r\n".into(),
    };
    assert_eq!(
        error_line(&error),
        "error: runtime failure: database error: disk full"
    );
}

#[test]
fn terminal_errors_escape_log_controls_and_preserve_machine_readable_detail() {
    let error = L2dError::InvalidInput {
        detail: "record\u{1b}[2J\u{200b}".into(),
    };
    let shown = error_line(&error);
    assert!(!shown.contains(['\u{1b}', '\u{200b}']));
    assert!(shown.contains(r"record\u{1b}[2J\u{200b}"));
    assert!(
        error_json(&error)["error"]["message"]
            .as_str()
            .unwrap()
            .contains('\u{1b}')
    );
}

#[test]
fn error_json_names_kind_message_and_exit_code_for_every_variant() {
    let cases = [
        (
            L2dError::Missing {
                item: "store".into(),
                expected_at: PathBuf::from("stores/x.db"),
            },
            "missing",
            3,
        ),
        (
            L2dError::InvalidInput {
                detail: "unknown adapter".into(),
            },
            "invalid_input",
            2,
        ),
        (
            L2dError::Refused {
                reason: "too few labels".into(),
            },
            "refused",
            4,
        ),
        (
            L2dError::Runtime {
                detail: "provider failed".into(),
            },
            "runtime",
            5,
        ),
    ];
    for (error, kind, exit_code) in cases {
        let value = error_json(&error);
        assert_eq!(value["error"]["kind"], kind);
        assert_eq!(value["error"]["exit_code"], exit_code);
        assert_eq!(value["error"]["message"], error.to_string());
    }
}

#[test]
fn a_json_object_is_written_piece_by_piece_as_one_line() {
    let mut bytes = Vec::new();
    let mut json = JsonOut::begin(&mut bytes).unwrap();
    // This is the one test that begins a document, so the flag is its own.
    assert!(DOCUMENT_OPEN.load(Ordering::Relaxed));
    json.field("command", "x").unwrap();
    json.begin_list("rows").unwrap();
    json.element(&serde_json::json!({"ratio": 0.5_f32, "text": "a\n\"b\""}))
        .unwrap();
    json.element(&2).unwrap();
    json.end_list().unwrap();
    json.begin_list("none").unwrap();
    json.end_list().unwrap();
    json.field("count", &2).unwrap();
    json.end().unwrap();
    assert!(!DOCUMENT_OPEN.load(Ordering::Relaxed));

    // A document that is cut off inside a list, or between fields, is whole.
    let mut cut = Vec::new();
    let mut json = JsonOut::begin(&mut cut).unwrap();
    json.field("command", "x").unwrap();
    json.begin_list("rows").unwrap();
    json.element(&1).unwrap();
    json.cut_off().unwrap();
    assert!(!DOCUMENT_OPEN.load(Ordering::Relaxed));
    assert_eq!(
        String::from_utf8(cut).unwrap(),
        "{\"command\":\"x\",\"rows\":[1],\"incomplete\":true}\n"
    );
    let mut cut = Vec::new();
    let mut json = JsonOut::begin(&mut cut).unwrap();
    json.begin_list("rows").unwrap();
    json.end_list().unwrap();
    json.cut_off().unwrap();
    assert_eq!(
        String::from_utf8(cut).unwrap(),
        "{\"rows\":[],\"incomplete\":true}\n"
    );
    let text = String::from_utf8(bytes).unwrap();
    assert_eq!(
        text,
        "{\"command\":\"x\",\"rows\":[{\"ratio\":0.5,\"text\":\"a\\n\\\"b\\\"\"},2],\"none\":[],\"count\":2}\n"
    );
    let value: serde_json::Value = serde_json::from_str(&text).unwrap();
    assert_eq!(value["rows"][0]["text"], "a\n\"b\"");
}

#[test]
fn log_text_is_shown_on_one_line_without_control_characters() {
    assert_eq!(shown_text("GET /a?b=c", 100), "GET /a?b=c");
    assert_eq!(shown_text("a\nb\tc\u{1b}[31m", 100), "a\\nb\\tc\\u{1b}[31m");
    assert_eq!(shown_text("abcdef", 3), "abc...");
    assert_eq!(shown_text("abc", 3), "abc");
    assert_eq!(shown_text("\u{e9}t\u{e9}", 2), "\u{e9}t...");
}

#[test]
fn invisible_format_characters_are_shown_escaped() {
    // Bidirectional overrides, embeddings and isolates, zero-width characters, the
    // byte order mark, separators, tags: none reaches the terminal.
    let hidden = [
        '\u{ad}',
        '\u{61c}',
        '\u{180e}',
        '\u{200b}',
        '\u{200c}',
        '\u{200d}',
        '\u{200e}',
        '\u{200f}',
        '\u{2028}',
        '\u{2029}',
        '\u{202a}',
        '\u{202b}',
        '\u{202c}',
        '\u{202d}',
        '\u{202e}',
        '\u{2060}',
        '\u{2066}',
        '\u{2067}',
        '\u{2068}',
        '\u{2069}',
        '\u{feff}',
        '\u{fff9}',
        '\u{e0001}',
        '\u{e007f}',
        '\u{85}',
        '\u{7f}',
    ];
    for character in hidden {
        let shown = shown_text(&format!("a{character}b"), 100);
        assert_eq!(
            shown,
            format!("a\\u{{{:x}}}b", character as u32),
            "U+{:04X}",
            character as u32
        );
        assert!(shown.is_ascii());
    }
    assert_eq!(
        shown_text("file=\u{202e}gpj.exe", 100),
        "file=\\u{202e}gpj.exe"
    );
    // Visible text in any script stays as it is.
    let visible = "\u{e9}t\u{e9} \u{4e2d}\u{6587} \u{5d0}\u{5d1} \u{1f600} a-b_c";
    assert_eq!(shown_text(visible, 100), visible);
}

#[test]
fn the_error_envelope_is_always_a_line_of_its_own() {
    let error = L2dError::Refused {
        reason: "the free memory\nfell".into(),
    };
    let alone = error_document(&error, false);
    assert_eq!(alone.lines().count(), 1);
    assert!(alone.ends_with("}\n"));
    // After a document that was cut off: a line feed first, so the last line of
    // standard output is the envelope and nothing else.
    let after = format!(
        "{{\"command\":\"x\",\"scores\":[{{\"row\":0}}{}",
        error_document(&error, true)
    );
    let last = after.lines().last().unwrap();
    let value: serde_json::Value = serde_json::from_str(last).unwrap();
    assert_eq!(value["error"]["kind"], "refused");
    assert_eq!(value["error"]["exit_code"], 4);
    assert_eq!(after.lines().count(), 2);
    assert!(serde_json::from_str::<serde_json::Value>(&after).is_err());
}

#[test]
fn bytes_are_shown_in_binary_units() {
    assert_eq!(human_bytes(1023), "1023 B");
    assert_eq!(human_bytes(1024), "1.0 KiB");
    assert_eq!(human_bytes(64 * 1024 * 1024), "64.0 MiB");
    assert_eq!(human_bytes(3 * 1024 * 1024 * 1024 / 2), "1.5 GiB");
}
