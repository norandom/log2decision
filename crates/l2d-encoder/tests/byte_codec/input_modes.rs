//! Whole-text and payload input, missing delimiters and NUL padding.
//! Checks the flags for the encoded part and for the original text.

use super::*;

// ---------------------------------------------------------------------------------------
// Input modes, the empty input, NUL bytes
// ---------------------------------------------------------------------------------------

#[test]
fn the_two_input_modes_select_the_whole_text_or_the_payload_part() {
    assert_eq!(InputMode::ALL, [InputMode::Whole, InputMode::Payload]);
    let text = "POST /a/b.jsp?x=1\ny=2";
    assert_eq!(InputMode::Whole.select(text), text);
    assert_eq!(InputMode::Payload.select(text), "x=1\ny=2");
    assert_eq!(
        InputMode::Payload.select("POST /a\ny=2?z=3"),
        "y=2?z=3",
        "the first `?` or line feed, whichever comes first"
    );
    assert_eq!(InputMode::Payload.select("GET /a?"), "");
    assert_eq!(InputMode::Payload.select("?a=1"), "a=1");
    // No `?` and no line feed: routing only, the payload is empty.
    assert_eq!(InputMode::Payload.select("GET /tienda1/index.jsp"), "");
    assert_eq!(InputMode::Payload.select("sshd[411]: Failed password"), "");
    assert_eq!(InputMode::Whole.select(""), "");
    assert_eq!(InputMode::Payload.select(""), "");

    // The names that go into the encoder identity.
    assert_eq!(InputMode::Whole.as_str(), "whole");
    assert_eq!(InputMode::Payload.as_str(), "payload");
    for mode in InputMode::ALL {
        assert_eq!(InputMode::parse(mode.as_str()).unwrap(), mode);
        let json = serde_json::to_string(&mode).unwrap();
        assert_eq!(json, format!("\"{}\"", mode.as_str()));
        assert_eq!(serde_json::from_str::<InputMode>(&json).unwrap(), mode);
        assert_eq!(codec(mode).mode(), mode);
    }
    // No other name is understood, the baseline's among them: nothing strips silently.
    for name in ["strip", "keep", "isolate", "Whole", "PAYLOAD", ""] {
        let error = InputMode::parse(name).unwrap_err();
        assert!(
            matches!(&error, L2dError::InvalidInput { detail }
                if detail.contains("whole") && detail.contains("payload")),
            "{name}: {error}"
        );
        assert!(serde_json::from_str::<InputMode>(&format!("\"{name}\"")).is_err());
    }
}

#[test]
fn a_text_without_delimiter_is_an_empty_input_in_payload_mode_and_is_flagged() {
    let line = "Nov 13 10:02:11 host sshd[411]: Failed password for root";
    let whole = codec(InputMode::Whole);
    let payload = codec(InputMode::Payload);
    let mut input = vec![1.0f32; InputArch::V1.row_values()];

    let flags = payload.encode_text(line, &mut input);
    assert!(flags.empty);
    assert!(!flags.truncated);
    assert_eq!((flags.part_bytes, flags.read_bytes), (0, 0));
    assert!(input.iter().all(|value| value.to_bits() == 0));

    let flags = whole.encode_text(line, &mut input);
    assert!(!flags.empty);
    assert_eq!(flags.read_bytes, line.len());
    assert!(input.iter().any(|value| *value != 0.0));

    // The empty text is empty in both modes; a routing part alone is not, read whole.
    for codec in [&whole, &payload] {
        let flags = codec.describe("");
        assert_eq!(
            flags,
            TextInput {
                part_bytes: 0,
                read_bytes: 0,
                nul_bytes: 0,
                truncated: false,
                text_longer_than_input: false,
                empty: true,
            }
        );
    }
    assert!(payload.describe("GET /a?").empty);
    assert!(!payload.describe("GET /a?x").empty);
    assert!(!whole.describe("GET /a?").empty);
}

/// Requirement 1.5 as amended on 2026-11-13: two flags per text. `truncated` is about
/// the part the input mode reads; `text_longer_than_input` is about the whole text,
/// whatever the mode.
#[test]
fn the_second_flag_says_that_the_whole_text_is_longer_than_the_input() {
    let whole = codec(InputMode::Whole);
    let payload = codec(InputMode::Payload);
    let length = InputArch::V1.input_bytes as usize;
    let routing = "GET http://localhost:8080/tienda1/publico/anadir.jsp";
    let flags = |codec: &ByteCodec, text: &str| {
        let flags = codec.describe(text);
        (flags.truncated, flags.text_longer_than_input)
    };

    // (text, payload mode, whole mode), each (truncated, text longer than the input).
    let long_routing = format!("{}/{}?id=1", routing, "a".repeat(length));
    let no_payload = "x".repeat(length + 1);
    let exactly = "y".repeat(length);
    let long_payload = format!("{routing}?{}", "b".repeat(length + 1));
    let fitting_payload = format!("{routing}?{}", "c".repeat(length - routing.len() - 1));
    let multibyte = "\u{00e9}".repeat(length / 2 + 1);
    type Flags = (bool, bool);
    let cases: [(&str, &str, Flags, Flags); 7] = [
        (
            "a long routing part, a short payload",
            &long_routing,
            (false, true),
            (true, true),
        ),
        (
            "a long text without payload",
            &no_payload,
            (false, true),
            (true, true),
        ),
        (
            "exactly the input length",
            &exactly,
            (false, false),
            (false, false),
        ),
        (
            "a payload longer than the input",
            &long_payload,
            (true, true),
            (true, true),
        ),
        (
            "routing and payload together exactly the input length",
            &fitting_payload,
            (false, false),
            (false, false),
        ),
        (
            "bytes count, not characters",
            &multibyte,
            (false, true),
            (true, true),
        ),
        ("a short text", "GET /a?x=1", (false, false), (false, false)),
    ];
    assert_eq!(fitting_payload.len(), length);
    assert_eq!(multibyte.chars().count(), length / 2 + 1);
    for (what, text, in_payload, in_whole) in cases {
        assert_eq!(flags(&payload, text), in_payload, "payload mode: {what}");
        assert_eq!(flags(&whole, text), in_whole, "whole mode: {what}");
        // In whole mode the part is the text, so the two flags agree.
        let read = whole.describe(text);
        assert_eq!(read.truncated, read.text_longer_than_input, "{what}");
    }

    // Every way of producing an input reports the same flags, and the flag changes no
    // value of the input.
    let mut ids = vec![0u8; length];
    let mut row = vec![0f32; InputArch::V1.row_values()];
    let mut batch = payload.new_batch();
    for (what, text, ..) in cases {
        let described = payload.describe(text);
        assert_eq!(payload.byte_ids(text, &mut ids), described, "{what}");
        assert_eq!(payload.encode_text(text, &mut row), described, "{what}");
        assert_eq!(payload.push(&mut batch, text), Some(described), "{what}");
    }
    assert!(batch.texts()[0].text_longer_than_input);
    // The flags of a text still take 32 bytes: the batch buffer did not grow.
    assert_eq!(std::mem::size_of::<TextInput>(), 32);
}

#[test]
fn a_nul_byte_reads_as_padding_at_its_position_and_is_counted() {
    let codec = codec(InputMode::Whole);
    let arch = InputArch::V1;
    let length = arch.input_bytes as usize;
    let mut with_nul = vec![f32::NAN; arch.row_values()];
    let mut without = vec![f32::NAN; arch.row_values()];

    let flags = codec.encode_text("ab\0cd", &mut with_nul);
    assert_eq!(
        (flags.read_bytes, flags.nul_bytes, flags.empty),
        (5, 1, false)
    );
    codec.encode_text("abXcd", &mut without);
    for channel in 0..arch.channels as usize {
        let row = &with_nul[channel * length..(channel + 1) * length];
        assert_eq!(row[2].to_bits(), 0, "zero input at the NUL byte");
        // Every other position is what it is without the NUL byte.
        for at in [0, 1, 3, 4, 5, 255] {
            assert_eq!(
                row[at].to_bits(),
                without[channel * length + at].to_bits(),
                "channel {channel}, position {at}"
            );
        }
    }
    let mut ids = [0xFFu8; 256];
    codec.byte_ids("ab\0cd", &mut ids);
    assert_eq!(ids[..6], [b'a', b'b', 0, b'c', b'd', 0]);

    // A trailing NUL byte is indistinguishable from padding: the same input as without.
    let mut trailing = vec![f32::NAN; arch.row_values()];
    let flags = codec.encode_text("abXcd\0", &mut trailing);
    assert_eq!((flags.read_bytes, flags.nul_bytes), (6, 1));
    assert_eq!(bits(&trailing), bits(&without));

    // Only NUL bytes: no byte reaches the model, so the input is flagged empty.
    let flags = codec.encode_text("\0\0\0", &mut with_nul);
    assert_eq!(
        (flags.part_bytes, flags.read_bytes, flags.nul_bytes),
        (3, 3, 3)
    );
    assert!(flags.empty);
    assert!(with_nul.iter().all(|value| value.to_bits() == 0));
    // NUL bytes beyond the input length are not read and not counted.
    let text = format!("{}\0\0", "a".repeat(256));
    let flags = codec.describe(&text);
    assert_eq!((flags.nul_bytes, flags.truncated), (0, true));
}
