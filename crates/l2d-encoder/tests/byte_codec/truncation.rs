//! Byte counts and truncation at the model input length.
//! Includes cuts inside a multibyte character.

use super::*;

// ---------------------------------------------------------------------------------------
// The done criterion and the truncation rule
// ---------------------------------------------------------------------------------------

#[test]
fn a_300_byte_text_is_truncated_a_256_byte_text_is_not_and_the_input_has_the_models_dimensions() {
    let codec = codec(InputMode::Whole);
    let arch = *codec.arch();
    assert_eq!(arch, InputArch::V1);
    assert_eq!(
        (arch.input_bytes, arch.channels, arch.batch),
        (256, 64, 32),
        "architecture v1"
    );
    assert_eq!(arch.dims(), [32, 64, 1, 256]);
    assert_eq!(arch.row_values(), 64 * 256);
    assert_eq!(arch.batch_values(), 32 * 64 * 256);

    let long = "x".repeat(300);
    let exact = "x".repeat(256);
    let mut batch = codec.new_batch();
    let long_flags = codec.push(&mut batch, &long).unwrap();
    let exact_flags = codec.push(&mut batch, &exact).unwrap();
    assert!(long_flags.truncated);
    assert_eq!((long_flags.part_bytes, long_flags.read_bytes), (300, 256));
    assert!(!exact_flags.truncated);
    assert_eq!((exact_flags.part_bytes, exact_flags.read_bytes), (256, 256));
    assert!(!codec.describe(&"x".repeat(255)).truncated);
    assert!(codec.describe(&"x".repeat(257)).truncated);

    assert_eq!(batch.dims(), [32, 64, 1, 256]);
    assert_eq!(batch.values().len(), 32 * 64 * 256);
    assert_eq!(batch.rows(), 2);
    assert_eq!(batch.texts(), [long_flags, exact_flags]);
    // The first 256 bytes of both are the same, so both rows are the same input.
    let row = arch.row_values();
    assert_eq!(
        bits(&batch.values()[..row]),
        bits(&batch.values()[row..2 * row])
    );
    assert!(batch.values()[..row].iter().any(|value| *value != 0.0));
}

#[test]
fn truncation_counts_the_bytes_of_the_part_that_is_encoded() {
    // 7 bytes of routing and delimiter, then 256 bytes of payload.
    let text = format!("GET /p?{}", "v".repeat(256));
    let whole = codec(InputMode::Whole).describe(&text);
    assert_eq!((whole.part_bytes, whole.read_bytes), (263, 256));
    assert!(whole.truncated, "263 bytes are read whole");
    let payload = codec(InputMode::Payload).describe(&text);
    assert_eq!((payload.part_bytes, payload.read_bytes), (256, 256));
    assert!(!payload.truncated, "the payload fits exactly");

    let text = format!("GET /p?{}", "v".repeat(257));
    assert!(codec(InputMode::Payload).describe(&text).truncated);
    // A long routing part does not truncate a short payload.
    let text = format!("GET /{}?a=1", "p".repeat(400));
    let payload = codec(InputMode::Payload).describe(&text);
    assert_eq!((payload.part_bytes, payload.truncated), (3, false));
    assert!(codec(InputMode::Whole).describe(&text).truncated);
    // Bytes are counted, not characters: 200 two-byte characters are 400 bytes.
    let text = "\u{e9}".repeat(200);
    let flags = codec(InputMode::Whole).describe(&text);
    assert_eq!((flags.part_bytes, flags.truncated), (400, true));
    let text = "\u{e9}".repeat(128);
    let flags = codec(InputMode::Whole).describe(&text);
    assert_eq!((flags.part_bytes, flags.truncated), (256, false));
}

#[test]
fn the_cut_is_at_the_byte_also_inside_a_character() {
    let codec = codec(InputMode::Whole);
    let mut ids = vec![0u8; 256];
    // 255 ASCII bytes, then a two-byte character: its first byte is the last id.
    let text = format!("{}\u{e9}", "a".repeat(255));
    let flags = codec.byte_ids(&text, &mut ids);
    assert!(flags.truncated);
    assert_eq!(flags.read_bytes, 256);
    assert_eq!(ids[255], 0xC3, "the lead byte of the cut character stays");
    assert_eq!(ids[..], text.as_bytes()[..256]);
    // A four-byte character with three bytes inside the window.
    let text = format!("{}\u{1f600}", "a".repeat(253));
    codec.byte_ids(&text, &mut ids);
    assert_eq!(ids[253..], [0xF0, 0x9F, 0x98]);
    // The float input is that of the raw bytes.
    let mut input = vec![0.0f32; InputArch::V1.row_values()];
    codec.encode_text(&text, &mut input);
    assert_eq!(
        bits(&input),
        bits(&input_by_formula(&table_bytes(), &ids, 64))
    );
}
