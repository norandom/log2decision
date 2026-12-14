//! Further metadata refusals from the Tampering section.
//! The section banner is in `tampering.rs`.

use super::*;

#[test]
fn encoder_json_without_the_input_mode_is_refused() {
    let (_project, paths, _parts, written) = written("no-mode");
    edit_json(written.dir(), "  \"input_mode\": \"payload\",\n", "");
    let reason = refusal(EncoderPackage::open(&paths, written.dir()));
    assert!(reason.contains(ENCODER_JSON), "{reason}");
    assert!(reason.contains("input_mode"), "{reason}");
}

#[test]
fn encoder_json_with_an_unknown_input_mode_is_refused() {
    let (_project, paths, _parts, written) = written("odd-mode");
    edit_json(written.dir(), "\"payload\"", "\"strip\"");
    let reason = refusal(EncoderPackage::open(&paths, written.dir()));
    assert!(reason.contains(ENCODER_JSON), "{reason}");
    assert!(reason.contains("strip"), "{reason}");
}

#[test]
fn encoder_json_with_an_unknown_field_is_refused() {
    // At the top, in the identity, in the architecture, in its input, in a tensor, in the
    // quantization and in a file entry.
    for (anchor, addition) in [
        ("  \"kind\"", "  \"note\": 1,\n  \"kind\""),
        (
            "    \"name\": \"tiny\"",
            "    \"alias\": \"t\",\n    \"name\": \"tiny\"",
        ),
        (
            "    \"input\": {\n      \"input_bytes\"",
            "    \"layers\": 5,\n    \"input\": {\n      \"input_bytes\"",
        ),
        (
            "      \"input_bytes\"",
            "      \"pad_byte\": 0,\n      \"input_bytes\"",
        ),
        (
            "      \"name\": \"x\"",
            "      \"layout\": \"NCHW\",\n      \"name\": \"x\"",
        ),
        (
            "      \"tensor\": \"x_q\"",
            "      \"axis\": 1,\n      \"tensor\": \"x_q\"",
        ),
        (
            "    \"table.bin\": {\n",
            "    \"table.bin\": {\n      \"modified\": 1,\n",
        ),
    ] {
        let (_project, paths, _parts, written) = written("unknown-field");
        edit_json(written.dir(), anchor, addition);
        let reason = refusal(EncoderPackage::open(&paths, written.dir()));
        assert!(reason.contains(ENCODER_JSON), "{addition}: {reason}");
        assert!(reason.contains("unknown field"), "{addition}: {reason}");
    }
}

#[test]
fn encoder_json_with_an_architecture_that_does_not_validate_is_refused() {
    for (from, to, names) in [
        ("\"channels\": 3", "\"channels\": 0", "channels"),
        ("\"batch\": 2", "\"batch\": 5000", "batch"),
        (
            "\"input_bytes\": 8",
            "\"input_bytes\": 70000",
            "input_bytes",
        ),
        (
            "\"dimension\": 4\n  },\n  \"input_mode\"",
            "\"dimension\": 0\n  },\n  \"input_mode\"",
            "dimension",
        ),
    ] {
        let (_project, paths, _parts, written) = written("bad-arch");
        edit_json(written.dir(), from, to);
        let reason = refusal(EncoderPackage::open(&paths, written.dir()));
        assert!(reason.contains(ENCODER_JSON), "{to}: {reason}");
        assert!(reason.contains(names), "{to}: {reason}");
    }
}
