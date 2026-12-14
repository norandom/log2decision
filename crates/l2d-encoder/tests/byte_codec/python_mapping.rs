//! Published-table fixture and Python mapping comparisons.
//! Checks single texts and batches against the recorded values.

use super::*;

// ---------------------------------------------------------------------------------------
// Bit identity with the Python mapping
// ---------------------------------------------------------------------------------------

#[test]
fn the_fixture_is_the_one_made_with_the_published_table() {
    let expected = expected();
    assert_eq!(expected.table_sha256, TABLE_SHA256);
    assert_eq!(hex(&Sha256::digest(table_bytes())), TABLE_SHA256);
    let arch = InputArch::V1;
    assert_eq!(
        (arch.input_bytes, arch.channels, arch.batch),
        (expected.input_bytes, expected.channels, expected.batch)
    );
    assert_eq!(PAD_BYTE, expected.pad_byte);
    assert_eq!(BYTE_VALUES, 256);
    // Both modes, and the Python routing mode each one stands for.
    assert_eq!(expected.modes["whole"].l2dsci_routing, "keep");
    assert_eq!(expected.modes["payload"].l2dsci_routing, "strip");
    assert_eq!(expected.modes.len(), 2);
    // The cases the task names are in the set.
    let names: Vec<&str> = expected.texts.iter().map(|t| t.name.as_str()).collect();
    for name in [
        "empty",
        "whole-255",
        "whole-256",
        "whole-257",
        "payload-255",
        "payload-256",
        "payload-257",
        "whole-2byte-cut-at-256",
        "whole-3byte-cut-after-2",
        "whole-4byte-cut-after-3",
        "payload-3byte-cut-after-2",
        "nul-in-payload",
        "ascii-no-delimiter",
    ] {
        assert!(names.contains(&name), "{name} is missing from the fixture");
    }
    assert_eq!(expected.texts.len(), 41);
}

#[test]
fn ids_flags_and_inputs_are_bit_identical_to_the_python_mapping() {
    let expected = expected();
    let table_file = table_bytes();
    let mut compared = 0;
    for mode in InputMode::ALL {
        let codec = codec(mode);
        let rows = &expected.modes[mode.as_str()].rows;
        assert_eq!(rows.len(), expected.texts.len());
        let mut ids = vec![0xAAu8; 256];
        // The buffers are reused and start dirty: every position must be written.
        let mut input = vec![f32::NAN; InputArch::V1.row_values()];
        for (named, row) in expected.texts.iter().zip(rows) {
            let case = format!("{} ({})", named.name, mode.as_str());
            let python_ids = unhex(&row.ids);
            assert_eq!(python_ids.len(), 256, "{case}");

            let from_ids = codec.byte_ids(&named.text, &mut ids);
            assert_eq!(hex(&ids), row.ids, "{case}: byte ids");
            assert_eq!(from_ids.truncated, row.truncated, "{case}: truncated");

            let from_text = codec.encode_text(&named.text, &mut input);
            assert_eq!(from_text, from_ids, "{case}");
            assert_eq!(from_text, codec.describe(&named.text), "{case}");
            assert_eq!(
                sha256_of_values(&input),
                row.input_sha256,
                "{case}: the float input"
            );
            // The same from the table file by the formula, without the codec.
            let formula = input_by_formula(&table_file, &python_ids, 64);
            assert_eq!(sha256_of_values(&formula), row.input_sha256, "{case}");
            assert_eq!(bits(&input), bits(&formula), "{case}");
            compared += 1;
        }
    }
    assert_eq!(compared, 82);
}

#[test]
fn batches_are_bit_identical_to_the_ones_the_python_pipeline_feeds_the_model() {
    let expected = expected();
    for mode in InputMode::ALL {
        let codec = codec(mode);
        let python = &expected.modes[mode.as_str()].batches;
        assert_eq!(python.len(), 2, "41 texts are one full batch and one of 9");
        let mut texts = expected.texts.iter().map(|named| named.text.as_str());
        // One buffer for all batches: the second batch is shorter than the first, so its
        // tail must be all-zero inputs again.
        let mut batch = codec.new_batch();
        let mut flags: Vec<TextInput> = Vec::new();
        for (index, want) in python.iter().enumerate() {
            let rows = codec.fill(&mut batch, &mut texts);
            assert_eq!(rows, want.rows, "batch {index} ({})", mode.as_str());
            assert_eq!(batch.rows(), want.rows);
            assert_eq!(batch.values().len(), 32 * 64 * 256);
            assert_eq!(
                sha256_of_values(batch.values()),
                want.sha256,
                "batch {index} ({})",
                mode.as_str()
            );
            flags.extend_from_slice(batch.texts());
        }
        assert_eq!(codec.fill(&mut batch, &mut texts), 0, "no text is left");
        assert_eq!(batch.rows(), 0);
        assert!(batch.values().iter().all(|value| value.to_bits() == 0));
        // One flag set per text, in input order.
        let rows = &expected.modes[mode.as_str()].rows;
        assert_eq!(flags.len(), rows.len());
        for ((named, row), flag) in expected.texts.iter().zip(rows).zip(&flags) {
            assert_eq!(flag.truncated, row.truncated, "{}", named.name);
            assert_eq!(*flag, codec.describe(&named.text), "{}", named.name);
        }
    }
}
