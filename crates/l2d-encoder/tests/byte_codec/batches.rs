//! Batch contents, reuse and limits.
//! Checks padding and programming errors in the batch API.

use super::*;

// ---------------------------------------------------------------------------------------
// Batches: padding, reuse, determinism, cost
// ---------------------------------------------------------------------------------------

/// Fills one batch from the texts and returns its rows.
fn fill(codec: &ByteCodec, batch: &mut InputBatch, texts: &[&str]) -> usize {
    codec.fill(batch, &mut texts.iter().copied())
}

#[test]
fn the_last_batch_is_padded_with_all_zero_inputs_and_tells_its_row_count() {
    let codec = codec(InputMode::Whole);
    let row = InputArch::V1.row_values();
    let mut batch = codec.new_batch();
    assert_eq!((batch.rows(), batch.capacity()), (0, 32));
    assert!(batch.is_empty() && !batch.is_full());
    assert!(batch.values().iter().all(|value| value.to_bits() == 0));

    // A full batch of long texts first, so every value of the buffer has been written.
    let long = "z".repeat(300);
    let full: Vec<&str> = (0..40).map(|_| long.as_str()).collect();
    assert_eq!(
        fill(&codec, &mut batch, &full),
        32,
        "a batch takes 32 texts"
    );
    assert!(batch.is_full());
    assert!(
        batch.values()[31 * row..].iter().any(|value| *value != 0.0),
        "the last row holds a text"
    );
    assert_eq!(codec.push(&mut batch, "one more"), None, "a full batch");
    assert_eq!(batch.rows(), 32);

    // Then three short texts in the same buffer.
    assert_eq!(fill(&codec, &mut batch, &["abc", "", "de"]), 3);
    assert_eq!(batch.rows(), 3);
    assert_eq!(batch.texts().len(), 3);
    assert!(!batch.is_full() && !batch.is_empty());
    assert_eq!(batch.values().len(), 32 * row, "always the whole batch");
    let mut single = vec![f32::NAN; row];
    for (at, text) in ["abc", "", "de"].into_iter().enumerate() {
        let flags = codec.encode_text(text, &mut single);
        assert_eq!(batch.texts()[at], flags);
        assert_eq!(
            bits(&batch.values()[at * row..(at + 1) * row]),
            bits(&single)
        );
    }
    assert!(
        batch.values()[3 * row..]
            .iter()
            .all(|value| value.to_bits() == 0),
        "rows 3 to 31 are all-zero inputs"
    );

    // Pushing one by one gives the same batch as filling.
    let mut pushed = codec.new_batch();
    for text in ["abc", "", "de"] {
        assert!(codec.push(&mut pushed, text).is_some());
    }
    assert_eq!(bits(pushed.values()), bits(batch.values()));
    assert_eq!(pushed.texts(), batch.texts());

    batch.clear();
    assert_eq!(batch.rows(), 0);
    assert!(batch.values().iter().all(|value| value.to_bits() == 0));
}

#[test]
fn encoding_is_deterministic_and_independent_of_what_the_buffers_held() {
    let expected = expected();
    let texts: Vec<&str> = expected.texts.iter().map(|t| t.text.as_str()).collect();
    for mode in InputMode::ALL {
        let first = codec(mode);
        let second = codec(mode);
        let mut a = first.new_batch();
        let mut b = second.new_batch();
        // `b` has held other texts before.
        fill(&second, &mut b, &texts[20..]);
        for chunk in texts.chunks(32) {
            assert_eq!(fill(&first, &mut a, chunk), chunk.len());
            assert_eq!(fill(&second, &mut b, chunk), chunk.len());
            assert_eq!(bits(a.values()), bits(b.values()));
            assert_eq!(a.texts(), b.texts());
            // A row does not depend on its place in the batch or on its neighbours.
            let row = InputArch::V1.row_values();
            let mut single = vec![f32::NAN; row];
            for (at, text) in chunk.iter().enumerate() {
                first.encode_text(text, &mut single);
                assert_eq!(bits(&a.values()[at * row..(at + 1) * row]), bits(&single));
            }
        }
    }
}

#[test]
fn a_batch_costs_two_mebibytes_and_the_cost_is_exposed() {
    let arch = InputArch::V1;
    assert_eq!(
        arch.batch_bytes(),
        2_097_152,
        "32 x 64 x 256 values of 4 bytes"
    );
    let codec = codec(InputMode::Payload);
    assert_eq!(codec.held_bytes(), 65_536, "the table");
    let batch = codec.new_batch();
    let flags = (32 * std::mem::size_of::<TextInput>()) as u64;
    assert_eq!(batch.held_bytes(), 2_097_152 + flags);
    assert!(flags <= 2_048, "the flags of a batch are {flags} bytes");
    assert_eq!(batch.arch(), &arch);
    // The cost does not grow with use.
    let mut batch = batch;
    let long = "q".repeat(100_000);
    for _ in 0..3 {
        fill(&codec, &mut batch, &[long.as_str(); 32]);
    }
    assert_eq!(batch.held_bytes(), 2_097_152 + flags);
}

#[test]
#[should_panic(expected = "256")]
fn a_row_buffer_of_the_wrong_length_is_a_programming_error() {
    let codec = codec(InputMode::Whole);
    let mut ids = [0u8; 255];
    codec.byte_ids("abc", &mut ids);
}

#[test]
#[should_panic(expected = "another architecture")]
fn a_batch_of_another_architecture_is_a_programming_error() {
    let small = InputArch {
        input_bytes: 4,
        channels: 64,
        batch: 3,
    };
    let other = ByteCodec::new(small, science_table(), InputMode::Whole).unwrap();
    let mut batch = other.new_batch();
    codec(InputMode::Whole).push(&mut batch, "abc");
}

#[test]
fn an_architecture_whose_batch_is_too_large_is_refused_before_anything_is_allocated() {
    use l2d_encoder::codec::{MAX_BATCH, MAX_BATCH_BYTES, MAX_CHANNELS, MAX_INPUT_BYTES};
    assert_eq!(MAX_BATCH_BYTES, 268_435_456, "256 MiB");
    // Every field at its own maximum: 4 TiB of input per batch.
    let huge = InputArch {
        input_bytes: MAX_INPUT_BYTES,
        channels: MAX_CHANNELS,
        batch: MAX_BATCH,
    };
    // One byte of input more than the largest v1-shaped batch.
    let just_over = InputArch {
        input_bytes: 257,
        channels: 64,
        batch: MAX_BATCH,
    };
    for bad in [huge, just_over] {
        let error = bad.validate().unwrap_err();
        assert!(
            matches!(&error, L2dError::InvalidInput { detail }
                if detail.contains("268435456") && detail.contains("256 MiB")
                    && detail.contains(&format!("{} x {} x {}", bad.batch, bad.channels, bad.input_bytes))),
            "{bad:?}: {error}"
        );
        // No construction path takes it: a table, a table file, a codec, a JSON value.
        let bytes = vec![0u8; bad.table_file_bytes() as usize];
        assert!(matches!(
            ByteTable::from_le_bytes(&bytes, &bad),
            Err(L2dError::InvalidInput { .. })
        ));
        assert!(matches!(
            ByteTable::read(&fixture("science-2.1.table.bin"), &bad),
            Err(L2dError::InvalidInput { .. })
        ));
        if bad.channels == 64 {
            assert!(matches!(
                ByteCodec::new(bad, science_table(), InputMode::Whole),
                Err(L2dError::InvalidInput { .. })
            ));
        }
        let json = serde_json::to_string(&bad).unwrap();
        let error = serde_json::from_str::<InputArch>(&json)
            .unwrap_err()
            .to_string();
        assert!(error.contains("268435456"), "{error}");
    }
    // A description read from JSON is validated field by field too.
    for json in [
        r#"{"input_bytes":0,"channels":64,"batch":32}"#,
        r#"{"input_bytes":256,"channels":0,"batch":32}"#,
        r#"{"input_bytes":256,"channels":64,"batch":5000}"#,
    ] {
        let error = serde_json::from_str::<InputArch>(json)
            .unwrap_err()
            .to_string();
        assert!(error.contains("outside the range"), "{json}: {error}");
    }
    assert!(serde_json::from_str::<InputArch>(r#"{"input_bytes":256,"channels":64}"#).is_err());

    // The ceiling leaves room for larger batches than 32: the v1 shape up to the largest
    // batch size is exactly 256 MiB, and a batch of 1,024 can be made and filled.
    let largest = InputArch {
        batch: MAX_BATCH,
        ..InputArch::V1
    };
    largest.validate().unwrap();
    assert_eq!(largest.batch_bytes(), MAX_BATCH_BYTES);
    let wide = InputArch {
        batch: 1_024,
        ..InputArch::V1
    };
    let json = serde_json::to_string(&wide).unwrap();
    assert_eq!(serde_json::from_str::<InputArch>(&json).unwrap(), wide);
    let codec = ByteCodec::new(wide, science_table(), InputMode::Whole).unwrap();
    let mut batch = codec.new_batch();
    assert_eq!(batch.held_bytes(), 64 * 1024 * 1024 + 1_024 * 32);
    assert_eq!(fill(&codec, &mut batch, &["abc"; 1_500]), 1_024);
    assert_eq!(batch.dims(), [1_024, 64, 1, 256]);
}
