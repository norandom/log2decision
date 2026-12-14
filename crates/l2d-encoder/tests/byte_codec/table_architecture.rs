//! Table loading and architecture validation.
//! Checks how model dimensions set the input buffer sizes.

use super::*;

// ---------------------------------------------------------------------------------------
// The table file and the architecture description
// ---------------------------------------------------------------------------------------

#[test]
fn a_table_of_the_wrong_size_is_refused_naming_both_sizes() {
    let arch = InputArch::V1;
    assert_eq!(arch.table_file_bytes(), 65_536);
    let good = table_bytes();
    for wrong in [0usize, 4, 65_535, 65_532, 65_540, 131_072] {
        let mut bytes = good.clone();
        bytes.resize(wrong, 0);
        let reason = refusal(ByteTable::from_le_bytes(&bytes, &arch));
        assert!(
            reason.contains("65,536") || reason.contains("65536"),
            "{reason}"
        );
        assert!(reason.contains(&wrong.to_string()), "{reason}");
        assert!(reason.contains("256 rows of 64"), "{reason}");
    }
    // The size follows the architecture: the same bytes are wrong for 32 channels.
    let narrow = InputArch {
        channels: 32,
        ..arch
    };
    assert_eq!(narrow.table_file_bytes(), 32_768);
    let reason = refusal(ByteTable::from_le_bytes(&good, &narrow));
    assert!(reason.contains("256 rows of 32"), "{reason}");
    assert!(ByteTable::from_le_bytes(&good[..32_768], &narrow).is_ok());
}

#[test]
fn a_table_whose_row_0_is_not_all_zero_is_refused_naming_the_value() {
    let arch = InputArch::V1;
    let good = table_bytes();
    assert!(
        good[..256].iter().all(|byte| *byte == 0),
        "the published table"
    );
    let mut bytes = good.clone();
    bytes[5 * 4..6 * 4].copy_from_slice(&0.25f32.to_le_bytes());
    let reason = refusal(ByteTable::from_le_bytes(&bytes, &arch));
    assert!(reason.contains("row 0"), "{reason}");
    assert!(reason.contains("padding"), "{reason}");
    assert!(
        reason.contains("channel 5") && reason.contains("0.25"),
        "{reason}"
    );
    // Negative zero is not the all-zero input a padded row of a batch has.
    let mut bytes = good.clone();
    bytes[63 * 4..64 * 4].copy_from_slice(&(-0.0f32).to_le_bytes());
    let reason = refusal(ByteTable::from_le_bytes(&bytes, &arch));
    assert!(
        reason.contains("row 0") && reason.contains("channel 63"),
        "{reason}"
    );
    // A value that is not a finite number is refused wherever it is.
    for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let mut bytes = good.clone();
        let at = (200 * 64 + 7) * 4;
        bytes[at..at + 4].copy_from_slice(&bad.to_le_bytes());
        let reason = refusal(ByteTable::from_le_bytes(&bytes, &arch));
        assert!(
            reason.contains("row 200") && reason.contains("channel 7"),
            "{reason}"
        );
        assert!(reason.contains("finite"), "{reason}");
    }
}

#[test]
fn the_table_is_read_from_a_file_and_a_wrong_or_missing_file_is_named() {
    let arch = InputArch::V1;
    let path = fixture("science-2.1.table.bin");
    let table = ByteTable::read(&path, &arch).unwrap();
    assert_eq!(table, science_table());
    assert_eq!(table.channels(), 64);
    // Values are the file's, row by row.
    let file = table_bytes();
    for (byte, channel) in [(0u8, 0usize), (1, 0), (65, 13), (255, 63), (0xC3, 31)] {
        let at = (byte as usize * 64 + channel) * 4;
        let want = f32::from_le_bytes(file[at..at + 4].try_into().unwrap());
        assert_eq!(table.value(byte, channel).to_bits(), want.to_bits());
    }

    // The 989,260-byte model of the spike is not a table; it is refused by its size,
    // with the path.
    let other = fixture("spike-enc-b32-int8.onnx");
    let reason = refusal(ByteTable::read(&other, &arch));
    assert!(reason.contains("spike-enc-b32-int8.onnx"), "{reason}");
    assert!(
        reason.contains("989,260") || reason.contains("989260"),
        "{reason}"
    );

    let missing = fixture("no-such-table.bin");
    match ByteTable::read(&missing, &arch) {
        Err(L2dError::Missing { item, expected_at }) => {
            assert!(item.contains("byte table"), "{item}");
            assert_eq!(expected_at, missing);
        }
        other => panic!("expected a missing file, got {other:?}"),
    }
}

#[test]
fn the_architecture_description_is_validated_and_round_trips_as_json() {
    let arch = InputArch::V1;
    arch.validate().unwrap();
    let json = serde_json::to_string(&arch).unwrap();
    assert_eq!(json, r#"{"input_bytes":256,"channels":64,"batch":32}"#);
    assert_eq!(serde_json::from_str::<InputArch>(&json).unwrap(), arch);
    assert!(
        serde_json::from_str::<InputArch>(
            r#"{"input_bytes":256,"channels":64,"batch":32,"pad":1}"#
        )
        .is_err(),
        "an unknown field is not ignored"
    );

    for (bad, name) in [
        (
            InputArch {
                input_bytes: 0,
                ..arch
            },
            "input_bytes",
        ),
        (
            InputArch {
                channels: 0,
                ..arch
            },
            "channels",
        ),
        (InputArch { batch: 0, ..arch }, "batch"),
        (
            InputArch {
                input_bytes: u32::MAX,
                ..arch
            },
            "input_bytes",
        ),
        (
            InputArch {
                channels: u32::MAX,
                ..arch
            },
            "channels",
        ),
        (
            InputArch {
                batch: u32::MAX,
                ..arch
            },
            "batch",
        ),
    ] {
        let error = bad.validate().unwrap_err();
        assert!(
            matches!(&error, L2dError::InvalidInput { detail } if detail.contains(name)),
            "{bad:?}: {error}"
        );
        // Neither a table nor a codec is made for it.
        assert!(ByteTable::from_le_bytes(&table_bytes(), &bad).is_err());
    }
    // A table made for another width does not fit the codec's architecture.
    let narrow = InputArch {
        channels: 32,
        ..arch
    };
    let table = ByteTable::from_le_bytes(&table_bytes()[..32_768], &narrow).unwrap();
    let reason = refusal(ByteCodec::new(arch, table, InputMode::Whole));
    assert!(reason.contains("32") && reason.contains("64"), "{reason}");
}

#[test]
fn lengths_and_batch_size_come_from_the_architecture_description() {
    // A small architecture with a table that is easy to read: table[b][c] = b + c / 10.
    let arch = InputArch {
        input_bytes: 4,
        channels: 2,
        batch: 3,
    };
    let mut file = Vec::new();
    for byte in 0..256u32 {
        for channel in 0..2u32 {
            let value = if byte == 0 {
                0.0
            } else {
                byte as f32 + channel as f32 / 10.0
            };
            file.extend_from_slice(&value.to_le_bytes());
        }
    }
    assert_eq!(arch.table_file_bytes(), 2_048);
    let table = ByteTable::from_le_bytes(&file, &arch).unwrap();
    let codec = ByteCodec::new(arch, table, InputMode::Payload).unwrap();
    assert_eq!(arch.dims(), [3, 2, 1, 4]);

    let mut ids = [9u8; 4];
    let flags = codec.byte_ids("r?ABCDE", &mut ids);
    assert_eq!(ids, *b"ABCD");
    assert_eq!(
        (flags.part_bytes, flags.read_bytes, flags.truncated),
        (5, 4, true)
    );
    assert!(!codec.describe("r?ABCD").truncated);

    let mut batch = codec.new_batch();
    let mut texts = ["r?AB", "none", "r?ABCDE", "r\nC", "r?D"].into_iter();
    assert_eq!(codec.fill(&mut batch, &mut texts), 3);
    assert!(batch.is_full());
    assert_eq!(batch.capacity(), 3);
    #[rustfmt::skip]
    assert_eq!(
        batch.values(),
        [
            // "AB": channel 0, then channel 1
            65.0, 66.0, 0.0, 0.0,   65.1, 66.1, 0.0, 0.0,
            // "none" has no payload
            0.0, 0.0, 0.0, 0.0,     0.0, 0.0, 0.0, 0.0,
            // "ABCDE" cut after four bytes
            65.0, 66.0, 67.0, 68.0, 65.1, 66.1, 67.1, 68.1,
        ]
    );
    assert_eq!(
        batch
            .texts()
            .iter()
            .map(|t| (t.empty, t.truncated))
            .collect::<Vec<_>>(),
        [(false, false), (true, false), (false, true)]
    );
    // The last batch: two texts, the third row is an all-zero input.
    assert_eq!(codec.fill(&mut batch, &mut texts), 2);
    assert!(!batch.is_full());
    #[rustfmt::skip]
    assert_eq!(
        batch.values(),
        [
            67.0, 0.0, 0.0, 0.0,    67.1, 0.0, 0.0, 0.0,
            68.0, 0.0, 0.0, 0.0,    68.1, 0.0, 0.0, 0.0,
            0.0, 0.0, 0.0, 0.0,     0.0, 0.0, 0.0, 0.0,
        ]
    );
    assert!(batch.values()[16..].iter().all(|v| v.to_bits() == 0));
}
