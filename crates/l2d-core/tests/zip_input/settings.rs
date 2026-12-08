//! The settings of a read: entry patterns select what is read, the maximum record
//! length skips over-long records and is checked against its range, and the memory
//! limit refuses a deduplication set or a record length it cannot hold.

use super::*;

// --- Entry patterns ------------------------------------------------------------------------

#[test]
fn entry_patterns_select_what_is_read() {
    let scratch = Scratch::new("patterns");
    let archive = scratch.write(
        "patterns.zip",
        &crate_zip(&[
            ("logs/apache/access.log", b"a1\n", Pack::Deflated),
            ("logs/auth.log", b"b1\n", Pack::Deflated),
            ("config/app.yml", b"key: value\n", Pack::Deflated),
            ("readme.txt", b"read me\n", Pack::Stored),
        ]),
    );
    let got = read(&archive, &patterns(&["*.log"]));
    assert_eq!(got.texts(), ["a1", "b1"]);
    assert_eq!(
        got.entry("config/app.yml").skipped,
        Some(EntrySkip::NoPatternMatch)
    );
    assert_eq!(
        got.entry("readme.txt").skipped,
        Some(EntrySkip::NoPatternMatch)
    );
    assert_eq!(got.entry("logs/auth.log").skipped, None);
    assert_eq!(got.summary.input.records, 2);

    let got = read(&archive, &patterns(&["logs/apache/*", "readme.???"]));
    assert_eq!(got.texts(), ["a1", "read me"]);

    let got = read(&archive, &patterns(&["LOGS/*"]));
    assert!(got.rows.is_empty(), "patterns are case-sensitive");

    let got = read(&archive, &ZipInputSettings::default());
    assert_eq!(got.texts(), ["a1", "b1", "key: value", "read me"]);

    match open_error(&archive, &patterns(&["logs/[a"])) {
        L2dError::InvalidInput { detail } => assert!(detail.contains("logs/[a"), "{detail}"),
        other => panic!("{other:?}"),
    }
}

// --- The maximum record length -------------------------------------------------------------

#[test]
fn an_over_long_record_is_skipped_with_its_position_and_length() {
    let scratch = Scratch::new("long");
    let exact = "e".repeat(16);
    let long = "L".repeat(17);
    let huge = "H".repeat(300_000);
    let content = format!("short\n{exact}\n{long}\n{exact}\r\n{huge}\nafter\n{long}");
    let archive = scratch.write(
        "long.zip",
        &crate_zip(&[
            ("a.log", b"before\n", Pack::Stored),
            ("long.log", content.as_bytes(), Pack::Deflated),
        ]),
    );
    let settings = ZipInputSettings {
        max_record_bytes: 16,
        ..ZipInputSettings::default()
    };
    let got = read(&archive, &settings);
    assert_eq!(got.texts(), ["before", "short", exact.as_str(), "after"]);
    assert_eq!(
        got.rows[2].occurrences, 2,
        "a carriage return is not part of the record"
    );
    assert_eq!(got.entry("long.log").records, 7);
    let skipped = got.skipped();
    let lines: Vec<u64> = skipped.iter().map(|(_, line, _)| *line).collect();
    assert_eq!(lines, [3, 5, 7]);
    for ((path, _, reason), length) in skipped.iter().zip(["17", "300000", "17"]) {
        assert_eq!(path, "long.log");
        assert!(
            reason.contains(&format!("{length} bytes")) && reason.contains("16 bytes"),
            "{reason}"
        );
    }

    // With the default of 64 KiB only the huge line is too long.
    assert_eq!(DEFAULT_MAX_RECORD_BYTES, 64 * 1024);
    let got = read(&archive, &ZipInputSettings::default());
    assert_eq!(got.skipped().len(), 1);
    assert_eq!(got.summary.input.distinct_texts, 5);
}

#[test]
fn a_maximum_record_length_outside_its_range_is_an_analyst_error() {
    let scratch = Scratch::new("range");
    let archive = scratch.write(
        "range.zip",
        &crate_zip(&[("a.log", b"one\n", Pack::Stored)]),
    );
    for max_record_bytes in [0, MAX_RECORD_BYTES + 1] {
        let settings = ZipInputSettings {
            max_record_bytes,
            ..ZipInputSettings::default()
        };
        assert!(
            matches!(
                open_error(&archive, &settings),
                L2dError::InvalidInput { .. }
            ),
            "{max_record_bytes}"
        );
    }
    let settings = ZipInputSettings {
        max_record_bytes: MAX_RECORD_BYTES,
        ..ZipInputSettings::default()
    };
    assert_eq!(read(&archive, &settings).texts(), ["one"]);
}

// --- Memory --------------------------------------------------------------------------------

#[test]
fn a_deduplication_set_that_does_not_fit_is_refused_with_needed_and_available() {
    let scratch = Scratch::new("set");
    let mut content = String::new();
    for index in 0..600_000u32 {
        content.push_str(&format!("u{index}\n"));
    }
    let archive = scratch.write(
        "set.zip",
        &crate_zip(&[("distinct.log", content.as_bytes(), Pack::Deflated)]),
    );
    // 600,000 distinct texts need a set of 2^20 slots; 12 MiB beside the tool's own
    // share do not hold it.
    let limit = 44 * MIB;
    let mut small = budget(Some(limit), None);
    match read_with(&archive, &ZipInputSettings::default(), &mut small) {
        Err(L2dError::Refused { reason }) => {
            assert!(reason.contains("deduplication set"), "{reason}");
            assert!(reason.contains("needs"), "{reason}");
            assert!(reason.contains(&format!("({limit} bytes)")), "{reason}");
            assert!(reason.contains("distinct texts"), "{reason}");
        }
        other => panic!("{:?}", other.map(|read| read.summary.input.distinct_texts)),
    }
    // With room it is read, and the set is what is held at the end.
    let mut roomy = budget(Some(512 * MIB), None);
    let got = read_with(&archive, &ZipInputSettings::default(), &mut roomy).unwrap();
    assert_eq!(got.summary.input.distinct_texts, 600_000);
    assert_eq!(got.summary.input.records, 600_000);
}

#[test]
fn a_record_length_the_memory_limit_cannot_hold_is_refused_before_reading() {
    let scratch = Scratch::new("record-room");
    let archive = scratch.write("room.zip", &crate_zip(&[("a.log", b"one\n", Pack::Stored)]));
    let settings = ZipInputSettings {
        max_record_bytes: MAX_RECORD_BYTES,
        ..ZipInputSettings::default()
    };
    // 37 MiB leave 1 MiB beside the tool's share and the fixed memory of a batch: a
    // record of 1 MiB cannot be parsed in that.
    let mut small = budget(Some(37 * MIB), None);
    match read_with(&archive, &settings, &mut small) {
        Err(L2dError::Refused { reason }) => {
            assert!(reason.contains("maximum record length"), "{reason}");
        }
        other => panic!("{:?}", other.map(|read| read.summary.input.records)),
    }
}
