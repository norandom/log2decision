//! Section Rows that cannot be stored, failures, the record, with its banner; the tests
//! on the plan and the record are in `plan_and_record.rs`, those on a rollback in
//! `rollback.rs`: texts the store cannot hold are taken out and reported by position,
//! logs without a row store nothing, and a batch is the next usable texts.

use super::*;

// ---------------------------------------------------------------------------------------
// Rows that cannot be stored, failures, the record
// ---------------------------------------------------------------------------------------

#[test]
fn texts_the_store_cannot_hold_are_taken_out_and_reported_by_position() {
    let scratch = Scratch::new("skipped");
    let mut encoder = small();
    let mut store = Store::create(&scratch.paths(), "s", encoder.origin()).unwrap();
    let too_long = "y".repeat(MAX_TEXT_BYTES as usize + 1);
    let logs = LogsFrame::from_records(&[
        record("GET /a?b=1", 3),
        record("GET /a?b=\0x", 7),
        record("GET /c?d=2", 8),
        record(&too_long, 11),
        record("GET /e?f=3", 12),
    ])
    .unwrap();
    let report = fill(
        &mut encoder,
        &mut store,
        &logs,
        &mut budget_with(None, None),
    );
    assert_eq!(
        (report.logs, report.encoded, report.added),
        (5, 3, 3),
        "{report:?}"
    );
    assert_eq!(
        report
            .skipped
            .iter()
            .map(|skipped| skipped.position)
            .collect::<Vec<_>>(),
        [7, 11]
    );
    assert!(report.skipped[0].reason.contains("NUL"), "{report:?}");
    assert!(
        report.skipped[1]
            .reason
            .contains(&MAX_TEXT_BYTES.to_string()),
        "{report:?}"
    );
    assert_eq!(encoder.texts_encoded(), 3, "the encoder never saw them");
    assert_eq!(
        stored(&store)
            .iter()
            .map(|row| row.text.as_str())
            .collect::<Vec<_>>(),
        ["GET /a?b=1", "GET /c?d=2", "GET /e?f=3"]
    );
    // The longest text that counts is the longest that is stored.
    assert_eq!(report.longest_text_bytes, 10);
}

#[test]
fn logs_without_a_row_store_nothing_and_ask_nothing_of_the_encoder() {
    let scratch = Scratch::new("empty");
    let mut encoder = small();
    let mut store = Store::create(&scratch.paths(), "s", encoder.origin()).unwrap();
    let report = fill(
        &mut encoder,
        &mut store,
        &LogsFrame::empty(),
        &mut budget_with(None, None),
    );
    assert_eq!(
        (report.logs, report.encoded, report.added, report.adds),
        (0, 0, 0, 0)
    );
    assert!(encoder.calls.is_empty());
    assert!(store.is_empty().unwrap());
}

/// Review finding 2: a text that is left out does not end a batch.
#[test]
fn a_batch_is_the_next_usable_texts_and_the_report_names_the_batches_used() {
    let scratch = Scratch::new("usable");
    let mut encoder = small();
    let mut store = Store::create(&scratch.paths(), "s", encoder.origin()).unwrap();
    let mut records = Vec::new();
    for index in 0..40u64 {
        let text = if index % 5 == 2 {
            format!("GET /n?i={index}\0z")
        } else {
            format!("GET /n?i={index}")
        };
        records.push(record(&text, index + 1));
    }
    let logs = LogsFrame::from_records(&records).unwrap();
    let report = fill(
        &mut encoder,
        &mut store,
        &logs,
        &mut budget_with(None, Some(16)),
    );
    assert_eq!(encoder.calls, [16, 16], "32 usable texts in two batches");
    assert_eq!((report.encoded, report.adds), (32, 2));
    assert_eq!(report.skipped.len(), 8);
    assert_eq!(
        (report.plan.min_rows_used, report.plan.max_rows_used),
        (16, 16)
    );

    // The stored rows are the usable texts in the order of the frame, each with the
    // vector of its own text.
    let usable: Vec<String> = texts_of(&logs)
        .into_iter()
        .filter(|text| !text.contains('\0'))
        .collect();
    let expected = alone(4, 8, InputMode::Payload, &usable);
    let rows = stored(&store);
    assert_eq!(rows.len(), 32);
    for ((row, text), expected) in rows.iter().zip(&usable).zip(&expected) {
        assert_eq!(&row.text, text);
        assert_eq!(row.vector, expected.vector, "{text}");
    }

    // A last batch that is smaller is a batch that was used.
    let mut encoder = small();
    let mut short = Store::create(&scratch.paths(), "short", encoder.origin()).unwrap();
    let report = fill(
        &mut encoder,
        &mut short,
        &part(&logs, 0, 30),
        &mut budget_with(None, Some(16)),
    );
    assert_eq!(encoder.calls, [16, 8], "24 usable texts of 30");
    assert_eq!(
        (report.plan.min_rows_used, report.plan.max_rows_used),
        (8, 16)
    );
}
