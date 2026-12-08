//! Section Memory (requirement 12), with its banner: the stored rows do not depend on
//! the batches, a batch is planned by what the fill holds and what the add asks per
//! row, the add's share is checked before anything is encoded, and so is that of one
//! long text.

use super::*;

// ---------------------------------------------------------------------------------------
// Memory (requirement 12)
// ---------------------------------------------------------------------------------------

#[test]
fn encoding_and_adding_run_in_batches_and_the_stored_rows_do_not_depend_on_them() {
    let scratch = Scratch::new("batches");
    let paths = scratch.paths();
    let logs = fixture_logs();

    let mut whole = small();
    let mut one = Store::create(&paths, "one", whole.origin()).unwrap();
    let report = fill(&mut whole, &mut one, &logs, &mut budget_with(None, None));
    assert_eq!(report.adds, 1);
    assert_eq!(whole.calls, [169]);

    let mut batched = small();
    let mut many = Store::create(&paths, "many", batched.origin()).unwrap();
    let mut budget = budget_with(None, Some(16));
    let report = fill(&mut batched, &mut many, &logs, &mut budget);
    assert_eq!(report.adds, 11, "ten batches of 16 and one of 9");
    assert_eq!(batched.calls, [16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 9]);
    assert_eq!((report.added, report.repeated), (169, 0));
    assert_eq!(report.plan.batch_rows, 16);
    assert_eq!(report.plan.max_rows_used, 16);
    assert_eq!(report.plan.min_rows_used, 9, "the last batch was one too");
    assert!(report.plan.overridden);
    assert_eq!(budget.held_bytes(), 0);

    assert_eq!(stored(&many), stored(&one));
}

#[test]
fn a_batch_is_planned_with_what_the_fill_holds_and_what_the_add_asks_per_row() {
    let scratch = Scratch::new("row-bytes");
    let logs = fixture_logs();
    let mut encoder = small();
    let mut store = Store::create(&scratch.paths(), "s", encoder.origin()).unwrap();
    let report = fill(
        &mut encoder,
        &mut store,
        &logs,
        &mut budget_with(None, None),
    );

    let logs_row = (logs.frame().estimated_size() as u64).div_ceil(169);
    assert_eq!(
        report.plan.bytes_per_row,
        fill_row_bytes(4, SOURCE.len() as u64, logs_row)
    );
    // Three copies of a vector are in memory while a batch is added: the encoder's
    // output, the frame's column and the store's.
    assert_eq!(
        fill_row_bytes(128, 10, 100) - fill_row_bytes(4, 10, 100),
        3 * 4 * 124
    );
    assert!(fill_row_bytes(4, 0, 0) >= l2d_store::ADD_ROW_BYTES);
    // The share the store holds for an add, as its report says.
    let longest = texts_of(&logs).iter().map(String::len).max().unwrap() as u64;
    assert_eq!(report.longest_text_bytes, longest);
    assert_eq!(
        report.add_held_bytes,
        ADD_FIXED_BYTES + ADD_TEXT_FACTOR * longest
    );
}

#[test]
fn the_adds_share_is_checked_before_anything_is_encoded() {
    let scratch = Scratch::new("share");
    let logs = fixture_logs();
    let mut encoder = small();
    let mut store = Store::create(&scratch.paths(), "s", encoder.origin()).unwrap();
    let before = file(&store);

    // 8 MiB are left for data: less than the 16 MiB an add holds for the database.
    let mut budget = budget_with(Some(40 * MIB), None);
    let error = encode_into_store(&mut encoder, &mut store, &logs, SOURCE, &mut budget)
        .expect_err("the add would not fit");
    assert!(matches!(&*error.cause, FillCause::Memory(_)), "{error}");
    let message = error.to_string();
    assert!(message.contains("nothing was encoded"), "{message}");
    assert!(message.contains("record"), "{message}");
    assert!(encoder.calls.is_empty());
    assert_eq!(file(&store), before);
    assert_eq!(budget.held_bytes(), 0);
    assert!(matches!(L2dError::from(error), L2dError::Refused { .. }));

    // What the caller holds counts: the same logs fit an empty budget of 64 MiB and do
    // not fit when the caller holds 50 MiB of it already.
    let mut budget = budget_with(Some(96 * MIB), None);
    budget.hold(50 * MIB);
    let error = encode_into_store(&mut encoder, &mut store, &logs, SOURCE, &mut budget)
        .expect_err("the caller's frames leave too little");
    assert!(matches!(&*error.cause, FillCause::Memory(_)), "{error}");
    assert_eq!(budget.held_bytes(), 50 * MIB, "the caller's figure is back");
    assert!(encoder.calls.is_empty());

    let mut budget = budget_with(Some(96 * MIB), None);
    fill(&mut encoder, &mut store, &logs, &mut budget);
}

#[test]
fn a_long_text_is_refused_by_its_share_before_anything_is_encoded() {
    let scratch = Scratch::new("long");
    let mut encoder = small();
    let mut store = Store::create(&scratch.paths(), "s", encoder.origin()).unwrap();
    // 512 KiB of text: the add holds 16 MiB + 192 x 512 KiB = 112 MiB.
    let long = format!("GET /a?{}", "x".repeat(512 * 1024));
    let logs = LogsFrame::from_records(&[record("GET /a?b=1", 1), record(&long, 2)]).unwrap();
    let mut budget = budget_with(Some(128 * MIB), None);
    let error = encode_into_store(&mut encoder, &mut store, &logs, SOURCE, &mut budget)
        .expect_err("the long text's share does not fit 96 MiB");
    assert!(matches!(&*error.cause, FillCause::Memory(_)), "{error}");
    let message = error.to_string();
    assert!(
        message.contains(&long.len().to_string()),
        "the longest text is named: {message}"
    );
    assert!(encoder.calls.is_empty());
    assert!(store.is_empty().unwrap());

    let mut budget = budget_with(Some(256 * MIB), None);
    let report = fill(&mut encoder, &mut store, &logs, &mut budget);
    assert_eq!(report.added, 2);
    assert_eq!(report.longest_text_bytes, long.len() as u64);
}
