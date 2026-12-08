//! Tests of section Rows that cannot be stored, failures, the record, whose banner is
//! in `stored_rows.rs`: a late batch of long texts is sized by its own bytes, and the
//! run record takes the batch plan and what was stored.

use super::*;

/// Review finding 1: a batch is sized by the bytes of its own texts, not by the average
/// row of the frame.
#[test]
fn a_late_batch_of_long_texts_is_sized_by_its_own_bytes() {
    let scratch = Scratch::new("tail");
    let paths = scratch.paths();
    let mut records = Vec::new();
    for index in 0..2048u64 {
        records.push(record(&format!("GET /s?i={index}"), index + 1));
    }
    for index in 0..24u64 {
        records.push(record(
            &format!("GET /l?i={index}&{}", "x".repeat(200_000)),
            5000 + index,
        ));
    }
    let logs = LogsFrame::from_records(&records).unwrap();
    let frame_bytes = logs.frame().estimated_size() as u64;
    let longest = texts_of(&logs).iter().map(String::len).max().unwrap() as u64;
    // What is held before a batch: the tool's own share, the caller's frame, the open
    // store and the store's share of an add.
    let held = l2d_core::memory::PROCESS_BASELINE_BYTES
        + frame_bytes
        + l2d_store::IDLE_BYTES
        + ADD_FIXED_BYTES
        + ADD_TEXT_FACTOR * longest;

    // 4 MiB are left for a batch: the 1,024 short texts of a batch fit, the 24 long ones
    // (4.8 MB) do not fit as one batch, twelve of them do.
    let mut encoder = small();
    let mut store = Store::create(&paths, "cut", encoder.origin()).unwrap();
    let mut budget = budget_with(Some(held + 4 * MIB), Some(1024));
    budget.hold(frame_bytes);
    let report = encode_into_store(&mut encoder, &mut store, &logs, SOURCE, &mut budget)
        .unwrap_or_else(|error| panic!("calls {:?}: {error}", encoder.calls));
    assert_eq!(encoder.calls, [1024, 1024, 12, 12]);
    assert_eq!((report.encoded, report.added, report.adds), (2072, 2072, 4));
    assert_eq!(
        (report.plan.min_rows_used, report.plan.max_rows_used),
        (12, 1024),
        "the batches used are reported"
    );
    assert_eq!(report.batches_cut, 1, "the 24 long texts became 12 and 12");
    assert_eq!(store.len().unwrap(), 2072);
    assert_eq!(budget.held_bytes(), frame_bytes);

    // 150 KB are left for a batch: sixteen average rows fit, one long text does not.
    // That is known before the first text is encoded.
    let mut encoder = small();
    let mut store = Store::create(&paths, "refused", encoder.origin()).unwrap();
    let before = file(&store);
    let mut budget = budget_with(Some(held + 150_000), Some(16));
    budget.hold(frame_bytes);
    let error = encode_into_store(&mut encoder, &mut store, &logs, SOURCE, &mut budget)
        .expect_err("one long text does not fit");
    assert!(
        encoder.calls.is_empty(),
        "nothing was encoded: {} calls",
        encoder.calls.len()
    );
    assert!(matches!(&*error.cause, FillCause::Memory(_)), "{error}");
    let message = error.to_string();
    assert!(message.contains("nothing was encoded"), "{message}");
    assert!(
        message.contains(&texts_of(&logs)[2048].len().to_string()) && message.contains("row 2049"),
        "the text that does not fit is named: {message}"
    );
    assert_eq!(file(&store), before);
    assert_eq!(budget.held_bytes(), frame_bytes);
}

#[test]
fn the_run_record_takes_the_batch_plan_and_what_was_stored() {
    let scratch = Scratch::new("record");
    let logs = fixture_logs();
    let mut encoder = small();
    let mut store = Store::create(&scratch.paths(), "fixture", encoder.origin()).unwrap();
    let report = fill(
        &mut encoder,
        &mut store,
        &logs,
        &mut budget_with(None, Some(64)),
    );

    // The record a session's `finish` returns has an object as its settings.
    let mut record = RunRecord {
        kind: RunKind::Encode,
        started_utc: "2026-11-14T10:00:00Z".to_string(),
        duration_ms: 1,
        inputs: Vec::new(),
        settings: serde_json::json!({ "runtime": { "release": RELEASE } }),
        seed: None,
        encoder: Some(encoder.identity.clone()),
        device: None,
        driver_version: None,
        logs_per_second: None,
        placement: None,
    };
    report.record(&store, &mut record).unwrap();
    let settings = &record.settings;
    assert_eq!(
        settings["runtime"]["release"], RELEASE,
        "what was there stays"
    );
    assert_eq!(settings[l2d_core::BATCH_PLAN_KEY]["batch_rows"], 64);
    let stored = &settings["store"];
    assert_eq!(stored["name"], "fixture");
    assert_eq!(stored["runtime_release"], RELEASE);
    assert_eq!(stored["logs"], 169);
    assert_eq!(stored["added"], 169);
    assert_eq!(stored["repeated"], 0);
    assert_eq!(stored["adds"], 3);
    assert_eq!(stored["batches_cut"], 0);
    assert_eq!(stored["skipped"], 0);
    assert_eq!(stored["truncated"], report.truncated);
    assert_eq!(stored["longer_than_input"], report.longer_than_input);
    assert_eq!(stored["empty_inputs"], report.empty_inputs);
    assert_eq!(stored["add_held_bytes"], report.add_held_bytes);
}
