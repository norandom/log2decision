//! Tests of section Rows that cannot be stored, failures, the record, whose banner is
//! in `stored_rows.rs`: a failure, a memory refusal or a store error in a later batch
//! rolls the whole fill back; with `hits_for` and `budget_that_runs_dry`, which only
//! these tests use.

use super::*;

fn hits_for(store: &Store, phrase: &str) -> usize {
    let filter = Filter {
        contains: vec![phrase.to_string()],
        ..Filter::default()
    };
    store.text_search(&filter, usize::MAX).unwrap().height()
}

/// Owner decision B of 2026-11-14: a fill is all or nothing.
#[test]
fn a_failure_in_a_later_batch_rolls_the_whole_fill_back_and_a_rerun_is_a_clean_fill() {
    let scratch = Scratch::new("failure");
    let paths = scratch.paths();
    let logs = fixture_logs();
    let texts = texts_of(&logs);
    // A log of the first batches whose text is in none of the 40 stored before.
    let probe = texts[..100]
        .iter()
        .find(|text| {
            let folded = text.to_lowercase();
            !texts[100..140]
                .iter()
                .any(|stored| stored.to_lowercase().contains(&folded))
        })
        .expect("one of the first hundred logs is unlike the forty")
        .clone();
    let mut budget = budget_with(None, Some(16));

    // A store that holds 40 of the logs already.
    let mut encoder = small();
    let mut store = Store::create(&paths, "s", encoder.origin()).unwrap();
    fill(&mut encoder, &mut store, &part(&logs, 100, 40), &mut budget);
    let rows_before = stored(&store);
    let file_before = file(&store);
    assert_eq!(rows_before.len(), 40);
    assert_eq!(hits_for(&store, &probe), 0, "the first log is not there");

    // The ninth batch fails: eight batches (128 logs: 100 new ones and 28 that are
    // stored already) were encoded and added before it.
    let mut failing = small();
    failing.fail_at = Some(8);
    let error = encode_into_store(&mut failing, &mut store, &logs, SOURCE, &mut budget)
        .expect_err("the ninth batch fails");
    assert!(
        matches!(
            &*error.cause,
            FillCause::Encoder(EncoderError::Failed { .. })
        ),
        "{error}"
    );
    assert_eq!(failing.calls.len(), 9);
    assert_eq!(
        (error.logs, error.encoded),
        (169, 128),
        "eight batches were encoded for nothing"
    );
    let message = error.to_string();
    assert!(message.contains("call 8 failed"), "{message}");
    assert!(message.contains("rolled back"), "{message}");
    assert!(
        message.contains("nothing of these 169 logs was stored"),
        "{message}"
    );
    assert!(
        !message.contains("stay stored") && !message.contains("second time"),
        "{message}"
    );
    let as_tool_error = L2dError::from(error);
    assert!(
        matches!(&as_tool_error, L2dError::Runtime { detail } if detail.contains("rolled back")),
        "{as_tool_error}"
    );

    // The store is as before: the rows, their occurrences, the text index, the file.
    assert_eq!(store.len().unwrap(), 40);
    assert_eq!(stored(&store), rows_before);
    assert_eq!(
        hits_for(&store, &probe),
        0,
        "the text index has no new text"
    );
    assert_eq!(file(&store), file_before, "the file is as it was");
    assert_eq!(budget.held_bytes(), 0);

    // So a rerun is safe: it gives the store that a fill without a failure gives.
    let mut again = small();
    let report = fill(&mut again, &mut store, &logs, &mut budget);
    assert_eq!((report.added, report.repeated), (129, 40));
    let mut clean_encoder = small();
    let mut clean = Store::create(&paths, "clean", clean_encoder.origin()).unwrap();
    fill(
        &mut clean_encoder,
        &mut clean,
        &part(&logs, 100, 40),
        &mut budget,
    );
    fill(&mut clean_encoder, &mut clean, &logs, &mut budget);
    assert_eq!(stored(&store), stored(&clean));
    assert_eq!(hits_for(&store, &probe), hits_for(&clean, &probe));
    assert!(hits_for(&store, &probe) >= 1);

    // A failure in the first batch: the same, on an empty store.
    let mut encoder = small();
    encoder.fail_at = Some(0);
    let mut empty = Store::create(&paths, "empty", encoder.origin()).unwrap();
    let error = encode_into_store(&mut encoder, &mut empty, &logs, SOURCE, &mut budget)
        .expect_err("the first batch fails");
    assert!(error.to_string().contains("nothing"), "{error}");
    assert!(empty.is_empty().unwrap());
}

/// A budget whose free-memory reading falls to `low` bytes after `readings` readings.
fn budget_that_runs_dry(batch_rows: u64, readings: u32, low: u64) -> MemoryBudget {
    let settings = MemorySettings {
        max_batch_rows: Some(batch_rows),
        ..MemorySettings::default()
    };
    let mut read = 0u32;
    MemoryBudget::observe_with(&settings, move || {
        read += 1;
        Ok(if read > readings { low } else { 8 * GIB })
    })
    .expect("the budget is usable")
}

/// Owner decision B: whatever stops a fill, the store is as before.
#[test]
fn a_memory_refusal_or_a_store_error_in_a_later_batch_rolls_the_fill_back_too() {
    let scratch = Scratch::new("later");
    let paths = scratch.paths();
    let logs = fixture_logs();
    let mut encoder = small();
    let mut store = Store::create(&paths, "s", encoder.origin()).unwrap();
    fill(
        &mut encoder,
        &mut store,
        &part(&logs, 100, 40),
        &mut budget_with(None, None),
    );
    let rows_before = stored(&store);
    let file_before = file(&store);

    // The free memory is gone after a few batches: the budget refuses the next one.
    let mut encoder = small();
    let mut budget = budget_that_runs_dry(16, 8, 1024);
    let error = encode_into_store(&mut encoder, &mut store, &logs, SOURCE, &mut budget)
        .expect_err("no memory is free for a later batch");
    assert!(
        matches!(
            &*error.cause,
            FillCause::Memory(_) | FillCause::Store(StoreError::Memory(_))
        ),
        "{error}"
    );
    assert!(
        error.encoded >= 16 && error.encoded < 169,
        "batches were encoded before it: {}",
        error.encoded
    );
    assert!(error.to_string().contains("rolled back"), "{error}");
    assert!(matches!(L2dError::from(error), L2dError::Refused { .. }));
    assert_eq!(stored(&store), rows_before);
    assert_eq!(file(&store), file_before);
    assert_eq!(budget.held_bytes(), 0);

    // The store refuses the rows of a later batch: a vector with a value that is not a
    // number.
    let mut encoder = small();
    encoder.spoil_at = Some(3);
    let mut budget = budget_with(None, Some(16));
    let error = encode_into_store(&mut encoder, &mut store, &logs, SOURCE, &mut budget)
        .expect_err("the store does not take the fourth batch");
    assert!(
        matches!(
            &*error.cause,
            FillCause::Store(StoreError::InvalidRows { .. })
        ),
        "{error}"
    );
    assert_eq!(error.encoded, 64, "the batch the store refused was encoded");
    assert!(error.to_string().contains("rolled back"), "{error}");
    assert_eq!(stored(&store), rows_before);
    assert_eq!(file(&store), file_before);
    assert_eq!(budget.held_bytes(), 0);

    // And the store takes a fill after both.
    let mut encoder = small();
    let report = fill(&mut encoder, &mut store, &logs, &mut budget);
    assert_eq!((report.added, report.repeated), (129, 40));
}
