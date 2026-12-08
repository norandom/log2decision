//! Section The task's done-when, with its banner: the fixture logs are stored under the
//! encoder's identity and runtime release, adding them again only adds their
//! occurrences, and a store of another release or of another encoder is refused, each
//! encoder filling a store of its own.

use super::*;

// ---------------------------------------------------------------------------------------
// The task's done-when
// ---------------------------------------------------------------------------------------

#[test]
fn the_fixture_logs_are_encoded_and_stored_under_the_encoders_identity_and_release() {
    let scratch = Scratch::new("fixture");
    let logs = fixture_logs();
    let mut encoder = small();
    let mut store = Store::create(&scratch.paths(), "fixture", encoder.origin()).unwrap();
    assert_eq!(store.identity(), &encoder.identity);
    assert_eq!(store.runtime_release(), Some(RELEASE));

    let mut budget = budget_with(None, None);
    let report = fill(&mut encoder, &mut store, &logs, &mut budget);
    assert_eq!(
        (report.logs, report.encoded, report.added, report.repeated),
        (169, 169, 169, 0)
    );
    assert!(report.skipped.is_empty());
    assert_eq!(encoder.texts_encoded(), 169);
    assert_eq!(store.len().unwrap(), 169);
    assert_eq!(
        budget.held_bytes(),
        0,
        "the budget holds what it held before"
    );

    // Every log is stored with the vector the encoder gives its text on its own, in the
    // order of the frame, with what the frame says about it.
    let rows = stored(&store);
    let texts = texts_of(&logs);
    let expected = alone(4, 8, InputMode::Payload, &texts);
    assert_eq!(rows.len(), 169);
    for ((row, record), expected) in rows.iter().zip(logs.records()).zip(&expected) {
        assert_eq!(row.text, record.text);
        assert_eq!(row.source, SOURCE);
        assert_eq!(row.occurrences, record.occurrences);
        assert_eq!(row.label, record.label.as_str());
        assert_eq!(row.group, record.group);
        assert_eq!(row.vector, expected.vector, "{}", row.text);
        assert_eq!(row.vector.len(), 4);
        // The three flags are stored as the encoder reports them for the text.
        assert_eq!(row.truncated, expected.input.truncated, "{}", row.text);
        assert_eq!(
            row.text_longer_than_input, expected.input.text_longer_than_input,
            "{}",
            row.text
        );
        assert_eq!(row.empty, expected.input.empty, "{}", row.text);
    }
    // In the payload mode the two flags of requirement 1.5 differ for some logs, and
    // the store keeps them apart.
    assert!(
        rows.iter()
            .any(|row| row.text_longer_than_input && !row.truncated)
    );

    // Both truncation flags of requirement 1.5 and the empty inputs are counted.
    let count = |flag: fn(&TextInput) -> bool| {
        expected.iter().filter(|text| flag(&text.input)).count() as u64
    };
    assert_eq!(report.truncated, count(|input| input.truncated));
    assert_eq!(
        report.longer_than_input,
        count(|input| input.text_longer_than_input)
    );
    assert_eq!(report.empty_inputs, count(|input| input.empty));
    assert!(report.truncated > 0 && report.truncated < report.longer_than_input);
}

#[test]
fn adding_the_same_logs_again_only_adds_their_occurrences() {
    let scratch = Scratch::new("again");
    let logs = fixture_logs();
    let mut encoder = small();
    let mut store = Store::create(&scratch.paths(), "fixture", encoder.origin()).unwrap();
    let mut budget = budget_with(None, None);
    fill(&mut encoder, &mut store, &logs, &mut budget);
    let first = stored(&store);

    let report = fill(&mut encoder, &mut store, &logs, &mut budget);
    assert_eq!(
        (report.logs, report.encoded, report.added, report.repeated),
        (169, 169, 0, 169)
    );
    assert_eq!(store.len().unwrap(), 169);
    let second = stored(&store);
    for (before, after) in first.iter().zip(&second) {
        assert_eq!(after.occurrences, 2 * before.occurrences, "{}", before.text);
        assert_eq!(
            Row {
                occurrences: before.occurrences,
                ..after.clone()
            },
            *before,
            "nothing but the count changed"
        );
    }
}

#[test]
fn a_store_of_another_runtime_release_is_refused_before_anything_is_encoded() {
    let scratch = Scratch::new("release");
    let logs = fixture_logs();
    let mut first = small();
    let mut store = Store::create(&scratch.paths(), "fixture", first.origin()).unwrap();
    let mut budget = budget_with(None, None);
    fill(&mut first, &mut store, &logs, &mut budget);
    let before = file(&store);

    // The same encoder package under another release of the AMD runtime.
    let mut later = stand_in(4, 8, InputMode::Payload, OTHER_RELEASE);
    assert_eq!(later.identity, first.identity);
    let error = encode_into_store(&mut later, &mut store, &logs, SOURCE, &mut budget)
        .expect_err("vectors of another release");
    assert!(
        matches!(
            &*error.cause,
            FillCause::Store(StoreError::ReleaseMismatch { store, given, .. })
                if store.as_deref() == Some(RELEASE) && given.as_deref() == Some(OTHER_RELEASE)
        ),
        "{error}"
    );
    assert_eq!((error.logs, error.encoded), (169, 0));
    let message = error.to_string();
    assert!(
        message.contains(RELEASE) && message.contains(OTHER_RELEASE),
        "{message}"
    );
    assert!(later.calls.is_empty(), "nothing was encoded");
    assert_eq!(file(&store), before, "nothing was stored");
    assert!(matches!(L2dError::from(error), L2dError::Refused { .. }));
    assert_eq!(budget.held_bytes(), 0);
}

#[test]
fn a_store_of_another_encoder_is_refused_and_each_encoder_fills_its_own() {
    let scratch = Scratch::new("encoder");
    let paths = scratch.paths();
    let logs = fixture_logs();
    let mut small = small();
    // Another encoder altogether: six dimensions, twelve bytes, the whole text.
    let mut wide = stand_in(6, 12, InputMode::Whole, RELEASE);
    let mut store = Store::create(&paths, "small", small.origin()).unwrap();
    let mut budget = budget_with(None, None);

    let error = encode_into_store(&mut wide, &mut store, &logs, SOURCE, &mut budget)
        .expect_err("vectors of another encoder");
    assert!(
        matches!(
            &*error.cause,
            FillCause::Store(StoreError::IdentityMismatch { .. })
        ),
        "{error}"
    );
    assert!(wide.calls.is_empty(), "nothing was encoded");
    assert!(store.is_empty().unwrap());

    fill(&mut small, &mut store, &logs, &mut budget);
    let mut wide_store = Store::create(&paths, "wide", wide.origin()).unwrap();
    let report = fill(&mut wide, &mut wide_store, &logs, &mut budget);
    assert_eq!(report.added, 169);
    let rows = stored(&wide_store);
    let expected = alone(6, 12, InputMode::Whole, &texts_of(&logs));
    for (row, expected) in rows.iter().zip(&expected) {
        assert_eq!(row.vector.len(), 6);
        assert_eq!(row.vector, expected.vector);
        assert_eq!(row.truncated, expected.input.truncated);
        assert_eq!(
            row.text_longer_than_input,
            expected.input.text_longer_than_input
        );
        assert_eq!(row.empty, expected.input.empty);
    }
    // In the whole mode the two flags are one.
    assert_eq!(report.truncated, report.longer_than_input);
}
