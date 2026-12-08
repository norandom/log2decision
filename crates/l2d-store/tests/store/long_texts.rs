//! Long texts (section Memory, whose banner is in `memory`): a text with a NUL or
//! longer than measured is not added, the longest text decides the add's share, and the
//! connection is kept or opened again after a long text.

use super::*;

/// SQLite's text index reads a text up to its first NUL character: the rest would be
/// stored and hashed but could not be searched. Such a text is not stored.
#[test]
fn a_text_with_a_nul_character_is_not_added() {
    let scratch = Scratch::new("nul");
    let paths = scratch.paths();
    let mut store = Store::create(&paths, "s", VectorOrigin::without_release(&identity())).unwrap();
    for (text, at) in [("a\0bcdef\0ghi", 2), ("\0", 1), ("GET /a?x=1\0", 11)] {
        let logs = logs_of(&[
            record("GET /first", Label::Good, None, 1),
            record(text, Label::Bad, None, 1),
            record("GET /third", Label::Good, None, 1),
        ]);
        let error = store
            .add_with(
                &rows(&logs, "a.log", 1),
                VectorOrigin::without_release(&identity()),
                &mut budget_with(None, Some(1)),
            )
            .expect_err("a NUL in the text");
        let detail = invalid_rows(error);
        assert!(detail.contains("row 2"), "{text:?}: {detail}");
        assert!(detail.contains("NUL"), "{text:?}: {detail}");
        assert!(detail.contains(&format!("byte {at}")), "{text:?}: {detail}");
        assert_eq!(store.len().unwrap(), 0, "{text:?}");
    }
    drop(store);
    assert!(dump(&paths.store_path("s")).is_empty());
    assert_fts_consistent(&paths.store_path("s"));
}

/// The memory of the text index grows with the longest text. Above the longest length
/// it was measured for, a text is not stored.
#[test]
fn a_text_longer_than_the_longest_measured_is_not_added() {
    let scratch = Scratch::new("too-long");
    let paths = scratch.paths();
    let mut store = Store::create(&paths, "s", VectorOrigin::without_release(&identity())).unwrap();
    let before = std::fs::read(paths.store_path("s")).unwrap();
    let limit = usize::try_from(MAX_TEXT_BYTES).unwrap();

    let too_long = logs_of(&[
        record("GET /first", Label::Good, None, 1),
        record("GET /second", Label::Good, None, 1),
        record(&"a".repeat(limit + 1), Label::Bad, None, 1),
    ]);
    let mut budget = budget();
    let left = budget.left_bytes();
    let error = store
        .add_with(
            &rows(&too_long, "a.log", 1),
            VectorOrigin::without_release(&identity()),
            &mut budget,
        )
        .expect_err("one byte too many");
    let detail = invalid_rows(error);
    assert!(detail.contains("row 3"), "{detail}");
    assert!(detail.contains(&(limit + 1).to_string()), "{detail}");
    assert!(
        detail.contains(&format!("at most {MAX_TEXT_BYTES} bytes")),
        "{detail}"
    );
    assert_eq!(budget.left_bytes(), left);
    // Refused before anything was written, the short rows included.
    assert_eq!(store.len().unwrap(), 0);
    drop(store);
    assert_eq!(std::fs::read(paths.store_path("s")).unwrap(), before);
}

/// The add's own share of the budget covers its longest text, wherever in the frame it
/// is, and an add whose share does not fit is refused before anything is written.
#[test]
fn the_longest_text_of_the_frame_decides_the_adds_own_share() {
    let scratch = Scratch::new("long-share");
    let paths = scratch.paths();
    let mut store = Store::create(&paths, "s", VectorOrigin::without_release(&identity())).unwrap();
    let before = std::fs::read(paths.store_path("s")).unwrap();

    const LONG: u64 = 100_000;
    let mut records: Vec<LogRecord> = (0..300)
        .map(|index| record(&format!("GET /short/{index}"), Label::Good, None, 1))
        .collect();
    // A repeating text: quick to index, and as long as any other of its length.
    records[200] = record(&"abcdefghij".repeat(10_000), Label::Bad, None, 1);
    let logs = logs_of(&records);
    let frame = rows(&logs, "a.log", 1);
    let text_share = ADD_TEXT_FACTOR * LONG;
    let own = ADD_FIXED_BYTES + text_share;
    assert!(text_share > MIB, "the test assumes a share that matters");

    // A limit that leaves one byte less than the add's own share.
    let mut short = budget_with(Some(32 * MIB + own - 1), None);
    let left = short.left_bytes();
    let error = store
        .add_with(
            &frame,
            VectorOrigin::without_release(&identity()),
            &mut short,
        )
        .expect_err("one byte short");
    let StoreError::Memory(L2dError::Refused { reason }) = &error else {
        panic!("expected a memory refusal, got {error:?}");
    };
    for part in [
        format!("needs {own} bytes"),
        format!("{ADD_FIXED_BYTES} bytes for the database"),
        format!("{text_share} bytes for indexing the longest text"),
        format!("{LONG} bytes, row 201"),
        format!("{} bytes are left", own - 1),
        (32 * MIB + own - 1).to_string(),
    ] {
        assert!(reason.contains(&part), "'{part}' is not in: {reason}");
    }
    assert_eq!(short.left_bytes(), left);
    assert_eq!(store.len().unwrap(), 0);
    assert_eq!(std::fs::read(paths.store_path("s")).unwrap(), before);

    // With room for the share and the batch, the add happens and reports its share.
    let mut enough = budget_with(Some(32 * MIB + own + 4 * MIB), None);
    let report = store
        .add_with(
            &frame,
            VectorOrigin::without_release(&identity()),
            &mut enough,
        )
        .expect("the share and four mebibytes for the rows");
    assert_eq!((report.added, report.repeated), (300, 0));
    assert_eq!(report.longest_text_bytes, LONG);
    assert_eq!(report.held_bytes, own);
    drop(store);
    assert_eq!(
        fts_ids(&paths.store_path("s"), "hijabc"),
        [log_id("a.log", &"abcdefghij".repeat(10_000))]
    );

    // Short texts: the share is the fixed one, to within a few kibibytes.
    let short_logs = three_logs();
    let mut store = Store::open(&paths, "s").unwrap();
    let report = store
        .add_with(
            &rows(&short_logs, "b.log", 1),
            VectorOrigin::without_release(&identity()),
            &mut budget(),
        )
        .unwrap();
    assert_eq!(report.longest_text_bytes, longest_text(&short_logs));
    assert_eq!(
        report.held_bytes,
        ADD_FIXED_BYTES + ADD_TEXT_FACTOR * longest_text(&short_logs)
    );
    assert!(report.held_bytes < ADD_FIXED_BYTES + 64 * 1024);
}

/// Up to `RELEASE_TEXT_BYTES` the store keeps its connection, and with it the table the
/// text index built for the longest text so far. Later adds on the same open store
/// count that text in their own share, until the store is opened anew.
#[test]
fn a_text_the_open_store_still_holds_a_table_for_counts_in_later_adds() {
    let scratch = Scratch::new("still-held");
    let paths = scratch.paths();
    let mut store = Store::create(&paths, "s", VectorOrigin::without_release(&identity())).unwrap();
    assert_eq!(store.retained_bytes(), IDLE_BYTES);

    const EARLIER: u64 = 10_000;
    const { assert!(EARLIER <= RELEASE_TEXT_BYTES) };
    let first = logs_of(&[
        record("GET /first", Label::Good, None, 1),
        record(&"abcdefghij".repeat(1_000), Label::Bad, None, 1),
    ]);
    let report = store
        .add_with(
            &rows(&first, "a.log", 1),
            VectorOrigin::without_release(&identity()),
            &mut budget(),
        )
        .unwrap();
    assert_eq!(report.longest_text_bytes, EARLIER);
    assert_eq!(
        report.held_bytes,
        ADD_FIXED_BYTES + ADD_TEXT_FACTOR * EARLIER
    );
    assert_eq!(store.retained_bytes(), IDLE_BYTES);

    // Short texts only, on the same open store: the earlier text still counts.
    let short = three_logs();
    let own = ADD_FIXED_BYTES + ADD_TEXT_FACTOR * EARLIER;
    let report = store
        .add_with(
            &rows(&short, "b.log", 1),
            VectorOrigin::without_release(&identity()),
            &mut budget(),
        )
        .unwrap();
    assert_eq!(report.longest_text_bytes, longest_text(&short));
    assert_eq!(report.held_bytes, own);

    // And it is named when the share does not fit.
    let mut tight = budget_with(Some(32 * MIB + own - 1), None);
    let error = store
        .add_with(
            &rows(&short, "c.log", 1),
            VectorOrigin::without_release(&identity()),
            &mut tight,
        )
        .expect_err("one byte short");
    let StoreError::Memory(L2dError::Refused { reason }) = &error else {
        panic!("expected a memory refusal, got {error:?}");
    };
    assert!(reason.contains(&format!("needs {own} bytes")), "{reason}");
    assert!(
        reason.contains(&format!("{EARLIER} bytes, indexed by an earlier add")),
        "{reason}"
    );
    assert_eq!(store.len().unwrap(), 5);
    drop(store);

    // A store opened anew holds no such table.
    let mut store = Store::open(&paths, "s").unwrap();
    let report = store
        .add_with(
            &rows(&short, "c.log", 1),
            VectorOrigin::without_release(&identity()),
            &mut budget(),
        )
        .unwrap();
    assert_eq!(
        report.held_bytes,
        ADD_FIXED_BYTES + ADD_TEXT_FACTOR * longest_text(&short)
    );
}

/// Above `RELEASE_TEXT_BYTES` the add ends by opening the connection again, which is
/// the only way the text index gives its table back. The store goes on as before, and
/// later adds are not charged for the long text.
#[test]
fn after_a_text_above_the_release_threshold_the_store_goes_on_with_a_new_connection() {
    let scratch = Scratch::new("reopened");
    let paths = scratch.paths();
    let mut store = Store::create(&paths, "s", VectorOrigin::without_release(&identity())).unwrap();
    let created_at = store.created_at().to_string();

    const LONG: u64 = 100_000;
    const { assert!(LONG > RELEASE_TEXT_BYTES) };
    let long = logs_of(&[
        record("GET /first", Label::Good, Some("/first"), 2),
        record(&"abcdefghij".repeat(10_000), Label::Bad, None, 1),
        record("GET /third", Label::Unknown, None, 3),
    ]);
    let report = store
        .add_with(
            &rows(&long, "a.log", 1),
            VectorOrigin::without_release(&identity()),
            &mut budget(),
        )
        .unwrap();
    assert_eq!((report.added, report.repeated), (3, 0));
    assert_eq!(report.held_bytes, ADD_FIXED_BYTES + ADD_TEXT_FACTOR * LONG);

    // The same store value, still usable in every way.
    assert_eq!(store.retained_bytes(), IDLE_BYTES);
    assert_eq!(store.len().unwrap(), 3);
    assert_eq!(store.identity(), &identity());
    assert_eq!(store.created_at(), created_at);
    assert_eq!(store.require_identity(&identity()), Ok(()));

    // A later add of short texts holds the fixed share and what its own texts need.
    let short = three_logs();
    let report = store
        .add_with(
            &rows(&short, "b.log", 1),
            VectorOrigin::without_release(&identity()),
            &mut budget(),
        )
        .unwrap();
    assert_eq!((report.added, report.repeated), (3, 0));
    assert_eq!(
        report.held_bytes,
        ADD_FIXED_BYTES + ADD_TEXT_FACTOR * longest_text(&short)
    );
    // Repeated ids are still found: the long text again, after the connection changed.
    let report = store
        .add_with(
            &rows(&long, "a.log", 2),
            VectorOrigin::without_release(&identity()),
            &mut budget(),
        )
        .unwrap();
    assert_eq!((report.added, report.repeated), (0, 3));

    // An add that fails after the long text was indexed releases as well, and the store
    // is as it was.
    let before = dump(&paths.store_path("s"));
    let spoiled = logs_of(&[
        record(&"klmnopqrst".repeat(10_000), Label::Bad, None, 1),
        record("GET /zero", Label::Good, None, 0),
    ]);
    let detail = invalid_rows(
        store
            .add_with(
                &rows(&spoiled, "c.log", 1),
                VectorOrigin::without_release(&identity()),
                &mut budget(),
            )
            .unwrap_err(),
    );
    assert!(detail.contains("row 2"), "{detail}");
    assert_eq!(store.retained_bytes(), IDLE_BYTES);
    assert_eq!(dump(&paths.store_path("s")), before);
    let report = store
        .add_with(
            &rows(&short, "d.log", 1),
            VectorOrigin::without_release(&identity()),
            &mut budget(),
        )
        .unwrap();
    assert_eq!(
        report.held_bytes,
        ADD_FIXED_BYTES + ADD_TEXT_FACTOR * longest_text(&short)
    );
    drop(store);

    let stored = dump(&paths.store_path("s"));
    assert_eq!(stored.len(), 9);
    assert_eq!(stored[..6], before[..]);
    // The occurrences of the long frame were added once more: 2 + 2, 1 + 1, 3 + 3.
    assert_eq!(
        stored[..3]
            .iter()
            .map(|row| row.occurrences)
            .collect::<Vec<_>>(),
        [4, 2, 6]
    );
    assert_eq!(
        fts_ids(&paths.store_path("s"), "hijabcdefghija"),
        [log_id("a.log", &"abcdefghij".repeat(10_000))]
    );
    assert!(fts_ids(&paths.store_path("s"), "klmnopqrst").is_empty());
    assert_fts_consistent(&paths.store_path("s"));
    assert_eq!(scratch.store_files(), ["s.db"]);
}
