//! Long texts in every run: an open store gives back what a long text took, and one
//! long text among short ones stays within the add's own share; then the section The
//! reopening that fails, with its banner.

use super::*;

/// An open store gives back what a long text took: after the add SQLite holds no more
/// than the store says it retains, and a later add of short texts on the same open
/// store stays within the share it held. (Before the fix the text index kept its table
/// of the long text until the store was dropped, counted by nobody.)
#[test]
fn an_open_store_gives_the_memory_of_a_long_text_back() {
    let one = alone();
    let scratch = Scratch::new(&one, "give-back");
    let paths = scratch.paths();
    let mut store =
        Store::create(&paths, "s", VectorOrigin::without_release(&identity(8))).unwrap();
    let mut budget = roomy_budget();
    let left = budget.left_bytes();

    let long = rows_with_long_texts(Kind::Distinct, 256 * 1024, 1);
    let (first, taken) = measure(&one, || {
        store.add_with(
            &long,
            VectorOrigin::without_release(&identity(8)),
            &mut budget,
        )
    });
    let first = first.expect("the long text is added");
    let idle = one.sqlite_used();
    println!(
        "first add (one text of 256 KiB): SQLite heap peak {:.1} MiB, share held {:.1} MiB; \
         in use afterwards {:.2} MiB, the store says it retains at most {:.2} MiB",
        taken.sqlite_bytes as f64 / MIB,
        first.held_bytes as f64 / MIB,
        idle as f64 / MIB,
        store.retained_bytes() as f64 / MIB,
    );
    assert!(taken.sqlite_bytes <= first.held_bytes);
    assert!(
        idle <= store.retained_bytes(),
        "after the add SQLite holds {idle} bytes; the store says it retains at most {}",
        store.retained_bytes()
    );
    assert!(store.retained_bytes() <= IDLE_BYTES);
    assert_eq!(budget.left_bytes(), left);

    // The same open store, short texts only.
    let (second, taken) = measure(&one, || {
        store.add_with(
            &short_rows("later"),
            VectorOrigin::without_release(&identity(8)),
            &mut budget,
        )
    });
    let second = second.expect("the short texts are added");
    println!(
        "second add on the same open store (300 short texts): SQLite heap peak {:.2} MiB, \
         share held {:.2} MiB; in use afterwards {:.2} MiB",
        taken.sqlite_bytes as f64 / MIB,
        second.held_bytes as f64 / MIB,
        one.sqlite_used() as f64 / MIB,
    );
    assert!(second.held_bytes < ADD_FIXED_BYTES + 64 * 1024);
    assert!(
        taken.sqlite_bytes <= second.held_bytes,
        "the second add took {} bytes of SQLite's heap and held {}",
        taken.sqlite_bytes,
        second.held_bytes
    );
    assert!(one.sqlite_used() <= store.retained_bytes());
    assert_eq!(store.len().unwrap(), 501);

    // A failed add gives back as well: the long text is indexed, then the last row fails.
    let logs = LogsFrame::from_records(&[
        LogRecord {
            text: long_text(Kind::Distinct, 256 * 1024, 77),
            label: Label::Good,
            group: None,
            first_position: 1,
            occurrences: 1,
        },
        LogRecord {
            text: "the vector of this row is not finite".to_string(),
            label: Label::Good,
            group: None,
            first_position: 2,
            occurrences: 1,
        },
    ])
    .unwrap();
    let mut vectors = vectors_of(&logs, 8);
    *vectors.last_mut().unwrap() = f32::INFINITY;
    let spoiled = rows_frame(&logs, "spoiled", &vectors, 8, &[LogFlags::default(); 2]).unwrap();
    assert!(matches!(
        store.add_with(
            &spoiled,
            VectorOrigin::without_release(&identity(8)),
            &mut budget
        ),
        Err(StoreError::InvalidRows { .. })
    ));
    assert!(
        one.sqlite_used() <= store.retained_bytes(),
        "after the failed add SQLite holds {} bytes",
        one.sqlite_used()
    );
    assert_eq!(store.len().unwrap(), 501);

    drop(store);
    assert_eq!(one.sqlite_used(), 0);
    assert_fts_consistent(&paths.store_path("s"));
}

/// One long text among short ones: the text index builds a whole text in memory, so
/// SQLite's heap follows the longest text, not the average. The add's own share of the
/// budget covers it, where the fixed share alone would not.
#[test]
fn a_long_text_among_short_ones_stays_within_the_adds_own_share() {
    let one = alone();
    for (kind, bytes) in [(Kind::Noisy, 256 * 1024), (Kind::Distinct, 256 * 1024)] {
        let rows = rows_with_long_texts(kind, bytes, 1);
        let scratch = Scratch::new(&one, "long-row");
        let paths = scratch.paths();
        let mut store =
            Store::create(&paths, "s", VectorOrigin::without_release(&identity(8))).unwrap();
        let mut budget = roomy_budget();
        let (report, taken) = measure(&one, || {
            store.add_with(
                &rows,
                VectorOrigin::without_release(&identity(8)),
                &mut budget,
            )
        });
        let report = report.expect("the rows are added");
        drop(store);
        println!(
            "{kind:?}, one text of {bytes} bytes among 200 short: SQLite heap peak {:.1} MiB, \
             own share {:.1} MiB, with one batch {:.1} MiB",
            taken.sqlite_bytes as f64 / MIB,
            report.held_bytes as f64 / MIB,
            asked(&report) as f64 / MIB,
        );
        assert_eq!(report.added, 201);
        assert_eq!(report.longest_text_bytes, bytes as u64);
        assert!(
            taken.sqlite_bytes > ADD_FIXED_BYTES,
            "the test is meant for a text that the fixed share does not cover; SQLite took {}",
            taken.sqlite_bytes
        );
        assert!(
            taken.sqlite_bytes <= report.held_bytes,
            "SQLite took {} bytes; the add held {} of the budget",
            taken.sqlite_bytes,
            report.held_bytes
        );
        assert_fts_consistent(&paths.store_path("s"));
    }
}

// ---------------------------------------------------------------------------------------
// The reopening that fails (follow-up of the 1.8 review)
// ---------------------------------------------------------------------------------------

/// After an add that indexed a long text the store opens its connection again. When
/// that fails the add stands, the store goes on with the connection it has, says what
/// that connection keeps, counts the long text in the share of later adds, and gives
/// the memory back with the first add after which the file opens again.
#[test]
fn a_reopening_that_fails_leaves_the_add_standing_and_what_is_kept_counted() {
    let one = alone();
    let scratch = Scratch::new(&one, "reopen-fails");
    let paths = scratch.paths();
    let path = paths.store_path("s");
    let mut store =
        Store::create(&paths, "s", VectorOrigin::without_release(&identity(8))).unwrap();
    let mut budget = roomy_budget();
    let left = budget.left_bytes();

    // Another connection gives the file a format number this tool does not open.
    let set_format = |format: u32| {
        Connection::open_with_flags(&path, OpenFlags::SQLITE_OPEN_READ_WRITE)
            .unwrap()
            .pragma_update(None, "user_version", format)
            .unwrap();
    };
    set_format(SCHEMA_VERSION + 1);

    let long = rows_with_long_texts(Kind::Distinct, 256 * 1024, 1);
    let first = store
        .add_with(
            &long,
            VectorOrigin::without_release(&identity(8)),
            &mut budget,
        )
        .expect("the add stands although the store could not be opened again");
    assert_eq!((first.added, first.repeated), (201, 0));
    assert_eq!(budget.left_bytes(), left);
    let longest = first.longest_text_bytes;
    assert!(longest > RELEASE_TEXT_BYTES);
    assert!(matches!(
        Store::open(&paths, "s"),
        Err(StoreError::Failed { .. })
    ));

    // The store says what its connection keeps, and that covers what SQLite holds.
    let kept = IDLE_BYTES + RETAINED_TEXT_FACTOR * longest;
    assert_eq!(store.retained_bytes(), kept);
    let used = one.sqlite_used();
    println!(
        "after the add whose reopening failed: SQLite holds {:.2} MiB, the store says it \
         retains {:.2} MiB",
        used as f64 / MIB,
        kept as f64 / MIB
    );
    assert!(
        used > IDLE_BYTES,
        "the table of the text index was given back after all ({used} bytes in use): the \
         reopening did not fail"
    );
    assert!(used <= kept);

    // A search counts what the connection keeps above the idle level in its own
    // share, and is refused one byte short of it.
    let explained = store.explain(&Filter::default()).unwrap();
    let kept_more = RETAINED_TEXT_FACTOR * longest;
    assert_eq!(explained.held_bytes, SEARCH_FIXED_BYTES + kept_more);
    let queries = query_vectors(1, 8);
    let limit = (32 << 20) + explained.held_bytes;
    let mut short = fixed_budget(Some(limit - 1), None);
    for error in [
        store
            .text_search_with(&Filter::default(), 10, &mut short)
            .unwrap_err(),
        store
            .matching_with(&Filter::default(), 10, &mut short)
            .unwrap_err(),
        store
            .nearest_with(
                &queries,
                VectorOrigin::without_release(&identity(8)),
                3,
                &Filter::default(),
                &mut short,
            )
            .unwrap_err(),
    ] {
        let StoreError::Memory(L2dError::Refused { reason }) = &error else {
            panic!("expected a memory refusal, got {error:?}");
        };
        // The nearest search names a larger total: it holds its best hits as well.
        assert!(reason.contains(&kept_more.to_string()), "{reason}");
        assert!(reason.contains("still keeps"), "{reason}");
    }
    let mut enough = fixed_budget(Some(limit + (1 << 20)), None);
    assert_eq!(
        store
            .text_search_with(&Filter::default(), 10, &mut enough)
            .unwrap()
            .height(),
        10
    );
    let found = store
        .nearest_with(
            &queries,
            VectorOrigin::without_release(&identity(8)),
            3,
            &Filter::default(),
            &mut enough,
        )
        .unwrap();
    assert!(found.held_bytes >= explained.held_bytes);
    assert!(one.sqlite_used() <= kept);

    // It stays usable, and the long text stays counted in the share of the next add,
    // which tries again and fails again.
    assert_eq!(store.len().unwrap(), 201);
    let second = store
        .add_with(
            &short_rows("second"),
            VectorOrigin::without_release(&identity(8)),
            &mut budget,
        )
        .expect("the store takes adds on the connection it kept");
    assert_eq!((second.added, second.repeated), (300, 0));
    assert_eq!(
        second.held_bytes,
        ADD_FIXED_BYTES + ADD_TEXT_FACTOR * longest
    );
    assert_eq!(store.retained_bytes(), kept);
    assert!(one.sqlite_used() <= kept);
    assert_eq!(budget.left_bytes(), left);

    // The file is right again: the next add still counts the text, because the table is
    // there while it runs, and ends by opening the store again.
    set_format(SCHEMA_VERSION);
    let third = store
        .add_with(
            &short_rows("third"),
            VectorOrigin::without_release(&identity(8)),
            &mut budget,
        )
        .unwrap();
    assert_eq!(
        third.held_bytes,
        ADD_FIXED_BYTES + ADD_TEXT_FACTOR * longest
    );
    assert_eq!(store.retained_bytes(), IDLE_BYTES);
    let used = one.sqlite_used();
    assert!(
        used <= IDLE_BYTES,
        "after the reopening SQLite still holds {used} bytes"
    );
    assert_eq!(
        store.explain(&Filter::default()).unwrap().held_bytes,
        SEARCH_FIXED_BYTES
    );
    let fourth = store
        .add_with(
            &short_rows("fourth"),
            VectorOrigin::without_release(&identity(8)),
            &mut budget,
        )
        .unwrap();
    assert!(fourth.held_bytes < ADD_FIXED_BYTES + 64 * 1024);
    assert_eq!(store.len().unwrap(), 201 + 900);

    drop(store);
    assert_eq!(one.sqlite_used(), 0);
    assert_fts_consistent(&path);
}
