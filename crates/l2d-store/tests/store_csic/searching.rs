//! Searching (task 1.9): the lower-case copy of a text, searches and phrase searches
//! stay within what they hold or ask of the budget, and, on request, what the text
//! index takes for the phrases of a search.

use super::*;

// ---------------------------------------------------------------------------------------
// Searching (task 1.9)
// ---------------------------------------------------------------------------------------

/// `rows` request lines, every other one bad, over seven groups.
fn search_logs(rows: u64) -> LogsFrame {
    let records: Vec<LogRecord> = (0..rows)
        .map(|index| LogRecord {
            text: format!(
                "GET http://localhost:8080/tienda1/publico/anadir.jsp?id={index}&nombre={}",
                long_text(Kind::Noisy, 40, index + 3)
            ),
            label: if index % 2 == 0 {
                Label::Bad
            } else {
                Label::Good
            },
            group: Some(format!("/tienda1/{}", index % 7)),
            first_position: index + 1,
            occurrences: 1,
        })
        .collect();
    LogsFrame::from_records(&records).unwrap()
}

/// The lower-case copy of a text that is compared ignoring case is allocated once and
/// stays within what the share counts for it, twice the bytes of the longest stored
/// text: a text of `Ⱥ` (U+023A, two bytes), whose lower-case form has three bytes, and
/// a text of four-byte characters, each exactly as long as a store takes.
#[test]
fn the_lower_case_copy_of_a_text_stays_within_what_is_held_for_it() {
    let one = alone();
    let scratch = Scratch::new(&one, "lower-case");
    let longest = usize::try_from(MAX_TEXT_BYTES).unwrap();
    for (name, unit, grows) in [("stroke", "\u{23A}", 3), ("emoji", "\u{1F600}", 2)] {
        let text = repeated(unit, longest);
        assert_eq!(text.len(), longest);
        let store = store_with_long_text(&scratch, name, &text);
        // Two characters: answered by reading every text, each of which is lowered.
        let filter = phrase(&unit.repeat(2));
        let explained = store.explain(&filter).unwrap();
        assert!(!explained.text_index);
        let copy_share = 2 * MAX_TEXT_BYTES;
        assert_eq!(
            explained.held_bytes,
            SEARCH_FIXED_BYTES
                + TEXT_READ_FACTOR * MAX_TEXT_BYTES
                + l2d_store::fold(&unit.repeat(2)).len() as u64
        );
        let mut budget = roomy_budget();
        let (matching, taken) = measure(&one, || {
            store.matching_with(&filter, usize::MAX, &mut budget)
        });
        assert_eq!(matching.expect("the logs are counted").rows, 1);
        let copy = l2d_store::fold(&text).len() as u64;
        println!(
            "1 MiB of U+{:04X}: the lower-case copy has {:.2} MiB; Rust heap peak {:.2} MiB of \
             the {:.2} MiB counted for it; SQLite heap peak {:.2} MiB; held {:.2} MiB",
            u32::from(unit.chars().next().unwrap()),
            copy as f64 / MIB,
            taken.rust_bytes as f64 / MIB,
            copy_share as f64 / MIB,
            taken.sqlite_bytes as f64 / MIB,
            explained.held_bytes as f64 / MIB,
        );
        assert_eq!(copy, MAX_TEXT_BYTES * grows / 2);
        // One allocation of exactly the copy, and little beside it.
        assert!(taken.rust_bytes >= copy && taken.rust_bytes <= copy + 64 * 1024);
        assert!(taken.rust_bytes <= copy_share);
        assert!(taken.sqlite_bytes + taken.rust_bytes <= explained.held_bytes);
        // The other ways of searching, and phrases that go through the index.
        for (what, filter) in [
            ("two characters", filter.clone()),
            ("sixteen characters", phrase(&unit.repeat(16))),
        ] {
            assert_phrase_search_within(&one, &format!("1 MiB of {name}, {what}"), &store, &filter);
        }
        drop(store);
        assert_eq!(one.sqlite_used(), 0);
    }
}

/// Searches stay within what they ask of the budget (requirement 12.9), hand the
/// budget back, and leave an open store at its idle level.
#[test]
fn a_search_takes_no_more_memory_than_it_asks_of_the_budget() {
    let one = alone();
    let scratch = Scratch::new(&one, "search-heap");
    let paths = scratch.paths();
    const DIMENSION: u16 = 64;
    const ROWS: u64 = 4_000;
    let logs = search_logs(ROWS);
    let mut store = Store::create(
        &paths,
        "s",
        VectorOrigin::without_release(&identity(DIMENSION)),
    )
    .unwrap();
    let mut budget = roomy_budget();
    store
        .add_with(
            &rows_of(&logs, "search", DIMENSION),
            VectorOrigin::without_release(&identity(DIMENSION)),
            &mut budget,
        )
        .unwrap();
    drop(logs);
    let left = budget.left_bytes();
    let idle = |what: &str| {
        let used = one.sqlite_used();
        assert_eq!(store.retained_bytes(), IDLE_BYTES);
        assert!(
            used <= IDLE_BYTES,
            "{what}: SQLite holds {used} bytes; an idle store keeps at most {IDLE_BYTES}"
        );
    };
    idle("after the add");

    let queries = query_vectors(5, DIMENSION);
    let exact = Filter {
        case_exact: true,
        ..phrase("anadir.jsp?id=12")
    };
    let cases: [(&str, Filter, Option<u64>); 6] = [
        ("nearest, all logs", Filter::default(), None),
        ("nearest, batches of 1,024", Filter::default(), Some(1_024)),
        ("nearest, batches of 100", Filter::default(), Some(100)),
        ("nearest, a phrase through the index", phrase("ID=12"), None),
        ("nearest, a case-exact phrase", exact.clone(), None),
        ("nearest, a short phrase by a scan", phrase("=7"), None),
    ];
    for (what, filter, batch_rows) in &cases {
        let mut budget = fixed_budget(None, *batch_rows);
        let left = budget.left_bytes();
        let (found, taken) = measure(&one, || {
            store.nearest_with(
                &queries,
                VectorOrigin::without_release(&identity(DIMENSION)),
                10,
                filter,
                &mut budget,
            )
        });
        let found = found.expect("the nearest logs are found");
        assert!(found.candidates > 0, "{what}");
        assert_nearest_within(what, &store, filter, &found, ROWS, &taken);
        assert_eq!(budget.left_bytes(), left);
        drop(found);
        idle(what);
    }

    let bad = Filter {
        label: Some(Label::Bad),
        ..Filter::default()
    };
    for (what, filter, limit) in [
        ("export, all logs", &Filter::default(), None),
        ("export, one label", &bad, None),
        ("export, a phrase", &phrase("id=12"), None),
        (
            "text search, a phrase, 50 rows",
            &phrase("nombre="),
            Some(50),
        ),
        ("text search, case-exact", &exact, Some(usize::MAX)),
        (
            "text search, a short phrase by a scan",
            &phrase("=7"),
            Some(usize::MAX),
        ),
    ] {
        let frame = read_within(&one, what, &store, filter, limit, &mut budget);
        assert!(frame.height() > 0, "{what}");
        assert_eq!(budget.left_bytes(), left);
        drop(frame);
        idle(what);
    }
    drop(store);
    assert_eq!(one.sqlite_used(), 0);
}

/// Requirement 12.9 where it is hardest: a phrase that occurs in a long text that
/// repeats itself. The text index reads, for that log, the list of all places of
/// every trigram it is given, and each list is as long as the text. The store's
/// longest text is exactly the longest a store takes (the worst case: the buffers
/// double just there), a run of one character and a cycle of three; every search
/// stays within what it held, and is refused up front one byte short of it.
#[test]
fn a_phrase_search_over_a_long_repetitive_text_stays_within_what_it_holds() {
    let one = alone();
    let scratch = Scratch::new(&one, "repetitive");
    let longest = usize::try_from(MAX_TEXT_BYTES).unwrap();
    let mut worst = 0.0f64;
    for (name, unit) in [("run", "a"), ("cycle", "abc")] {
        let text = repeated(unit, longest);
        let store = store_with_long_text(&scratch, name, &text);
        assert_eq!(store.longest_text_bytes().unwrap(), MAX_TEXT_BYTES);
        assert!(one.sqlite_used() <= IDLE_BYTES);
        for (what, filter) in phrase_filters(&text) {
            let what = format!("1 MiB of '{unit}', {what}");
            worst = worst.max(assert_phrase_search_within(&one, &what, &store, &filter));
        }

        // What is held, and the refusal one byte short of it.
        let filter = phrase(&text[..16].to_uppercase());
        let explained = store.explain(&filter).unwrap();
        // The three pieces of the phrase are one and the same: given once.
        assert_eq!(explained.index_pieces.len(), 1);
        assert_eq!(explained.longest_text_bytes, MAX_TEXT_BYTES);
        let index_share = 4 * PHRASE_BYTE_BYTES + INDEX_TEXT_FACTOR * 4 * MAX_TEXT_BYTES;
        // With the lower-case copy of the phrase, 16 bytes.
        let text_share = TEXT_READ_FACTOR * MAX_TEXT_BYTES + 16;
        assert_eq!(
            explained.held_bytes,
            SEARCH_FIXED_BYTES + text_share + index_share
        );
        let limit = (32 << 20) + explained.held_bytes;
        let queries = query_vectors(1, 8);
        let mut short = fixed_budget(Some(limit - 1), None);
        let left = short.left_bytes();
        for error in [
            store
                .matching_with(&filter, usize::MAX, &mut short)
                .unwrap_err(),
            store
                .text_search_with(&filter, usize::MAX, &mut short)
                .unwrap_err(),
            store
                .nearest_with(
                    &queries,
                    VectorOrigin::without_release(&identity(8)),
                    3,
                    &filter,
                    &mut short,
                )
                .unwrap_err(),
        ] {
            let StoreError::Memory(L2dError::Refused { reason }) = &error else {
                panic!("expected a memory refusal, got {error:?}");
            };
            for figure in [
                MAX_TEXT_BYTES,
                text_share,
                index_share,
                SEARCH_FIXED_BYTES,
                left,
                limit - 1,
            ] {
                assert!(
                    reason.contains(&figure.to_string()),
                    "{reason} lacks {figure}"
                );
            }
            assert!(reason.contains("nothing was read"), "{reason}");
        }
        assert_eq!(short.left_bytes(), left);
        let counted = store
            .matching_with(&filter, usize::MAX, &mut fixed_budget(Some(limit), None))
            .expect("the share itself is enough to count");
        assert_eq!(counted.rows, 1);
        drop(store);
        assert_eq!(one.sqlite_used(), 0);
    }
    println!("the most SQLite took of what a phrase search held: {worst:.2}");
    assert!(worst <= 1.0);
}

/// What the text index takes for the phrases of a search: SQLite's heap by the bytes of
/// one phrase, on a store filled by one add and on one filled by many (the index keeps
/// one segment or more per add until it merges them, and a search opens a reader per
/// trigram and segment). Since the remediation of task 1.9 the index is given short
/// pieces of a phrase only, so the figures no longer grow with the phrase; those behind
/// `PHRASE_BYTE_BYTES` were taken with this test when it was given whole phrases.
#[test]
#[ignore = "phrase-memory measurement; run in release mode on request"]
fn phrase_memory_measured() {
    let one = alone();
    let Some(logs) = csic("phrase_memory_measured") else {
        return;
    };
    const SOURCE: &str = "data/csic-2010/csic_database.csv";
    let rows = rows_of(&logs, SOURCE, 8);
    let longest = logs
        .records()
        .map(|record| record.text)
        .max_by_key(|text| text.len())
        .unwrap();
    drop(logs);
    let scratch = Scratch::new(&one, "phrase-memory");
    let paths = scratch.paths();
    let mut budget = roomy_budget();
    let mut worst = 0.0f64;
    for (name, adds) in [("one", 1usize), ("many", 16), ("more", 256)] {
        let mut store =
            Store::create(&paths, name, VectorOrigin::without_release(&identity(8))).unwrap();
        let step = rows.height().div_ceil(adds);
        for start in (0..rows.height()).step_by(step) {
            store
                .add_with(
                    &rows.slice(start as i64, step),
                    VectorOrigin::without_release(&identity(8)),
                    &mut budget,
                )
                .unwrap();
        }
        assert_eq!(store.len().unwrap(), 25_608);
        println!("store filled by {adds} adds:");
        for bytes in [3usize, 8, 16, 32, 64, 128, 256, 512, 891] {
            let filter = phrase(&longest[..bytes.min(longest.len())]);
            let started = Instant::now();
            let (frame, taken) = measure(&one, || {
                store.text_search_with(&filter, usize::MAX, &mut budget)
            });
            let frame = frame.expect("the phrase is searched");
            let held = store.explain(&filter).unwrap().held_bytes;
            let share = taken.sqlite_bytes as f64 / held as f64;
            println!(
                "  phrase of {bytes:4} bytes: {:5} rows, SQLite heap peak {:6.2} MiB of {:6.2} \
                 MiB held ({share:.2}), {:7.1} ms",
                frame.height(),
                taken.sqlite_bytes as f64 / MIB,
                held as f64 / MIB,
                started.elapsed().as_secs_f64() * 1e3
            );
            assert!(frame.height() >= 1);
            worst = worst.max(share);
            assert!(one.sqlite_used() <= IDLE_BYTES);
        }
    }
    println!("the most SQLite took of what a search held for it: {worst:.2}");
    assert!(worst <= 1.0);
}
