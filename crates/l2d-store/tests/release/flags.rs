//! Three flags per log (owner decisions A and C of 2026-11-14): they are stored per log
//! and come back with rows and hits, a rows frame without one of them is not added, a
//! format-1 store keeps its one flag and reads the two others as unknown, and a file of
//! format 2 without the flag columns is not opened. Part of the remediation of
//! 2026-11-14, whose banner opens `origin.rs`.

use super::*;

/// The three flags of every row of a stored rows frame or a hits frame, in order.
fn flags_in(frame: &DataFrame) -> Vec<(Option<bool>, Option<bool>, Option<bool>)> {
    let column = |name: &str| frame.column(name).unwrap().bool().unwrap().clone();
    let (truncated, longer, empty) = (
        column(TRUNCATED),
        column(TEXT_LONGER_THAN_INPUT),
        column(EMPTY),
    );
    (0..frame.height())
        .map(|row| (truncated.get(row), longer.get(row), empty.get(row)))
        .collect()
}

fn given(flags: &[LogFlags]) -> Vec<(Option<bool>, Option<bool>, Option<bool>)> {
    flags
        .iter()
        .map(|flags| {
            (
                Some(flags.truncated),
                Some(flags.text_longer_than_input),
                Some(flags.empty),
            )
        })
        .collect()
}

/// Owner decision A of 2026-11-14.
#[test]
fn the_three_flags_are_stored_per_log_and_come_back_with_rows_and_hits() {
    let scratch = Scratch::new("flags");
    let paths = scratch.paths();
    let id = identity();
    let mut store = Store::create(&paths, "s", released(&id, RELEASE)).unwrap();
    store.add(&rows(0, 12), released(&id, RELEASE)).unwrap();
    let expected = given(&flags(12));
    // Every combination but one occurs, so no column stands in for another.
    assert!(
        expected
            .iter()
            .collect::<std::collections::HashSet<_>>()
            .len()
            >= 7
    );

    let exported = store
        .vectors(released(&id, RELEASE), &Filter::default())
        .unwrap();
    assert_eq!(flags_in(&exported), expected);
    let searched = store
        .text_search(
            &Filter {
                contains: vec!["GET /item".to_string()],
                ..Filter::default()
            },
            usize::MAX,
        )
        .unwrap();
    assert_eq!(flags_in(&searched), expected);

    // A hit carries the flags of its log: the nearest to the vector of log 7 is log 7.
    let near = store
        .nearest(
            &[7.0, 1.0, -0.5],
            released(&id, RELEASE),
            1,
            &Filter::default(),
        )
        .unwrap();
    assert_eq!(flags_in(&near.hits), [expected[7]]);

    // A log that is added again keeps the flags it was stored with.
    let again = rows_frame(
        &LogsFrame::from_records(&[LogRecord {
            text: "GET /item?id=7".to_string(),
            label: Label::Good,
            group: None,
            first_position: 1,
            occurrences: 1,
        }])
        .unwrap(),
        SOURCE,
        &[7.0, 1.0, -0.5],
        DIM,
        &[LogFlags {
            truncated: !flags(12)[7].truncated,
            text_longer_than_input: !flags(12)[7].text_longer_than_input,
            empty: !flags(12)[7].empty,
        }],
    )
    .unwrap();
    let report = store.add(&again, released(&id, RELEASE)).unwrap();
    assert_eq!((report.added, report.repeated), (0, 1));
    drop(store);

    // In the file they are three columns of 0 and 1, and they are there after a restart.
    let connection = read_only(&paths.store_path("s"));
    let mut statement = connection
        .prepare("SELECT truncated, text_longer_than_input, empty FROM logs ORDER BY seq")
        .unwrap();
    let raw: Vec<(Option<bool>, Option<bool>, Option<bool>)> = statement
        .query_map([], |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?)))
        .unwrap()
        .collect::<Result<_, _>>()
        .unwrap();
    assert_eq!(raw, expected);
    drop(statement);

    drop(connection);
    Connection::open(paths.store_path("s"))
        .unwrap()
        .execute("UPDATE logs SET empty = 2 WHERE seq = 1", [])
        .expect_err("the file itself holds the flags to 0 and 1");
    let reopened = Store::open(&paths, "s").unwrap();
    assert_eq!(reopened.format(), SCHEMA_VERSION);
    assert_eq!(
        flags_in(
            &reopened
                .vectors(released(&id, RELEASE), &Filter::default())
                .unwrap()
        ),
        expected
    );
}

#[test]
fn a_rows_frame_without_one_of_the_flags_is_not_added() {
    let scratch = Scratch::new("flags-missing");
    let id = identity();
    let mut store = Store::create(&scratch.paths(), "s", released(&id, RELEASE)).unwrap();
    let frame = rows(0, 3);
    for missing in [TEXT_LONGER_THAN_INPUT, EMPTY] {
        let error = store
            .add(&frame.drop(missing).unwrap(), released(&id, RELEASE))
            .expect_err("a frame without the column");
        assert!(matches!(error, StoreError::InvalidRows { .. }), "{error}");
        assert!(error.to_string().contains(missing), "{error}");
    }
    assert!(store.is_empty().unwrap());
}

/// Owner decisions A and C of 2026-11-14: a format-1 store stays usable as built, and
/// what it never recorded is unknown, not false.
#[test]
fn a_format_1_store_keeps_one_flag_and_reads_the_two_others_as_unknown() {
    let scratch = Scratch::new("format1-flags");
    let paths = scratch.paths();
    let id = identity();
    let path = paths.store_path("old");
    create_format_1(&path, &id);
    let untouched = file(&path);

    // Opening, asking and searching write nothing.
    let store = Store::open(&paths, "old").unwrap();
    assert_eq!(store.format(), 1);
    assert!(store.is_empty().unwrap());
    assert_eq!(
        store
            .vectors(VectorOrigin::without_release(&id), &Filter::default())
            .unwrap()
            .height(),
        0
    );
    drop(store);
    assert_eq!(file(&path), untouched, "nothing was written on open");

    let mut store = Store::open(&paths, "old").unwrap();
    store
        .add(&rows(0, 6), VectorOrigin::without_release(&id))
        .unwrap();
    let truncated: Vec<Option<bool>> = flags(6).iter().map(|flags| Some(flags.truncated)).collect();
    let unknown = |frame: &DataFrame| {
        let flags = flags_in(frame);
        assert_eq!(
            flags.iter().map(|flags| flags.0).collect::<Vec<_>>(),
            truncated,
            "the flag the format has is kept"
        );
        assert!(
            flags
                .iter()
                .all(|flags| flags.1.is_none() && flags.2.is_none()),
            "the flags the format never had are absent, not false: {flags:?}"
        );
    };
    unknown(
        &store
            .vectors(VectorOrigin::without_release(&id), &Filter::default())
            .unwrap(),
    );
    // Phrase search and the search by vector work as they did.
    let searched = store
        .text_search(
            &Filter {
                contains: vec!["GET /item".to_string()],
                ..Filter::default()
            },
            usize::MAX,
        )
        .unwrap();
    assert_eq!(searched.height(), 6);
    unknown(&searched);
    let near = store
        .nearest(
            &[1.0, 1.0, -0.5],
            VectorOrigin::without_release(&id),
            6,
            &Filter::default(),
        )
        .unwrap();
    assert_eq!(near.hits.height(), 6);
    assert_eq!(
        near.hits
            .column(TEXT_LONGER_THAN_INPUT)
            .unwrap()
            .null_count(),
        6
    );
    assert_eq!(near.hits.column(EMPTY).unwrap().null_count(), 6);
    drop(store);

    // It is still a file of format 1 with the columns of format 1.
    let connection = read_only(&path);
    let format: i64 = connection
        .query_row("PRAGMA user_version", [], |row| row.get(0))
        .unwrap();
    assert_eq!(format, 1);
    let columns: i64 = connection
        .query_row(
            "SELECT count(*) FROM pragma_table_info('logs') \
             WHERE name IN ('text_longer_than_input', 'empty')",
            [],
            |row| row.get(0),
        )
        .unwrap();
    assert_eq!(columns, 0);
}

#[test]
fn a_file_of_format_2_without_the_flag_columns_is_not_opened() {
    let scratch = Scratch::new("format2-flags");
    let paths = scratch.paths();
    let path = paths.store_path("s");
    create_format_1(&path, &identity());
    // Format 2 as it was for a day: the release in `meta`, no flags in `logs`.
    let connection = Connection::open(&path).unwrap();
    connection
        .execute_batch("ALTER TABLE meta ADD COLUMN runtime_release TEXT")
        .unwrap();
    connection.pragma_update(None, "user_version", 2).unwrap();
    drop(connection);
    let error = Store::open(&paths, "s").expect_err("format 2 has the flag columns");
    assert!(matches!(error, StoreError::Failed { .. }), "{error}");
    assert!(
        error.to_string().contains("text_longer_than_input"),
        "{error}"
    );
}
