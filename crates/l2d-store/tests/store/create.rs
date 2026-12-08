//! Create and open: create writes one database file with the identity in meta, the
//! schema is that of the task, and the longest stored text is known, also for a store
//! without its index.

use super::*;

// ---------------------------------------------------------------------------------------
// Create and open
// ---------------------------------------------------------------------------------------

#[test]
fn create_writes_one_database_file_with_the_identity_in_meta() {
    let scratch = Scratch::new("create");
    let paths = scratch.paths();
    let store = Store::create(
        &paths,
        "fixture",
        VectorOrigin::without_release(&identity()),
    )
    .expect("the store is created");

    let path = paths.stores_dir().join("fixture.db");
    assert_eq!(paths.store_path("fixture"), path);
    assert_eq!(store.path(), path);
    assert_eq!(store.name(), "fixture");
    assert_eq!(store.identity(), &identity());
    assert_eq!(store.tool_version(), env!("CARGO_PKG_VERSION"));
    assert_eq!(store.len().unwrap(), 0);
    assert!(store.is_empty().unwrap());
    let created_at = store.created_at().to_string();
    // UTC, to the second: 2026-11-12T09:30:00Z.
    let bytes = created_at.as_bytes();
    assert_eq!(bytes.len(), 20, "{created_at}");
    assert!(
        created_at.ends_with('Z') && bytes[10] == b'T',
        "{created_at}"
    );
    assert!(created_at.starts_with("20"), "{created_at}");
    drop(store);

    assert_eq!(scratch.store_files(), ["fixture.db"]);
    let connection = read_only(&path);
    let meta: (String, String, i64, String, String) = connection
        .query_row(
            "SELECT encoder_name, encoder_revision, encoder_dimension, created_at, tool_version \
             FROM meta",
            [],
            |row| {
                Ok((
                    row.get(0)?,
                    row.get(1)?,
                    row.get(2)?,
                    row.get(3)?,
                    row.get(4)?,
                ))
            },
        )
        .expect("meta holds exactly one row");
    assert_eq!(
        meta,
        (
            "bytecnn".to_string(),
            REVISION.to_string(),
            i64::from(DIM),
            created_at,
            env!("CARGO_PKG_VERSION").to_string()
        )
    );
    let version: i64 = connection
        .query_row("PRAGMA user_version", [], |row| row.get(0))
        .unwrap();
    assert_eq!(version, i64::from(SCHEMA_VERSION));
}

#[test]
fn the_schema_has_the_tables_columns_and_indexes_of_the_task() {
    let scratch = Scratch::new("schema");
    let paths = scratch.paths();
    drop(Store::create(&paths, "s", VectorOrigin::without_release(&identity())).unwrap());
    let connection = read_only(&paths.store_path("s"));

    let columns = |table: &str| -> Vec<String> {
        let mut statement = connection
            .prepare(&format!("SELECT name FROM pragma_table_info('{table}')"))
            .unwrap();
        statement
            .query_map([], |row| row.get(0))
            .unwrap()
            .collect::<Result<_, _>>()
            .unwrap()
    };
    assert_eq!(
        columns("logs"),
        [
            "seq",
            "id",
            "text",
            "source",
            "occurrences",
            "label",
            "group_key",
            "truncated",
            "text_longer_than_input",
            "empty",
            "vector",
            "encoder_revision"
        ]
    );
    assert_eq!(
        columns("meta"),
        [
            "id",
            "encoder_name",
            "encoder_revision",
            "encoder_dimension",
            "created_at",
            "tool_version",
            "runtime_release"
        ]
    );

    let fts: String = connection
        .query_row(
            "SELECT sql FROM sqlite_master WHERE name = 'logs_fts'",
            [],
            |row| row.get(0),
        )
        .expect("the logs_fts table exists");
    let fts = fts.to_ascii_lowercase();
    assert!(fts.contains("using fts5"), "{fts}");
    assert!(fts.contains("trigram"), "{fts}");

    // Requirement 5.5: restrictions by label and by source are answered from indexes.
    let mut statement = connection
        .prepare(
            "SELECT info.name FROM pragma_index_list('logs') AS list, \
             pragma_index_info(list.name) AS info WHERE info.seqno = 0",
        )
        .unwrap();
    // An index over an expression has no column name.
    let indexed: Vec<Option<String>> = statement
        .query_map([], |row| row.get(0))
        .unwrap()
        .collect::<Result<_, _>>()
        .unwrap();
    for column in ["id", "label", "source"] {
        assert!(
            indexed.iter().any(|name| name.as_deref() == Some(column)),
            "no index leads with '{column}': {indexed:?}"
        );
    }

    // The index over the lengths of the texts (task 1.9): the longest stored text is
    // one look-up, not a pass over the rows.
    let sql: String = connection
        .query_row(
            "SELECT sql FROM sqlite_master WHERE type = 'index' AND name = 'logs_text_bytes'",
            [],
            |row| row.get(0),
        )
        .expect("the index over the text lengths exists");
    assert!(sql.contains("octet_length(text)"), "{sql}");
    let plan: Vec<String> = connection
        .prepare("EXPLAIN QUERY PLAN SELECT ifnull(max(octet_length(text)), 0) FROM logs")
        .unwrap()
        .query_map([], |row| row.get(3))
        .unwrap()
        .collect::<Result<_, _>>()
        .unwrap();
    assert!(
        plan.iter().any(|step| step.contains("logs_text_bytes")),
        "the longest text is not read from the index: {plan:?}"
    );
}

/// The store knows the bytes of its longest text, after every add and after a
/// restart; a store written before the index over the text lengths existed (format 1
/// without it) opens, answers all the same, and gets the index with its next add.
#[test]
fn the_longest_stored_text_is_known_also_for_a_store_without_its_index() {
    let scratch = Scratch::new("longest");
    let paths = scratch.paths();
    let path = paths.store_path("s");
    let mut store = Store::create(&paths, "s", VectorOrigin::without_release(&identity())).unwrap();
    assert_eq!(store.longest_text_bytes().unwrap(), 0);
    let short = three_logs();
    store
        .add_with(
            &rows(&short, "a.log", 1),
            VectorOrigin::without_release(&identity()),
            &mut budget(),
        )
        .unwrap();
    assert_eq!(store.longest_text_bytes().unwrap(), longest_text(&short));
    let long = logs_of(&[record(&"é".repeat(2_500), Label::Bad, None, 1)]);
    store
        .add_with(
            &rows(&long, "b.log", 1),
            VectorOrigin::without_release(&identity()),
            &mut budget(),
        )
        .unwrap();
    assert_eq!(
        store.longest_text_bytes().unwrap(),
        5_000,
        "bytes, not characters"
    );
    // Adding the same long text again changes nothing; a failed add neither.
    store
        .add_with(
            &rows(&long, "b.log", 1),
            VectorOrigin::without_release(&identity()),
            &mut budget(),
        )
        .unwrap();
    let spoiled = logs_of(&[
        record(&"x".repeat(9_000), Label::Bad, None, 1),
        record("GET /zero", Label::Good, None, 0),
    ]);
    store
        .add_with(
            &rows(&spoiled, "c.log", 1),
            VectorOrigin::without_release(&identity()),
            &mut budget(),
        )
        .unwrap_err();
    assert_eq!(store.longest_text_bytes().unwrap(), 5_000);
    drop(store);

    // As task 1.8 wrote it: without the index.
    let has_index = || -> bool {
        read_only(&path)
            .query_row(
                "SELECT count(*) FROM sqlite_master WHERE name = 'logs_text_bytes'",
                [],
                |row| row.get::<_, i64>(0),
            )
            .unwrap()
            == 1
    };
    assert!(has_index());
    Connection::open_with_flags(&path, OpenFlags::SQLITE_OPEN_READ_WRITE)
        .unwrap()
        .execute_batch("DROP INDEX logs_text_bytes")
        .unwrap();
    assert!(!has_index());
    let before = std::fs::read(&path).unwrap();
    let mut store = Store::open(&paths, "s").expect("a store without the index is a store");
    assert_eq!(store.longest_text_bytes().unwrap(), 5_000);
    let filter = Filter {
        contains: vec!["ééé".to_string()],
        ..Filter::default()
    };
    assert_eq!(store.text_search(&filter, 10).unwrap().height(), 1);
    assert_eq!(store.explain(&filter).unwrap().longest_text_bytes, 5_000);
    // Opening and searching wrote nothing.
    assert_eq!(std::fs::read(&path).unwrap(), before);
    assert!(!has_index());
    // The next add brings the index.
    let longer = logs_of(&[record(&"y".repeat(7_000), Label::Good, None, 1)]);
    store
        .add_with(
            &rows(&longer, "d.log", 1),
            VectorOrigin::without_release(&identity()),
            &mut budget(),
        )
        .unwrap();
    assert!(has_index());
    assert_eq!(store.longest_text_bytes().unwrap(), 7_000);
    drop(store);
    assert_fts_consistent(&path);
    assert_eq!(
        Store::open(&paths, "s")
            .unwrap()
            .longest_text_bytes()
            .unwrap(),
        7_000
    );
}
