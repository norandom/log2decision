//! The release a store records: it is recorded beside the encoder identity, or none;
//! vectors of the store's release are added, those of another release are refused with
//! both named, and vectors with and without a release are kept apart; the identity is
//! checked before the release; query vectors of another release are not compared; a
//! release that cannot be one is refused at creation; a release changed under an open
//! store stops its operations; a format-1 store, written before the release was
//! recorded, is a store without a release, and a file of format 2 without the release
//! column is not opened.

use super::*;

#[test]
fn a_store_records_the_runtime_release_beside_the_encoder_identity() {
    let scratch = Scratch::new("records");
    let paths = scratch.paths();
    let id = identity();
    let store = Store::create(&paths, "s", released(&id, RELEASE)).unwrap();
    assert_eq!(store.runtime_release(), Some(RELEASE));
    assert_eq!(store.identity(), &id);
    drop(store);

    let connection = read_only(&paths.store_path("s"));
    let (name, release): (String, Option<String>) = connection
        .query_row(
            "SELECT encoder_name, runtime_release FROM meta",
            [],
            |row| Ok((row.get(0)?, row.get(1)?)),
        )
        .expect("meta has the release beside the identity");
    assert_eq!(name, "any-encoder");
    assert_eq!(release.as_deref(), Some(RELEASE));
    let format: i64 = connection
        .query_row("PRAGMA user_version", [], |row| row.get(0))
        .unwrap();
    assert_eq!(format, i64::from(SCHEMA_VERSION));
    assert_eq!(SCHEMA_VERSION, 2, "the release came with format 2");
    drop(connection);

    let again = Store::open(&paths, "s").unwrap();
    assert_eq!(again.runtime_release(), Some(RELEASE));
    assert_eq!(again.identity(), &id);
}

#[test]
fn a_store_created_for_vectors_without_a_release_records_none() {
    let scratch = Scratch::new("none");
    let paths = scratch.paths();
    let store = Store::create(&paths, "s", VectorOrigin::without_release(&identity())).unwrap();
    assert_eq!(store.runtime_release(), None);
    drop(store);
    let release: Option<String> = read_only(&paths.store_path("s"))
        .query_row("SELECT runtime_release FROM meta", [], |row| row.get(0))
        .unwrap();
    assert_eq!(release, None);
    assert_eq!(Store::open(&paths, "s").unwrap().runtime_release(), None);
}

#[test]
fn vectors_of_the_stores_release_are_added() {
    let scratch = Scratch::new("same");
    let id = identity();
    let mut store = Store::create(&scratch.paths(), "s", released(&id, RELEASE)).unwrap();
    let report = store.add(&rows(0, 5), released(&id, RELEASE)).unwrap();
    assert_eq!((report.added, report.repeated), (5, 0));
    let report = store.add(&rows(3, 4), released(&id, RELEASE)).unwrap();
    assert_eq!((report.added, report.repeated), (2, 2));
    assert_eq!(store.len().unwrap(), 7);
}

#[test]
fn vectors_made_under_another_release_are_refused_and_both_are_named() {
    let scratch = Scratch::new("other");
    let paths = scratch.paths();
    let id = identity();
    let mut store = Store::create(&paths, "s", released(&id, RELEASE)).unwrap();
    store.add(&rows(0, 5), released(&id, RELEASE)).unwrap();
    let before = file(&paths.store_path("s"));

    let error = store
        .add(&rows(5, 5), released(&id, OTHER_RELEASE))
        .expect_err("another release is refused");
    let message = error.to_string();
    assert!(
        message.contains(RELEASE) && message.contains(OTHER_RELEASE),
        "{message}"
    );
    assert!(message.contains("again"), "the way out is named: {message}");
    assert_eq!(
        mismatch(error.clone()),
        (Some(RELEASE.to_string()), Some(OTHER_RELEASE.to_string()))
    );
    assert!(
        matches!(L2dError::from(error), L2dError::Refused { .. }),
        "a refusal for the exit code"
    );
    assert_eq!(store.len().unwrap(), 5);
    assert_eq!(file(&paths.store_path("s")), before, "nothing was written");

    // The same check stands in front of the budget form and of a require.
    let error = store
        .require_origin(released(&id, OTHER_RELEASE))
        .expect_err("another release");
    assert!(matches!(error, StoreError::ReleaseMismatch { .. }));
    store.require_origin(released(&id, RELEASE)).unwrap();
}

#[test]
fn vectors_without_a_release_and_vectors_with_one_are_kept_apart() {
    let scratch = Scratch::new("apart");
    let paths = scratch.paths();
    let id = identity();

    let mut with = Store::create(&paths, "with", released(&id, RELEASE)).unwrap();
    let error = with
        .add(&rows(0, 2), VectorOrigin::without_release(&id))
        .expect_err("vectors of no known release into a store of a release");
    assert_eq!(mismatch(error.clone()), (Some(RELEASE.to_string()), None));
    assert!(error.to_string().contains(RELEASE), "{error}");
    assert_eq!(with.len().unwrap(), 0);

    let mut without = Store::create(&paths, "without", VectorOrigin::without_release(&id)).unwrap();
    without
        .add(&rows(0, 2), VectorOrigin::without_release(&id))
        .unwrap();
    let error = without
        .add(&rows(2, 2), released(&id, RELEASE))
        .expect_err("vectors of a release into a store without one");
    assert_eq!(mismatch(error), (None, Some(RELEASE.to_string())));
    assert_eq!(without.len().unwrap(), 2);
}

#[test]
fn the_encoder_identity_is_checked_before_the_release() {
    let scratch = Scratch::new("order");
    let id = identity();
    let mut store = Store::create(&scratch.paths(), "s", released(&id, RELEASE)).unwrap();
    let other = EncoderIdentity {
        dimension: DIM + 1,
        ..identity()
    };
    let error = store
        .add(&rows(0, 2), released(&other, OTHER_RELEASE))
        .expect_err("another encoder");
    assert!(
        matches!(error, StoreError::IdentityMismatch { .. }),
        "{error}"
    );
}

#[test]
fn query_vectors_of_another_release_are_not_compared() {
    let scratch = Scratch::new("nearest");
    let id = identity();
    let mut store = Store::create(&scratch.paths(), "s", released(&id, RELEASE)).unwrap();
    store.add(&rows(0, 5), released(&id, RELEASE)).unwrap();
    let query = [2.0f32, 1.0, -0.5];

    let near = store
        .nearest(&query, released(&id, RELEASE), 1, &Filter::default())
        .unwrap();
    assert_eq!(near.hits.height(), 1);

    let error = store
        .nearest(&query, released(&id, OTHER_RELEASE), 1, &Filter::default())
        .expect_err("a query vector of another release");
    assert_eq!(
        mismatch(error),
        (Some(RELEASE.to_string()), Some(OTHER_RELEASE.to_string()))
    );
    let error = store
        .nearest(
            &query,
            VectorOrigin::without_release(&id),
            1,
            &Filter::default(),
        )
        .expect_err("a query vector of no known release");
    assert_eq!(mismatch(error), (Some(RELEASE.to_string()), None));
}

#[test]
fn a_release_that_cannot_be_one_is_refused_at_creation() {
    let scratch = Scratch::new("empty");
    let paths = scratch.paths();
    let id = identity();
    for unusable in ["", " ", "1.9.0\n", "1.9\0"] {
        let error =
            Store::create(&paths, "s", released(&id, unusable)).expect_err("an unusable release");
        assert!(
            matches!(error, StoreError::InvalidIdentity { .. }),
            "{unusable:?}: {error}"
        );
        assert!(!paths.store_path("s").exists(), "no file was left");
    }
}

#[test]
fn a_release_changed_under_an_open_store_stops_its_operations() {
    let scratch = Scratch::new("changed");
    let paths = scratch.paths();
    let id = identity();
    let mut store = Store::create(&paths, "s", released(&id, RELEASE)).unwrap();
    store.add(&rows(0, 3), released(&id, RELEASE)).unwrap();
    Connection::open(paths.store_path("s"))
        .unwrap()
        .execute("UPDATE meta SET runtime_release = ?1", [OTHER_RELEASE])
        .unwrap();

    let error = store
        .add(&rows(3, 3), released(&id, RELEASE))
        .expect_err("the file no longer describes the open store");
    let message = error.to_string();
    assert!(matches!(error, StoreError::Failed { .. }), "{message}");
    assert!(
        message.contains(RELEASE) && message.contains(OTHER_RELEASE),
        "{message}"
    );
    assert_eq!(store.len().unwrap(), 3);
}

#[test]
fn a_store_written_before_the_release_was_recorded_is_a_store_without_a_release() {
    let scratch = Scratch::new("format1");
    let paths = scratch.paths();
    let id = identity();
    let path = paths.store_path("old");
    create_format_1(&path, &id);

    let mut store = Store::open(&paths, "old").expect("a format-1 store still opens");
    assert_eq!(store.runtime_release(), None);
    assert_eq!(store.identity(), &id);

    // What it could do before, it can do now: vectors of no known release.
    let report = store
        .add(&rows(0, 4), VectorOrigin::without_release(&id))
        .unwrap();
    assert_eq!(report.added, 4);
    let near = store
        .nearest(
            &[1.0, 1.0, -0.5],
            VectorOrigin::without_release(&id),
            2,
            &Filter::default(),
        )
        .unwrap();
    assert_eq!(near.hits.height(), 2);

    // Vectors of a release are refused: the file has no place for the release, and what
    // it holds was made under none that is known.
    let before = file(&path);
    let error = store
        .add(&rows(4, 4), released(&id, RELEASE))
        .expect_err("a format-1 store takes no vectors of a release");
    let message = error.to_string();
    assert_eq!(mismatch(error), (None, Some(RELEASE.to_string())));
    assert!(message.contains("again"), "{message}");
    // Owner decision C of 2026-11-14: the refusal says what kind of store this is.
    assert!(
        message.contains("format 1") && message.contains("before"),
        "{message}"
    );
    assert_eq!(file(&path), before);
    drop(store);

    // The file is not migrated: it keeps its format and its columns.
    let connection = read_only(&path);
    let format: i64 = connection
        .query_row("PRAGMA user_version", [], |row| row.get(0))
        .unwrap();
    assert_eq!(format, 1);
    let columns: i64 = connection
        .query_row(
            "SELECT count(*) FROM pragma_table_info('meta') WHERE name = 'runtime_release'",
            [],
            |row| row.get(0),
        )
        .unwrap();
    assert_eq!(columns, 0);
}

#[test]
fn a_file_of_format_2_without_the_release_column_is_not_opened() {
    let scratch = Scratch::new("format2-broken");
    let paths = scratch.paths();
    let path = paths.store_path("s");
    create_format_1(&path, &identity());
    Connection::open(&path)
        .unwrap()
        .pragma_update(None, "user_version", 2)
        .unwrap();
    let error = Store::open(&paths, "s").expect_err("format 2 has the release column");
    assert!(matches!(error, StoreError::Failed { .. }), "{error}");
    assert!(error.to_string().contains("runtime_release"), "{error}");
}
