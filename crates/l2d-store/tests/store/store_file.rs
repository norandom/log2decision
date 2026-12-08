//! The store's file (section Memory, whose banner is in `memory`): a store whose file
//! names another identity refuses to write or read, and an initial fill publishes only
//! a complete new store.

use super::*;

/// Another program can change the file of an open store. Every add reads the file's
/// description inside its own transaction, before it writes a row, and every search
/// reads it before it reads a row: when the file names another encoder than the open
/// store does, nothing is written or read, and both are named. Short adds notice as
/// well as long ones.
#[test]
fn a_store_whose_file_names_another_identity_refuses_to_write_or_read() {
    let scratch = Scratch::new("identity-changed");
    let paths = scratch.paths();
    let path = paths.store_path("s");
    let mut store = Store::create(&paths, "s", VectorOrigin::without_release(&identity())).unwrap();
    store
        .add_with(
            &rows(&three_logs(), "a.log", 1),
            VectorOrigin::without_release(&identity()),
            &mut budget(),
        )
        .unwrap();

    let set_revision = |revision: &str| {
        let changed = Connection::open_with_flags(&path, OpenFlags::SQLITE_OPEN_READ_WRITE)
            .unwrap()
            .execute("UPDATE meta SET encoder_revision = ?1", [revision])
            .unwrap();
        assert_eq!(changed, 1);
    };
    set_revision(OTHER_REVISION);
    let before = std::fs::read(&path).unwrap();

    let changed = |error: StoreError| {
        let StoreError::Failed { detail } = &error else {
            panic!("expected a failure of the store, got {error:?}");
        };
        for part in [REVISION, OTHER_REVISION, "open it again"] {
            assert!(detail.contains(part), "{detail} lacks {part}");
        }
    };
    // A short add, a long one (which would end by opening the file again) and an
    // empty one: refused before anything is written.
    const LONG: u64 = 100_000;
    const { assert!(LONG > RELEASE_TEXT_BYTES) };
    let short = rows(&three_logs(), "c.log", 1);
    let long = rows(
        &logs_of(&[record(&"abcdefghij".repeat(10_000), Label::Bad, None, 1)]),
        "b.log",
        1,
    );
    for frame in [&short, &long, &short.head(Some(0))] {
        changed(
            store
                .add_with(
                    frame,
                    VectorOrigin::without_release(&identity()),
                    &mut budget(),
                )
                .unwrap_err(),
        );
    }
    assert_eq!(
        std::fs::read(&path).unwrap(),
        before,
        "something was written"
    );
    assert_eq!(store.retained_bytes(), IDLE_BYTES);
    assert_eq!(store.identity(), &identity());

    // Searches read nothing either.
    let query = unit_vector("q", 1, DIM);
    changed(store.text_search(&Filter::default(), 10).unwrap_err());
    changed(
        store
            .vectors(
                VectorOrigin::without_release(&identity()),
                &Filter::default(),
            )
            .unwrap_err(),
    );
    changed(
        store
            .matching_with(&Filter::default(), 10, &mut budget())
            .unwrap_err(),
    );
    changed(
        store
            .nearest(
                &query,
                VectorOrigin::without_release(&identity()),
                3,
                &Filter::default(),
            )
            .unwrap_err(),
    );
    changed(store.explain(&Filter::default()).unwrap_err());
    // The creation time and the tool version are part of what is compared.
    set_revision(REVISION);
    Connection::open_with_flags(&path, OpenFlags::SQLITE_OPEN_READ_WRITE)
        .unwrap()
        .execute("UPDATE meta SET created_at = '2001-01-01T00:00:00Z'", [])
        .unwrap();
    let error = store
        .add_with(
            &short,
            VectorOrigin::without_release(&identity()),
            &mut budget(),
        )
        .unwrap_err();
    assert!(
        matches!(&error, StoreError::Failed { detail } if detail.contains("2001-01-01T00:00:00Z")),
        "{error:?}"
    );
    assert_eq!(dump(&path).len(), 3);

    // Once the file describes the store again, everything goes through.
    Connection::open_with_flags(&path, OpenFlags::SQLITE_OPEN_READ_WRITE)
        .unwrap()
        .execute("UPDATE meta SET created_at = ?1", [store.created_at()])
        .unwrap();
    let report = store
        .add_with(
            &short,
            VectorOrigin::without_release(&identity()),
            &mut budget(),
        )
        .expect("the file is the store's again");
    assert_eq!(report.added, 3);
    let report = store
        .add_with(
            &long,
            VectorOrigin::without_release(&identity()),
            &mut budget(),
        )
        .unwrap();
    assert_eq!(report.added, 1);
    assert_eq!(store.retained_bytes(), IDLE_BYTES);
    assert_eq!(
        store.text_search(&Filter::default(), 10).unwrap().height(),
        7
    );
    assert_eq!(
        store
            .nearest(
                &query,
                VectorOrigin::without_release(&identity()),
                3,
                &Filter::default()
            )
            .unwrap()
            .hits
            .height(),
        3
    );
    drop(store);
    assert_fts_consistent(&path);
}

#[test]
fn initial_fill_publishes_only_a_complete_new_store() {
    let scratch = Scratch::new("initial-fill");
    let paths = scratch.paths();
    let ident = identity();
    let origin = VectorOrigin::made_under(&ident, "1.9.0");
    let bad = rows(
        &logs_of(&[
            record("valid", Label::Good, None, 1),
            record("bad\0record", Label::Unknown, None, 1),
        ]),
        "fixture",
        0,
    );
    assert!(Store::create_with_rows(&paths, "logs", origin, &bad, &mut budget()).is_err());
    assert!(scratch.store_files().is_empty());
    let good = rows(&synthetic_logs(3), "fixture", 0);
    let saved = Store::create_with_rows(&paths, "logs", origin, &good, &mut budget()).unwrap();
    assert_eq!(saved.added, 3);
    assert!(matches!(
        Store::create_with_rows(&paths, "logs", origin, &good, &mut budget()),
        Err(StoreError::Exists { .. })
    ));
    assert_eq!(Store::open(&paths, "logs").unwrap().len().unwrap(), 3);
    assert_eq!(scratch.store_files(), vec!["logs.db"]);
}
