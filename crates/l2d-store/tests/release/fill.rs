//! A fill is one transaction (owner decision B of 2026-11-14): its adds are stored
//! together by its commit, a fill dropped without a commit leaves the store as it was,
//! after an add that failed a fill stores nothing, and a fill is begun only for vectors
//! of the store's origin. Part of the remediation of 2026-11-14, whose banner opens
//! `origin.rs`.

use super::*;

fn phrase_hits(store: &Store, phrase: &str) -> usize {
    store
        .text_search(
            &Filter {
                contains: vec![phrase.to_string()],
                ..Filter::default()
            },
            usize::MAX,
        )
        .unwrap()
        .height()
}

fn budget() -> MemoryBudget {
    MemoryBudget::observe(&MemorySettings::default()).unwrap()
}

/// Owner decision B of 2026-11-14: the store's side of it.
#[test]
fn the_adds_of_a_fill_are_stored_together_by_its_commit() {
    let scratch = Scratch::new("fill-commit");
    let paths = scratch.paths();
    let id = identity();
    let mut store = Store::create(&paths, "s", released(&id, RELEASE)).unwrap();
    store.add(&rows(0, 3), released(&id, RELEASE)).unwrap();

    let mut budget = budget();
    let mut fill = store.begin_fill(released(&id, RELEASE)).unwrap();
    let first = fill.add_with(&rows(2, 4), &mut budget).unwrap();
    assert_eq!((first.added, first.repeated), (3, 1));
    let second = fill.add_with(&rows(6, 4), &mut budget).unwrap();
    assert_eq!((second.added, second.repeated), (4, 0));
    assert_eq!(
        fill.store().len().unwrap(),
        10,
        "the fill sees its own rows"
    );
    assert_eq!(budget.held_bytes(), 0);

    // Until the commit another connection sees none of it.
    let outside = read_only(&paths.store_path("s"));
    let seen: i64 = outside
        .query_row("SELECT count(*) FROM logs", [], |row| row.get(0))
        .unwrap();
    assert_eq!(seen, 3);
    drop(outside);

    fill.commit().unwrap();
    assert_eq!(store.len().unwrap(), 10);
    assert_eq!(phrase_hits(&store, "id=9"), 1);
    assert_eq!(store.retained_bytes(), l2d_store::IDLE_BYTES);
    drop(store);
    assert_eq!(Store::open(&paths, "s").unwrap().len().unwrap(), 10);
    let seen: i64 = read_only(&paths.store_path("s"))
        .query_row("SELECT count(*) FROM logs", [], |row| row.get(0))
        .unwrap();
    assert_eq!(seen, 10);
}

#[test]
fn a_fill_that_is_dropped_without_a_commit_leaves_the_store_as_it_was() {
    let scratch = Scratch::new("fill-drop");
    let paths = scratch.paths();
    let id = identity();
    let mut store = Store::create(&paths, "s", released(&id, RELEASE)).unwrap();
    store.add(&rows(0, 3), released(&id, RELEASE)).unwrap();
    let before = file(&paths.store_path("s"));
    let exported = |store: &Store| {
        store
            .vectors(released(&id, RELEASE), &Filter::default())
            .unwrap()
    };
    let rows_before = exported(&store);

    let mut budget = budget();
    {
        let mut fill = store.begin_fill(released(&id, RELEASE)).unwrap();
        // New logs, and occurrences on top of logs that are stored already.
        fill.add_with(&rows(1, 6), &mut budget).unwrap();
        fill.add_with(&rows(7, 6), &mut budget).unwrap();
        assert_eq!(fill.store().len().unwrap(), 13);
    }
    assert_eq!(store.len().unwrap(), 3);
    assert!(
        exported(&store).equals_missing(&rows_before),
        "rows and occurrences are as before"
    );
    assert_eq!(
        phrase_hits(&store, "id=9"),
        0,
        "the text index has no new text"
    );
    assert_eq!(
        file(&paths.store_path("s")),
        before,
        "the file is as it was"
    );
    assert_eq!(budget.held_bytes(), 0);

    // The store is usable after it, and a fill of the same rows is a clean one.
    let mut fill = store.begin_fill(released(&id, RELEASE)).unwrap();
    let report = fill.add_with(&rows(1, 6), &mut budget).unwrap();
    assert_eq!((report.added, report.repeated), (4, 2));
    fill.commit().unwrap();
    assert_eq!(store.len().unwrap(), 7);
}

#[test]
fn after_an_add_that_failed_a_fill_stores_nothing() {
    let scratch = Scratch::new("fill-failed");
    let paths = scratch.paths();
    let id = identity();
    let mut store = Store::create(&paths, "s", released(&id, RELEASE)).unwrap();
    store.add(&rows(0, 3), released(&id, RELEASE)).unwrap();
    let before = file(&paths.store_path("s"));

    let mut budget = budget();
    let mut fill = store.begin_fill(released(&id, RELEASE)).unwrap();
    fill.add_with(&rows(3, 5), &mut budget).unwrap();
    // A frame the store cannot take: one column is missing.
    let error = fill
        .add_with(&rows(8, 2).drop(EMPTY).unwrap(), &mut budget)
        .expect_err("not a rows frame");
    assert!(matches!(error, StoreError::InvalidRows { .. }), "{error}");
    // The fill is over: it takes no rows and cannot be committed.
    let error = fill
        .add_with(&rows(8, 2), &mut budget)
        .expect_err("the fill failed before");
    assert!(matches!(error, StoreError::Failed { .. }), "{error}");
    assert!(error.to_string().contains("earlier add"), "{error}");
    let error = fill.commit().expect_err("a failed fill is not committed");
    assert!(matches!(error, StoreError::Failed { .. }), "{error}");

    assert_eq!(store.len().unwrap(), 3);
    assert_eq!(phrase_hits(&store, "id=5"), 0);
    assert_eq!(file(&paths.store_path("s")), before);
    assert_eq!(budget.held_bytes(), 0);
}

#[test]
fn a_fill_is_begun_only_for_vectors_of_the_stores_origin() {
    let scratch = Scratch::new("fill-origin");
    let id = identity();
    let mut store = Store::create(&scratch.paths(), "s", released(&id, RELEASE)).unwrap();
    let error = store
        .begin_fill(released(&id, OTHER_RELEASE))
        .expect_err("another release");
    assert_eq!(
        mismatch(error),
        (Some(RELEASE.to_string()), Some(OTHER_RELEASE.to_string()))
    );
    let error = store
        .begin_fill(VectorOrigin::without_release(&id))
        .expect_err("no release");
    assert_eq!(mismatch(error), (Some(RELEASE.to_string()), None));
    // A refused beginning leaves no transaction open: the next one begins.
    store
        .begin_fill(released(&id, RELEASE))
        .unwrap()
        .commit()
        .unwrap();
    assert!(store.is_empty().unwrap());
}
