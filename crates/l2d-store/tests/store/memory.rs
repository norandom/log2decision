//! Memory (requirement 12): the stored rows do not depend on the batch size, free
//! memory is read before every batch, and an add that does not fit is refused, or
//! rolled back, with the budget handed back.

use super::*;

// ---------------------------------------------------------------------------------------
// Memory (requirement 12)
// ---------------------------------------------------------------------------------------

#[test]
fn the_stored_rows_do_not_depend_on_the_batch_size() {
    let logs = fixture_logs();
    let frame = rows(&logs, SOURCE, 1);
    let wanted = expected(&logs, SOURCE, 1);
    for batch_rows in [Some(1), Some(7), Some(64), Some(169), Some(1024), None] {
        let scratch = Scratch::new("batch-size");
        let paths = scratch.paths();
        let mut store =
            Store::create(&paths, "s", VectorOrigin::without_release(&identity())).unwrap();
        let mut budget = budget_with(None, batch_rows);
        let report = store
            .add_with(
                &frame,
                VectorOrigin::without_release(&identity()),
                &mut budget,
            )
            .unwrap();
        assert_eq!((report.rows, report.added, report.repeated), (169, 169, 0));
        let largest = batch_rows.unwrap_or(65_536);
        assert_eq!(report.plan.batch_rows, largest, "{batch_rows:?}");
        assert_eq!(report.plan.max_rows_used, largest, "{batch_rows:?}");
        assert_eq!(report.plan.overridden, batch_rows.is_some());
        assert!(report.plan.changes.is_empty());
        drop(store);
        assert_eq!(dump(&paths.store_path("s")), wanted, "{batch_rows:?}");
        assert_fts_consistent(&paths.store_path("s"));
        for phrase in ["UNION SELECT", "' OR '1'='1"] {
            assert_eq!(
                fts_ids(&paths.store_path("s"), phrase),
                scan_ids(&logs, SOURCE, phrase),
                "{batch_rows:?}"
            );
        }
    }
}

#[test]
fn free_memory_is_read_before_every_batch_and_the_batch_follows_it() {
    let logs = synthetic_logs(6_000);
    let frame = rows(&logs, "synthetic", 1);

    // Steady memory: the reference.
    let steady = Scratch::new("steady");
    let mut store = Store::create(
        &steady.paths(),
        "s",
        VectorOrigin::without_release(&identity()),
    )
    .unwrap();
    let report = store
        .add_with(
            &frame,
            VectorOrigin::without_release(&identity()),
            &mut budget_with(None, Some(2_048)),
        )
        .unwrap();
    assert!(report.plan.changes.is_empty());
    drop(store);
    let wanted = dump(&steady.paths().store_path("s"));
    assert_eq!(wanted.len(), 6_000);

    // Free memory at the start 8 GiB, so the reserve is 2 GiB. Then, before the batches:
    // 8 GiB, 1 GiB (below the reserve: halve), 1 GiB (already the smallest), 8 GiB
    // (recovered: double).
    let readings = Arc::new(AtomicU64::new(0));
    let counter = Arc::clone(&readings);
    let settings = MemorySettings {
        max_batch_rows: Some(2_048),
        ..MemorySettings::default()
    };
    let mut budget = MemoryBudget::observe_with(&settings, move || {
        Ok(match counter.fetch_add(1, Ordering::Relaxed) {
            2 | 3 => GIB,
            _ => 8 * GIB,
        })
    })
    .unwrap();
    let moving = Scratch::new("moving");
    let mut store = Store::create(
        &moving.paths(),
        "s",
        VectorOrigin::without_release(&identity()),
    )
    .unwrap();
    let report = store
        .add_with(
            &frame,
            VectorOrigin::without_release(&identity()),
            &mut budget,
        )
        .unwrap();
    drop(store);

    // Once at the start and once before each of the four batches.
    assert_eq!(readings.load(Ordering::Relaxed), 5);
    let changes: Vec<_> = report
        .plan
        .changes
        .iter()
        .map(|change| {
            (
                change.at_row,
                change.from_rows,
                change.to_rows,
                change.cause,
                change.free_bytes,
            )
        })
        .collect();
    assert_eq!(
        changes,
        [
            (2_048, 2_048, 1_024, BatchCause::BelowReserve, GIB),
            (4_096, 1_024, 2_048, BatchCause::Recovered, 8 * GIB),
        ]
    );
    assert_eq!(report.plan.min_rows_used, 1_024);
    assert_eq!(report.plan.max_rows_used, 2_048);
    assert_eq!(
        (report.rows, report.added, report.repeated),
        (6_000, 6_000, 0)
    );
    // Requirement 12.6: the same store whatever the batches were.
    assert_eq!(dump(&moving.paths().store_path("s")), wanted);
    assert_fts_consistent(&moving.paths().store_path("s"));
}

#[test]
fn an_add_that_does_not_fit_the_memory_limit_is_refused_before_anything_is_written() {
    let scratch = Scratch::new("refused");
    let paths = scratch.paths();
    let logs = three_logs();
    let mut store = Store::create(&paths, "s", VectorOrigin::without_release(&identity())).unwrap();
    let before = std::fs::read(paths.store_path("s")).unwrap();

    // 33 MiB: 32 MiB are the tool's own, 1 MiB is left, less than the store's own share.
    let limit = 33 * MIB;
    const { assert!(ADD_FIXED_BYTES > MIB) };
    let mut budget = budget_with(Some(limit), None);
    let left = budget.left_bytes();
    let error = store
        .add_with(
            &rows(&logs, "a.log", 1),
            VectorOrigin::without_release(&identity()),
            &mut budget,
        )
        .expect_err("one mebibyte is not enough");
    let StoreError::Memory(inner) = &error else {
        panic!("expected Memory, got {error:?}");
    };
    let L2dError::Refused { reason } = inner else {
        panic!("expected a refusal, got {inner:?}");
    };
    // Requirement 12.4: the memory needed and the memory available.
    assert!(reason.contains(&limit.to_string()), "{reason}");
    assert!(reason.contains(&ADD_FIXED_BYTES.to_string()), "{reason}");
    assert!(reason.contains(&MIB.to_string()), "{reason}");
    assert_eq!(L2dError::from(error.clone()), inner.clone());
    assert_eq!(error.to_string(), inner.to_string());
    // The budget is handed back as it came.
    assert_eq!(budget.left_bytes(), left);
    assert_eq!(store.len().unwrap(), 0);
    drop(store);
    assert_eq!(std::fs::read(paths.store_path("s")).unwrap(), before);

    // The smallest limit that is enough for the store's share and these three rows.
    let mut store = Store::open(&paths, "s").unwrap();
    let mut enough = budget_with(Some(32 * MIB + ADD_FIXED_BYTES + MIB), None);
    store
        .add_with(
            &rows(&logs, "a.log", 1),
            VectorOrigin::without_release(&identity()),
            &mut enough,
        )
        .expect("the store's share and a mebibyte for the rows");
}

#[test]
fn add_counts_its_own_share_on_top_of_what_the_caller_holds_and_hands_it_back() {
    let scratch = Scratch::new("held");
    let paths = scratch.paths();
    let logs = three_logs();
    let mut store = Store::create(&paths, "s", VectorOrigin::without_release(&identity())).unwrap();

    // The caller holds a logs frame of 20 MiB within a limit of 64 MiB: 12 MiB are left,
    // less than the store's share.
    let mut budget = budget_with(Some(64 * MIB), None);
    budget.hold(20 * MIB);
    const {
        assert!(
            ADD_FIXED_BYTES > 12 * MIB,
            "the test assumes a larger share"
        )
    };
    let left = budget.left_bytes();
    let error = store
        .add_with(
            &rows(&logs, "a.log", 1),
            VectorOrigin::without_release(&identity()),
            &mut budget,
        )
        .expect_err("what the caller holds counts");
    assert!(matches!(
        error,
        StoreError::Memory(L2dError::Refused { .. })
    ));
    assert_eq!(budget.left_bytes(), left);

    // With 1 MiB held there is room, and afterwards the caller's 1 MiB is held again.
    budget.hold(MIB);
    let left = budget.left_bytes();
    store
        .add_with(
            &rows(&logs, "a.log", 1),
            VectorOrigin::without_release(&identity()),
            &mut budget,
        )
        .unwrap();
    assert_eq!(budget.left_bytes(), left);
    assert_eq!(store.len().unwrap(), 3);
}

/// What the reviewer's probe found: the budget refuses before the third batch. The rows
/// of the first two batches are rolled back, the budget is handed back, and the store
/// can be used.
#[test]
fn a_refusal_between_batches_rolls_the_add_back_and_hands_the_budget_back() {
    let scratch = Scratch::new("midway");
    let paths = scratch.paths();
    let logs = synthetic_logs(5_000);
    let frame = rows(&logs, "synthetic", 1);
    let mut store = Store::create(&paths, "s", VectorOrigin::without_release(&identity())).unwrap();
    let already = logs_of(&[record("already there", Label::Good, None, 1)]);
    store
        .add_with(
            &rows(&already, "a.log", 1),
            VectorOrigin::without_release(&identity()),
            &mut budget(),
        )
        .unwrap();
    let before = std::fs::read(paths.store_path("s")).unwrap();

    // 8 GiB free at the start and before the first two batches, then 1,000 bytes.
    let readings = Arc::new(AtomicU64::new(0));
    let counter = Arc::clone(&readings);
    let settings = MemorySettings {
        max_batch_rows: Some(1_024),
        ..MemorySettings::default()
    };
    let mut budget = MemoryBudget::observe_with(&settings, move || {
        Ok(match counter.fetch_add(1, Ordering::Relaxed) {
            0..=2 => 8 * GIB,
            _ => 1_000,
        })
    })
    .unwrap();
    budget.hold(12_345);
    let left = budget.left_bytes();

    let error = store
        .add_with(
            &frame,
            VectorOrigin::without_release(&identity()),
            &mut budget,
        )
        .expect_err("1,000 free bytes are not enough for a batch");
    let StoreError::Memory(L2dError::Refused { reason }) = &error else {
        panic!("expected a memory refusal, got {error:?}");
    };
    // Requirement 12.4: needed, available, and how far the add had come.
    assert!(reason.contains("1000 bytes"), "{reason}");
    assert!(reason.contains("2048 rows"), "{reason}");
    // In the store's terms: its own share is named as such, not as rows that were read,
    // and the rows written are said to be rolled back.
    assert!(!reason.contains("rows read so far"), "{reason}");
    let own = ADD_FIXED_BYTES + ADD_TEXT_FACTOR * longest_text(&logs);
    assert!(
        reason.contains(&format!("{own} bytes are the store's own share")),
        "{reason}"
    );
    assert!(reason.contains("rolled back"), "{reason}");

    assert_eq!(
        budget.left_bytes(),
        left,
        "the caller's 12,345 bytes are held again"
    );
    assert_eq!(store.len().unwrap(), 1);
    drop(store);
    assert_eq!(std::fs::read(paths.store_path("s")).unwrap(), before);
    assert_fts_consistent(&paths.store_path("s"));

    let mut store = Store::open(&paths, "s").unwrap();
    let report = store
        .add_with(
            &frame,
            VectorOrigin::without_release(&identity()),
            &mut budget_with(None, Some(1_024)),
        )
        .expect("with memory the same frame is added");
    assert_eq!((report.added, report.repeated), (5_000, 0));
    drop(store);
    assert_fts_consistent(&paths.store_path("s"));
}
