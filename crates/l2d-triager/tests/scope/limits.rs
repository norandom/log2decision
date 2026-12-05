//! Input and room a scope does not have: skipped, incomplete and unsupported input, no
//! room on disk for a scope or a join, and a count at the reader's ceiling.

use super::*;

#[test]
fn skipped_incomplete_and_unsupported_input_is_counted_with_units_and_reasons() {
    let dir = tempfile::tempdir().unwrap();
    let long = "x".repeat(200);
    let path = archive(
        dir.path(),
        "logs.zip",
        &[
            ("a.log", format!("kept\n{long}\nkept\n").as_bytes()),
            ("b.bin", b"\x00\x01\x02 not text\n"),
            ("c.txt", b"outside the filter\n"),
        ],
    );
    let zip = ZipInputSettings {
        entries: vec!["a.log".into(), "b.bin".into()],
        max_record_bytes: 64,
        ..ZipInputSettings::default()
    };
    let (scope, summary) =
        Scope::open_archive(&path, &zip, &settings(dir.path(), "work"), &mut budget()).unwrap();
    let completeness = scope.completeness();
    assert!(!completeness.complete);
    assert_eq!(completeness.records_scanned, summary.input.records);
    assert_eq!(completeness.skipped_records, 1);
    assert_eq!((completeness.originals, completeness.occurrences), (1, 2));
    assert_eq!(completeness.entries_read, 1);
    assert_eq!(completeness.entries_unsupported, 1);
    assert_eq!(completeness.entries_incomplete, 0);
    assert_eq!(completeness.entries_excluded, 1);
    let reason = |unit: Unit| {
        completeness
            .reasons
            .iter()
            .filter(|reason| reason.unit == unit)
            .map(|reason| (reason.count, reason.reason.as_str()))
            .collect::<Vec<_>>()
    };
    assert_eq!(
        reason(Unit::Records),
        [(1, summary.input.skipped[0].reason.as_str())]
    );
    assert_eq!(
        reason(Unit::Entries),
        [(1, "matches no entry pattern"), (1, "not text")]
    );
}

#[test]
fn a_scope_without_room_on_disk_is_refused_with_both_figures() {
    let dir = tempfile::tempdir().unwrap();
    let path = file(dir.path(), "auth.log", "login failed\nlogin ok\n");
    let settings = ScopeSettings {
        free_disk_bytes: Some(1_000),
        ..settings(dir.path(), "work")
    };
    let error = Scope::open_file(&path, &LinesAdapter, &settings, &mut budget()).unwrap_err();
    let L2dError::Refused { reason } = error else {
        panic!("{error:?}");
    };
    assert!(reason.contains("(1000 bytes)"), "{reason}");
    assert!(reason.contains("locator index"), "{reason}");
    assert!(!dir.path().join("work").exists(), "nothing is left behind");

    // A work directory that holds something is never written into.
    std::fs::create_dir_all(dir.path().join("used")).unwrap();
    std::fs::write(dir.path().join("used").join("other"), "kept").unwrap();
    let error = Scope::open_file(
        &path,
        &LinesAdapter,
        &ScopeSettings::new(dir.path().join("used")),
        &mut budget(),
    )
    .unwrap_err();
    assert!(matches!(error, L2dError::Refused { .. }), "{error:?}");
    assert_eq!(
        std::fs::read_to_string(dir.path().join("used").join("other")).unwrap(),
        "kept"
    );
}

#[test]
fn a_join_without_room_for_its_bits_notes_them_on_disk_and_resolves_the_same_originals() {
    use l2d_core::memory::PROCESS_BASELINE_BYTES;
    use l2d_triager::scope::JOIN_FIXED_BYTES;

    let dir = tempfile::tempdir().unwrap();
    let path = mixed_archive(dir.path());
    let zip = ZipInputSettings::default();
    let scope = open_archive(&path, &zip, &settings(dir.path(), "work"));
    let keys = || {
        (1..=2_500u64).map(|line| NativeKey::Position(ArchivePosition { entry: 0, line }.pack()))
    };
    let join = |budget: &mut MemoryBudget| {
        let mut rows = Joined::new();
        scope
            .join_keys(scope.source(), keys(), budget, |_, original| {
                rows.push((
                    original.id.0,
                    original.occurrences,
                    original.native_id.to_hex(),
                ));
                Ok(())
            })
            .map(|report| (report, rows))
    };
    let (wide_report, wide) = join(&mut budget()).unwrap();
    assert_eq!((wide_report.keys, wide_report.occurrences), (2_500, 10_000));

    // 2,500 originals take 313 bytes of bits: 100 bytes beside the fixed share do not.
    let usable = 64 * 1024 * 1024;
    let tight = |left: u64| {
        let settings = MemorySettings {
            memory_limit_bytes: Some(PROCESS_BASELINE_BYTES + usable),
            ..MemorySettings::default()
        };
        let mut budget = MemoryBudget::observe_with(&settings, || Ok(8 * GIB)).unwrap();
        budget.hold(usable - left);
        budget
    };
    let mut budget = tight(JOIN_FIXED_BYTES + 100);
    assert!(!budget.usage().report().spilled);
    let (report, rows) = join(&mut budget).unwrap();
    assert!(budget.usage().report().spilled, "the bits went to disk");
    assert_eq!(budget.held_bytes(), usable - JOIN_FIXED_BYTES - 100);
    assert_eq!((report, rows), (wide_report, wide));
    // A repeated key is found on disk as it is in memory.
    let error = scope
        .join_keys(
            scope.source(),
            keys().chain(keys().take(1)),
            &mut tight(JOIN_FIXED_BYTES + 100),
            |_, _| Ok(()),
        )
        .unwrap_err();
    assert!(matches!(error, JoinError::Ambiguous { .. }), "{error}");

    // Without the fixed share the join is refused with the figures, and nothing is held.
    let mut budget = tight(JOIN_FIXED_BYTES - 1);
    let error = join(&mut budget).unwrap_err();
    let JoinError::Failed(L2dError::Refused { reason }) = error else {
        panic!("{error}");
    };
    assert!(
        reason.contains("(4096 bytes)") && reason.contains("(4095 bytes)"),
        "{reason}"
    );
    assert_eq!(budget.held_bytes(), usable - JOIN_FIXED_BYTES + 1);
}

#[test]
fn an_original_whose_count_reached_the_readers_ceiling_is_refused() {
    let dir = tempfile::tempdir().unwrap();
    let flooded = store(
        dir.path(),
        "flooded",
        &[("login ok", 1), ("flood", u32::MAX)],
    );
    let error =
        Scope::open_store(&flooded, &settings(dir.path(), "work"), &mut budget()).unwrap_err();
    let L2dError::Refused { reason } = error else {
        panic!("{error:?}");
    };
    assert!(reason.contains("4294967295"), "{reason}");
    assert!(reason.contains("exact count is unknown"), "{reason}");
    assert!(!dir.path().join("work").exists(), "nothing is left behind");
}
