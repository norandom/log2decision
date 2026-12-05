//! Keys made under other conditions: changed options, changed and moved files, and
//! policy keys verified against path, text and coverage.

use super::*;

#[test]
fn changed_options_are_another_scope_and_refuse_keys_made_under_the_old_ones() {
    let dir = tempfile::tempdir().unwrap();
    let path = archive(
        dir.path(),
        "logs.zip",
        &[
            ("a.log", b"alpha one\nalpha two\n"),
            ("b.log", b"beta one\nalpha one\n"),
        ],
    );
    let all = ZipInputSettings::default();
    let only_a = ZipInputSettings {
        entries: vec!["a.log".into()],
        ..ZipInputSettings::default()
    };
    let shorter = ZipInputSettings {
        max_record_bytes: 4_096,
        ..ZipInputSettings::default()
    };
    let whole = open_archive(&path, &all, &settings(dir.path(), "all"));
    let filtered = open_archive(&path, &only_a, &settings(dir.path(), "only-a"));
    let limited = open_archive(&path, &shorter, &settings(dir.path(), "shorter"));
    assert_ne!(whole.handle(), filtered.handle());
    assert_ne!(whole.handle(), limited.handle());
    assert_eq!((whole.originals(), whole.occurrences()), (3, 4));
    assert_eq!((filtered.originals(), filtered.occurrences()), (2, 2));
    assert_eq!(filtered.completeness().entries_excluded, 1);
    // The same options give the same handle again.
    let again = open_archive(&path, &all, &settings(dir.path(), "again"));
    assert_eq!(whole.handle(), again.handle());

    let selection = search_archive(&path, &all, SearchQuery::literal("alpha"));
    assert_eq!(joined_selection(&whole, &selection).unwrap().len(), 2);
    let error = joined_selection(&filtered, &selection).unwrap_err();
    assert!(matches!(error, JoinError::Filters { .. }), "{error}");
    let error = joined_selection(&limited, &selection).unwrap_err();
    assert!(matches!(error, JoinError::Interpretation { .. }), "{error}");

    // A file read with other columns is another interpretation of the same bytes.
    let csv = file(
        dir.path(),
        "cases.csv",
        "text,note,label\nfirst,alpha,bad\nsecond,alpha,good\n",
    );
    let by_text = LabelledAdapter::new(LabelledFormat::Csv);
    let by_note = LabelledAdapter::new(LabelledFormat::Csv).with_text_column("note");
    let open = |adapter: &LabelledAdapter, work: &str| {
        Scope::open_file(&csv, adapter, &settings(dir.path(), work), &mut budget())
            .unwrap()
            .0
    };
    let (texts, notes) = (open(&by_text, "texts"), open(&by_note, "notes"));
    assert_ne!(texts.handle(), notes.handle());
    assert_eq!((texts.originals(), notes.originals()), (2, 1));
    let (logs, summary, _) = by_text.read_with(&csv, &mut budget()).unwrap();
    let selection = SelectionSet::search_input(
        "second",
        SearchQuery::literal("second"),
        SearchSettings::default(),
        &logs,
        &summary,
        &budget(),
    )
    .unwrap();
    assert_eq!(joined_selection(&texts, &selection).unwrap().len(), 1);
    let error = joined_selection(&notes, &selection).unwrap_err();
    assert!(matches!(error, JoinError::Interpretation { .. }), "{error}");
}

#[test]
fn changed_and_moved_files_are_surfaced_as_incompatible() {
    let dir = tempfile::tempdir().unwrap();
    let path = file(dir.path(), "auth.log", "login failed\nlogin ok\n");
    let open = |path: &Path, work: &str| {
        Scope::open_file(
            path,
            &LinesAdapter,
            &settings(dir.path(), work),
            &mut budget(),
        )
        .unwrap()
        .0
    };
    let before = open(&path, "before");
    let (logs, summary, _) = LinesAdapter.read_with(&path, &mut budget()).unwrap();
    let selection = SelectionSet::search_input(
        "failed",
        SearchQuery::literal("failed"),
        SearchSettings::default(),
        &logs,
        &summary,
        &budget(),
    )
    .unwrap();
    let report = policy_report(
        Some(policy_source(&before, &path)),
        &[(
            log_id(&path.to_string_lossy(), "login failed"),
            "login failed",
        )],
    );
    assert_eq!(joined_selection(&before, &selection).unwrap().len(), 1);
    assert_eq!(joined_policy(&before, &report).unwrap().len(), 1);

    // The moved file has the same bytes, but policy IDs name the old path.
    let moved = dir.path().join("moved.log");
    std::fs::copy(&path, &moved).unwrap();
    let elsewhere = open(&moved, "moved");
    let error = joined_policy(&elsewhere, &report).unwrap_err();
    assert!(matches!(error, JoinError::PolicyPath { .. }), "{error}");

    // The changed file is another revision under the same path.
    std::fs::write(&path, "login failed\nlogin ok\nlogin failed again\n").unwrap();
    let after = open(&path, "after");
    assert_ne!(before.handle(), after.handle());
    for error in [
        joined_selection(&after, &selection).unwrap_err(),
        joined_policy(&after, &report).unwrap_err(),
    ] {
        assert!(matches!(error, JoinError::SourceChanged { .. }), "{error}");
        let L2dError::Refused { reason } = L2dError::from(error) else {
            panic!("an incompatible mapping is a refusal");
        };
        assert!(reason.contains(&summary.content_sha256), "{reason}");
    }
}

#[test]
fn policy_keys_are_verified_against_path_text_and_coverage() {
    let dir = tempfile::tempdir().unwrap();
    let path = file(
        dir.path(),
        "auth.log",
        "login failed\nlogin ok\nlogin failed\n",
    );
    let scope = Scope::open_file(
        &path,
        &LinesAdapter,
        &settings(dir.path(), "work"),
        &mut budget(),
    )
    .unwrap()
    .0;
    let source = || Some(policy_source(&scope, &path));
    let id = |text: &str| log_id(&path.to_string_lossy(), text);

    let good = policy_report(
        source(),
        &[
            (id("login ok"), "login ok"),
            (id("login failed"), "login failed"),
        ],
    );
    let rows = joined_policy(&scope, &good).unwrap();
    // Decisions keep the report's order; each names one original with its count.
    assert_eq!(rows, [(2, 1, id("login ok")), (1, 2, id("login failed"))]);

    let unbound = policy_report(None, &[(id("login ok"), "login ok")]);
    let error = joined_policy(&scope, &unbound).unwrap_err();
    assert!(matches!(error, JoinError::Unverified { .. }), "{error}");

    let mut legacy = policy_source(&scope, &path);
    legacy.as_object_mut().unwrap().remove("interpretation");
    let error = joined_policy(
        &scope,
        &policy_report(Some(legacy), &[(id("login ok"), "login ok")]),
    )
    .unwrap_err();
    assert!(matches!(error, JoinError::Unverified { .. }), "{error}");

    let drifted = policy_report(source(), &[(id("login ok"), "login failed")]);
    let error = joined_policy(&scope, &drifted).unwrap_err();
    assert!(matches!(error, JoinError::Drift { .. }), "{error}");

    let outside = policy_report(source(), &[(id("never read"), "never read")]);
    let error = joined_policy(&scope, &outside).unwrap_err();
    assert!(matches!(error, JoinError::Unknown { .. }), "{error}");

    let twice = policy_report(
        source(),
        &[(id("login ok"), "login ok"), (id("login ok"), "login ok")],
    );
    let error = joined_policy(&scope, &twice).unwrap_err();
    assert!(
        matches!(
            error,
            JoinError::Ambiguous {
                original: OriginalId(2),
                ..
            }
        ),
        "{error}"
    );
}
