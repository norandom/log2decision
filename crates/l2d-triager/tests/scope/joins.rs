//! Originals and exact joins: duplicate texts across archive entries, batch sizes,
//! readers, spill and index placement, unrelated snapshots, and quoted multi-line CSV
//! records.

use super::*;

#[test]
fn duplicate_texts_across_archive_entries_are_one_original_with_its_first_locator_and_exact_count()
{
    let dir = tempfile::tempdir().unwrap();
    let path = archive(
        dir.path(),
        "logs.zip",
        &[
            (
                "a.log",
                b"login failed user=a\nlogin failed user=b\nlogin failed user=a\n",
            ),
            ("b.log", b"ping\nlogin failed user=a\nlogin failed user=c\n"),
        ],
    );
    let zip = ZipInputSettings::default();
    let (scope, summary) =
        Scope::open_archive(&path, &zip, &settings(dir.path(), "work"), &mut budget()).unwrap();
    assert_eq!(scope.originals(), 4);
    assert_eq!(scope.occurrences(), 6);
    assert_eq!(summary.input.records, 6);
    let completeness = scope.completeness();
    assert!(completeness.complete);
    assert_eq!(completeness.records_scanned, 6);
    assert_eq!(completeness.occurrences, 6);
    assert_eq!(completeness.originals, 4);
    assert_eq!(completeness.entries_read, 2);

    let selection = search_archive(&path, &zip, SearchQuery::literal("login failed"));
    let mut found: Vec<Original> = Vec::new();
    let report = scope
        .join_selection(&selection, &mut budget(), |member, original| {
            assert_eq!(*member, Member::Position(original.id.0));
            found.push(original.clone());
            Ok(())
        })
        .unwrap();
    assert_eq!(
        (report.keys, report.originals, report.occurrences),
        (3, 3, 5)
    );
    // The text of both entries is one original, located where it was first read.
    let repeated = &found[0];
    assert_eq!(repeated.first, Locator::ArchiveLine { entry: 0, line: 1 });
    assert_eq!(repeated.occurrences, 3);
    assert_eq!(
        repeated.native_id.to_hex(),
        log_id(&path.to_string_lossy(), "login failed user=a")
    );
    assert_eq!(found[1].first, Locator::ArchiveLine { entry: 0, line: 2 });
    assert_eq!(found[1].occurrences, 1);
    assert_eq!(found[2].first, Locator::ArchiveLine { entry: 1, line: 3 });
    // A handle of this scope names the same original again.
    assert_eq!(
        scope.original(repeated.id).unwrap().as_ref(),
        Some(repeated)
    );
    // A later occurrence is no original of its own: its position resolves to nothing.
    let later = ArchivePosition { entry: 1, line: 2 }.pack();
    assert_eq!(scope.original(OriginalId(later)).unwrap(), None);
    let error = scope
        .join_keys(
            scope.source(),
            [NativeKey::Position(later)],
            &mut budget(),
            |_, _| Ok(()),
        )
        .unwrap_err();
    assert!(matches!(error, JoinError::Unknown { .. }), "{error}");
}

#[test]
fn joins_are_exact_across_batch_sizes_readers_dedup_spill_and_index_placement() {
    let dir = tempfile::tempdir().unwrap();
    let path = mixed_archive(dir.path());
    let zip = ZipInputSettings::default();
    let selection = search_archive(&path, &zip, SearchQuery::regex(r"^denied request \d+5 "));
    assert!(selection.members().len() > 20);
    // Score part rows name an entry and a line; the first entry introduces 2,500 texts.
    let score_rows: Vec<u64> = (1..=2_500u64)
        .step_by(11)
        .map(|line| ArchivePosition { entry: 0, line }.pack())
        .collect();

    let mut expected: Option<(String, u64, u64, Joined, Joined, Joined)> = None;
    let mut run = 0;
    let mut on_disk = 0;
    for max_batch_rows in [None, Some(64), Some(1_000)] {
        for entries_at_once in [Some(1), Some(2)] {
            for dedup_set_texts in [None, Some(100)] {
                for index in [IndexPlacement::MemoryWhenAdmitted, IndexPlacement::Disk] {
                    run += 1;
                    let zip = ZipInputSettings {
                        entries_at_once,
                        ..ZipInputSettings::default()
                    };
                    let settings = ScopeSettings {
                        index,
                        dedup_set_texts,
                        ..settings(dir.path(), &format!("work-{run}"))
                    };
                    let mut budget = budget_of(max_batch_rows);
                    let (scope, _) =
                        Scope::open_archive(&path, &zip, &settings, &mut budget).unwrap();
                    assert_eq!(budget.held_bytes(), 0, "nothing stays held in the budget");
                    assert_eq!(scope.index_on_disk(), index == IndexPlacement::Disk);
                    assert_eq!(scope.dedup_on_disk(), dedup_set_texts.is_some());
                    assert_eq!(scope.archive_readers(), entries_at_once);
                    on_disk += u32::from(scope.index_on_disk());

                    let policy = policy_report(
                        Some(policy_source(&scope, &path)),
                        &[7u64, 0, 2_499, 1_234]
                            .map(|n| {
                                let text = format!(
                                    "{} request {n} from 203.0.113.{}",
                                    if n % 7 == 0 { "denied" } else { "served" },
                                    n % 250
                                );
                                (log_id(&path.to_string_lossy(), &text), text)
                            })
                            .iter()
                            .map(|(id, text)| (id.clone(), text.as_str()))
                            .collect::<Vec<_>>(),
                    );
                    let mut scores = Joined::new();
                    scope
                        .join_keys(
                            scope.source(),
                            score_rows.iter().map(|row| NativeKey::Position(*row)),
                            &mut budget,
                            |index, original| {
                                assert_eq!(original.id.0, score_rows[index as usize]);
                                scores.push((
                                    original.id.0,
                                    original.occurrences,
                                    original.native_id.to_hex(),
                                ));
                                Ok(())
                            },
                        )
                        .unwrap();
                    let found = (
                        scope.handle().to_string(),
                        scope.originals(),
                        scope.occurrences(),
                        joined_selection(&scope, &selection).unwrap(),
                        joined_policy(&scope, &policy).unwrap(),
                        scores,
                    );
                    match &expected {
                        None => {
                            assert_eq!((found.1, found.2), (2_500, 10_000));
                            assert_eq!(found.3.len(), selection.members().len());
                            assert_eq!(found.4.len(), 4);
                            expected = Some(found);
                        }
                        Some(expected) => assert_eq!(
                            &found, expected,
                            "batch {max_batch_rows:?}, readers {entries_at_once:?}, dedup \
                             {dedup_set_texts:?}, index {index:?}"
                        ),
                    }
                }
            }
        }
    }
    assert_eq!(on_disk, 12);
}

#[test]
fn identical_text_in_unrelated_snapshots_is_not_joined() {
    let dir = tempfile::tempdir().unwrap();
    let content = "shared text\nonly here\n";
    let first = file(dir.path(), "first.log", content);
    let second = file(dir.path(), "second.log", content);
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
    let (one, two) = (open(&first, "one"), open(&second, "two"));
    assert_ne!(one.handle(), two.handle());
    // The same bytes read the same way: only the source identity differs.
    let key = |scope: &Scope| scope.original(OriginalId(1)).unwrap().unwrap();
    assert_eq!(key(&one).occurrences, key(&two).occurrences);
    assert_ne!(key(&one).native_id, key(&two).native_id);

    let (logs, summary, _) = LinesAdapter.read_with(&second, &mut budget()).unwrap();
    let selection = SelectionSet::search_input(
        "shared",
        SearchQuery::literal("shared"),
        SearchSettings::default(),
        &logs,
        &summary,
        &budget(),
    )
    .unwrap();
    assert_eq!(joined_selection(&two, &selection).unwrap().len(), 1);
    let error = joined_selection(&one, &selection).unwrap_err();
    assert!(matches!(error, JoinError::Path { .. }), "{error}");

    let report = policy_report(
        Some(policy_source(&two, &second)),
        &[(
            log_id(&second.to_string_lossy(), "shared text"),
            "shared text",
        )],
    );
    assert_eq!(joined_policy(&two, &report).unwrap().len(), 1);
    let error = joined_policy(&one, &report).unwrap_err();
    assert!(matches!(error, JoinError::PolicyPath { .. }), "{error}");
    assert!(error.to_string().contains("replay"), "{error}");
}

#[test]
fn quoted_multiline_csv_joins_by_logical_record_not_by_physical_line() {
    let dir = tempfile::tempdir().unwrap();
    let path = file(
        dir.path(),
        "cases.csv",
        "text,label\n\"first line\nsecond line\",bad\nplain,good\n\"another\nmulti\nline\",bad\nplain,good\n",
    );
    let adapter = LabelledAdapter::new(LabelledFormat::Csv);
    let (scope, summary) = Scope::open_file(
        &path,
        &adapter,
        &settings(dir.path(), "work"),
        &mut budget(),
    )
    .unwrap();
    assert_eq!(summary.records, 4);
    assert_eq!((scope.originals(), scope.occurrences()), (3, 4));

    let (logs, summary, _) = adapter.read_with(&path, &mut budget()).unwrap();
    let selection = SelectionSet::search_input(
        "another",
        SearchQuery::literal("another"),
        SearchSettings::default(),
        &logs,
        &summary,
        &budget(),
    )
    .unwrap();
    // The third logical record starts on the fifth physical line.
    assert_eq!(selection.members(), [Member::Position(3)]);
    let mut found = Vec::new();
    scope
        .join_selection(&selection, &mut budget(), |_, original| {
            found.push(original.clone());
            Ok(())
        })
        .unwrap();
    assert_eq!(found.len(), 1);
    assert_eq!(found[0].first, Locator::FileRecord { position: 3 });
    assert_eq!(
        found[0].native_id.to_hex(),
        log_id(&path.to_string_lossy(), "another\nmulti\nline")
    );
    let plain = scope.original(OriginalId(2)).unwrap().unwrap();
    assert_eq!(plain.occurrences, 2);
    // Physical line numbers are not record positions.
    for line in [5, 8] {
        let error = scope
            .join_keys(
                scope.source(),
                [NativeKey::Position(line)],
                &mut budget(),
                |_, _| Ok(()),
            )
            .unwrap_err();
        assert!(matches!(error, JoinError::Unknown { .. }), "{error}");
    }
}
