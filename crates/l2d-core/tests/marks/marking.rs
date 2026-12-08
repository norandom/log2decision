//! Marking logs by phrase, regular expression and positions, on the fixture and on an
//! archive: the marked logs and the rows a mark set lists, and positions, names, labels
//! and queries that are refused.

use super::*;

#[test]
fn phrase_regex_and_positions_mark_the_expected_logs_on_the_fixture() {
    let (logs, summary, budget) = read(&fixture_path());
    // Row 121 has two fields and is a skipped record: 169 logs.
    assert_eq!(logs.len(), 169);
    assert_eq!(summary.skipped.len(), 1);
    assert_eq!(summary.skipped[0].position, 121);

    let phrase = MarkSet::mark(
        "union",
        Label::Bad,
        MarkQuery::Phrase {
            phrase: "UNION SELECT".into(),
        },
        &logs,
        &summary,
        &budget,
    )
    .unwrap();
    assert_eq!(phrase.positions(), UNION_SELECT);
    assert_eq!(phrase.count(), 4);
    assert_eq!(phrase.name(), "union");
    assert_eq!(phrase.label(), Label::Bad);
    assert_eq!(
        phrase.query(),
        &MarkQuery::Phrase {
            phrase: "UNION SELECT".into()
        }
    );
    let input = phrase.input().expect("a mark set of an input");
    assert_eq!(input.content_sha256, summary.content_sha256);
    assert_eq!(
        Path::new(&input.path),
        fixture_path().canonicalize().unwrap()
    );
    assert_eq!(input.archive_entries, None);
    assert!(phrase.store().is_none());
    assert!(phrase.ids(&budget).unwrap().is_empty());
    // The same logs as a plain scan of the rows: every text that contains the phrase.
    let scanned: Vec<u64> = logs
        .records()
        .filter(|record| record.text.contains("UNION SELECT"))
        .map(|record| record.first_position)
        .collect();
    assert_eq!(phrase.positions(), scanned);

    // A phrase is compared byte for byte: no other case, no syntax.
    let lower = MarkSet::mark(
        "lower",
        Label::Bad,
        MarkQuery::Phrase {
            phrase: "union select".into(),
        },
        &logs,
        &summary,
        &budget,
    )
    .unwrap();
    assert_eq!(lower.count(), 0);
    let dots = MarkSet::mark(
        "dots",
        Label::Good,
        MarkQuery::Phrase {
            phrase: "index.jsp?lang".into(),
        },
        &logs,
        &summary,
        &budget,
    )
    .unwrap();
    assert!(dots.count() > 0);
    assert!(
        logs.records()
            .filter(|record| dots.positions().contains(&record.first_position))
            .all(|record| record.text.contains("index.jsp?lang"))
    );

    let regex = MarkSet::mark(
        "drop",
        Label::Bad,
        MarkQuery::Regex {
            pattern: DROP_TABLE_PATTERN.into(),
        },
        &logs,
        &summary,
        &budget,
    )
    .unwrap();
    assert_eq!(regex.positions(), DROP_TABLE);
    assert_eq!(regex.count(), 8);

    let positions = MarkSet::mark(
        "picked",
        Label::Good,
        MarkQuery::Positions {
            positions: vec![8, 1, 7, 8],
        },
        &logs,
        &summary,
        &budget,
    )
    .unwrap();
    assert_eq!(positions.positions(), [1, 7, 8]);
    assert_eq!(positions.count(), 3);
    assert_eq!(positions.label(), Label::Good);
}

#[test]
fn a_mark_set_lists_the_marked_logs_of_a_frame() {
    let (logs, _, _) = read(&fixture_path());
    let set = mark(MarkQuery::Phrase {
        phrase: "UNION SELECT".into(),
    });
    let marked = set.marked_in(&logs).unwrap();
    assert_eq!(marked.len(), 4);
    let positions: Vec<u64> = marked
        .records()
        .map(|record| record.first_position)
        .collect();
    assert_eq!(positions, UNION_SELECT);
    assert!(
        texts(&marked)
            .iter()
            .all(|text| text.contains("UNION SELECT"))
    );
    // The rows are the frame's own: labels and groups as read.
    assert!(marked.records().all(|record| record.label == Label::Bad));
}

#[test]
fn positions_that_name_no_log_are_refused() {
    let (logs, summary, budget) = read(&fixture_path());
    // 64 repeats the text of 57: the log is named by 57. 121 is a skipped record, 999
    // is beyond the input.
    let error = MarkSet::mark(
        "picked",
        Label::Bad,
        MarkQuery::Positions {
            positions: vec![7, 64, 121, 999],
        },
        &logs,
        &summary,
        &budget,
    )
    .unwrap_err();
    let L2dError::InvalidInput { detail } = error else {
        panic!("expected InvalidInput, got {error:?}");
    };
    assert!(detail.contains("64, 121, 999"), "{detail}");
    assert!(detail.contains("3 positions"), "{detail}");
}

#[test]
fn unusable_names_labels_and_queries_are_refused() {
    let (logs, summary, budget) = read(&fixture_path());
    let attempt = |name: &str, label: Label, query: MarkQuery| {
        MarkSet::mark(name, label, query, &logs, &summary, &budget).unwrap_err()
    };
    let phrase = || MarkQuery::Phrase {
        phrase: "UNION".into(),
    };
    for name in ["", "../escape", ".hidden", "a/b", &"n".repeat(65)] {
        assert!(
            matches!(
                attempt(name, Label::Bad, phrase()),
                L2dError::InvalidInput { .. }
            ),
            "{name:?}"
        );
    }
    let unknown = attempt("x", Label::Unknown, phrase());
    assert!(
        matches!(&unknown, L2dError::InvalidInput { detail } if detail.contains("bad or good")),
        "{unknown:?}"
    );
    let empty = attempt(
        "x",
        Label::Bad,
        MarkQuery::Phrase {
            phrase: String::new(),
        },
    );
    assert!(matches!(empty, L2dError::InvalidInput { .. }));
    let broken = attempt(
        "x",
        Label::Bad,
        MarkQuery::Regex {
            pattern: "(unclosed".into(),
        },
    );
    assert!(
        matches!(&broken, L2dError::InvalidInput { detail } if detail.contains("(unclosed")),
        "{broken:?}"
    );
    let none = attempt(
        "x",
        Label::Bad,
        MarkQuery::Positions {
            positions: Vec::new(),
        },
    );
    assert!(matches!(none, L2dError::InvalidInput { .. }));
}

#[test]
fn marking_an_archive_gives_the_logs_of_the_same_lines() {
    let scratch = Scratch::new("archive");
    let lines = fixture_lines();
    assert_eq!(lines.len(), 200);
    let first = vec!["first entry, one line".to_string()];
    let path = scratch.archive(
        "fixture.zip",
        &[("logs/first.log", &first), ("logs/fixture.log", &lines)],
    );
    let settings = ZipInputSettings {
        entries: vec!["logs/*.log".into()],
        ..ZipInputSettings::default()
    };

    let mut budget = budget();
    let (set, summary) = MarkSet::mark_archive(
        "union",
        Label::Bad,
        MarkQuery::Phrase {
            phrase: "UNION SELECT".into(),
        },
        &path,
        &settings,
        &mut budget,
    )
    .unwrap();
    // The lines of the second entry (index 1), by the archive's own position encoding.
    let expected: Vec<u64> = UNION_SELECT
        .iter()
        .map(|&line| ArchivePosition { entry: 1, line }.pack())
        .collect();
    assert_eq!(set.positions(), expected);
    assert_eq!(set.count(), 4);
    assert_eq!(
        set.input().unwrap().content_sha256,
        summary.input.content_sha256
    );
    assert_eq!(
        set.input().unwrap().archive_entries.as_deref(),
        Some(&["logs/*.log".to_string()][..])
    );
    assert_eq!(summary.input.records, 201);
    set.require_input(&summary.input, Some(&settings.entries))
        .unwrap();
    // The same archive read with other entry patterns: its positions may name other
    // logs (another entry can be left out before the marked one), so it is refused,
    // and so is the archive taken for a plain file.
    let other = ["logs/fixture.log".to_string()];
    let error = set.require_input(&summary.input, Some(&other)).unwrap_err();
    assert!(
        matches!(&error, L2dError::Refused { reason }
            if reason.contains("logs/*.log") && reason.contains("logs/fixture.log")),
        "{error:?}"
    );
    let error = set.require_input(&summary.input, None).unwrap_err();
    assert!(
        matches!(&error, L2dError::Refused { reason } if reason.contains("archive")),
        "{error:?}"
    );
    // A mark set of a file is refused for an archive read of the same bytes.
    let (logs, file_summary, budget_file) = read(&fixture_path());
    let of_file = MarkSet::mark(
        "file",
        Label::Bad,
        MarkQuery::Phrase {
            phrase: "UNION SELECT".into(),
        },
        &logs,
        &file_summary,
        &budget_file,
    )
    .unwrap();
    let error = of_file
        .require_input(&file_summary, Some(&settings.entries))
        .unwrap_err();
    assert!(matches!(error, L2dError::Refused { .. }), "{error:?}");

    let (regex, _) = MarkSet::mark_archive(
        "drop",
        Label::Bad,
        MarkQuery::Regex {
            pattern: DROP_TABLE_PATTERN.into(),
        },
        &path,
        &settings,
        &mut budget,
    )
    .unwrap();
    let expected: Vec<u64> = DROP_TABLE
        .iter()
        .map(|&line| ArchivePosition { entry: 1, line }.pack())
        .collect();
    assert_eq!(regex.positions(), expected);

    let wanted = vec![
        ArchivePosition { entry: 0, line: 1 }.pack(),
        ArchivePosition { entry: 1, line: 7 }.pack(),
    ];
    let (picked, _) = MarkSet::mark_archive(
        "picked",
        Label::Good,
        MarkQuery::Positions {
            positions: wanted.clone(),
        },
        &path,
        &settings,
        &mut budget,
    )
    .unwrap();
    assert_eq!(picked.positions(), wanted);

    // A repeat (line 64 repeats line 57) names no log of the archive.
    let error = MarkSet::mark_archive(
        "picked",
        Label::Good,
        MarkQuery::Positions {
            positions: vec![ArchivePosition { entry: 1, line: 64 }.pack()],
        },
        &path,
        &settings,
        &mut budget,
    )
    .unwrap_err();
    assert!(matches!(error, L2dError::InvalidInput { .. }), "{error:?}");
}
