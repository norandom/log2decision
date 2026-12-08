//! Add, restart: the id, the rows frame, added logs that survive a restart, the plan of
//! the default add, repeated ids that add their occurrences, another source, and an
//! empty frame; and (section Encoder identity) vectors of another identity are refused,
//! naming both.

use super::*;

// ---------------------------------------------------------------------------------------
// Add, restart
// ---------------------------------------------------------------------------------------

#[test]
fn the_id_is_the_sha256_of_source_and_text() {
    let source = "data/x.log";
    let text = "GET /a?x=1";
    let mut hasher = Sha256::new();
    hasher.update((source.len() as u64).to_le_bytes());
    hasher.update(source.as_bytes());
    hasher.update(text.as_bytes());
    let expected: String = hasher
        .finalize()
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect();
    assert_eq!(log_id(source, text), expected);
    assert_eq!(log_id(source, text).len(), 64);
    // The length prefix keeps source and text apart.
    assert_ne!(log_id("ab", "c"), log_id("a", "bc"));
    assert_ne!(log_id("a", "b"), log_id("b", "a"));
}

#[test]
fn the_rows_frame_has_the_documented_schema() {
    let logs = three_logs();
    let frame = rows(&logs, "a.log", 1);
    assert_eq!(**frame.schema(), rows_schema());
    let names: Vec<&str> = frame
        .get_column_names()
        .into_iter()
        .map(|name| name.as_str())
        .collect();
    assert_eq!(
        names,
        [
            "text",
            "source",
            "occurrences",
            "label",
            "group",
            "truncated",
            "text_longer_than_input",
            "empty",
            "vector"
        ]
    );
    assert_eq!(frame.height(), 3);

    let vectors = vectors_of(&logs, 1, DIM);
    let flags = flags_of(&logs);
    // One vector too few, one flag too few.
    let short = &vectors[..vectors.len() - usize::from(DIM)];
    let detail = invalid_rows(rows_frame(&logs, "a.log", short, DIM, &flags).unwrap_err());
    assert!(detail.contains('3') && detail.contains('2'), "{detail}");
    let detail = invalid_rows(rows_frame(&logs, "a.log", &vectors, DIM, &flags[..2]).unwrap_err());
    assert!(detail.contains('3') && detail.contains('2'), "{detail}");
    // No rows is a frame too.
    let none = rows_frame(&LogsFrame::empty(), "a.log", &[], DIM, &[]).unwrap();
    assert_eq!(none.height(), 0);
    assert_eq!(**none.schema(), rows_schema());
}

#[test]
fn added_logs_survive_a_restart_unchanged() {
    let scratch = Scratch::new("restart");
    let paths = scratch.paths();
    let logs = fixture_logs();

    let mut store = Store::create(
        &paths,
        "fixture",
        VectorOrigin::without_release(&identity()),
    )
    .unwrap();
    let created_at = store.created_at().to_string();
    let report: AddReport = store
        .add_with(
            &rows(&logs, SOURCE, 1),
            VectorOrigin::without_release(&identity()),
            &mut budget(),
        )
        .expect("the fixture is added");
    assert_eq!((report.rows, report.added, report.repeated), (169, 169, 0));
    assert_eq!(store.len().unwrap(), 169);
    drop(store);

    // At rest the store is the one file: no journal, no write-ahead log.
    assert_eq!(scratch.store_files(), ["fixture.db"]);

    let store = Store::open(&paths, "fixture").expect("the store opens again");
    assert_eq!(store.identity(), &identity());
    assert_eq!(store.created_at(), created_at);
    assert_eq!(store.tool_version(), env!("CARGO_PKG_VERSION"));
    assert_eq!(store.len().unwrap(), 169);
    assert!(!store.is_empty().unwrap());
    drop(store);

    let stored = dump(&paths.store_path("fixture"));
    assert_eq!(stored, expected(&logs, SOURCE, 1));
    // Requirement 5.1, spelled out for one row: text, source, occurrences, label, the
    // vector bit for bit, and the encoder revision.
    let first = logs.records().next().unwrap();
    assert_eq!(stored[0].text, first.text);
    assert_eq!(stored[0].source, SOURCE);
    assert_eq!(stored[0].label, "good");
    assert_eq!(stored[0].vector.len(), usize::from(DIM) * 4);
    assert_eq!(stored[0].encoder_revision, REVISION);
    assert!(
        stored.iter().any(|row| row.truncated == 1) && stored.iter().any(|row| row.truncated == 0)
    );
    // The three flags are three columns: each holds what was given for it.
    assert!(
        stored
            .iter()
            .any(|row| row.text_longer_than_input == 1 && row.truncated == 0)
    );
    assert!(stored.iter().any(|row| row.empty == 1) && stored.iter().any(|row| row.empty == 0));
    assert!(stored.iter().any(|row| row.occurrences > 1));
    assert!(stored.iter().any(|row| row.label == "unknown"));
}

#[test]
fn the_default_add_observes_the_host_and_reports_its_plan() {
    let scratch = Scratch::new("default-add");
    let paths = scratch.paths();
    let logs = three_logs();
    let mut store = Store::create(&paths, "s", VectorOrigin::without_release(&identity())).unwrap();
    let report = store
        .add(
            &rows(&logs, "a.log", 1),
            VectorOrigin::without_release(&identity()),
        )
        .expect("the host has memory for three rows");
    assert_eq!((report.rows, report.added, report.repeated), (3, 3, 0));
    // Requirement 12.3: free memory observed, limit applied, batch size chosen.
    assert!(report.plan.free_bytes > 0);
    assert!(report.plan.limit_bytes > 0);
    assert!(report.plan.bytes_per_row > 0);
    assert!(report.plan.batch_rows > 0);
    assert!(!report.plan.overridden);
    drop(store);
    assert_eq!(dump(&paths.store_path("s")), expected(&logs, "a.log", 1));
}

#[test]
fn adding_an_existing_id_adds_its_occurrences_and_changes_nothing_else() {
    let scratch = Scratch::new("repeat");
    let paths = scratch.paths();
    let first = three_logs();
    let mut store = Store::create(&paths, "s", VectorOrigin::without_release(&identity())).unwrap();
    store
        .add_with(
            &rows(&first, "a.log", 1),
            VectorOrigin::without_release(&identity()),
            &mut budget(),
        )
        .unwrap();
    let before = dump(&paths.store_path("s"));

    // The same texts again from the same source, with other labels, groups, flags and
    // vectors (salt 2), and one text that is new. One text occurs twice in the frame.
    let again = logs_of(&[
        record("GET /b?x=<script>", Label::Good, Some("/other"), 10),
        record("GET /new", Label::Bad, None, 4),
        record("GET /a?x=1", Label::Bad, None, 7),
    ]);
    let mut frame = rows(&again, "a.log", 2);
    let twice = rows(
        &logs_of(&[record("GET /new", Label::Good, Some("/g"), 3)]),
        "a.log",
        3,
    );
    frame.vstack_mut(&twice).unwrap();
    let report = store
        .add_with(
            &frame,
            VectorOrigin::without_release(&identity()),
            &mut budget(),
        )
        .expect("repeated ids are not an error");
    assert_eq!((report.rows, report.added, report.repeated), (4, 1, 3));
    assert_eq!(store.len().unwrap(), 4);
    drop(store);

    let after = dump(&paths.store_path("s"));
    let mut wanted = before.clone();
    wanted[0].occurrences = 2 + 7;
    wanted[1].occurrences = 1 + 10;
    wanted.push(Raw {
        seq: 4,
        id: log_id("a.log", "GET /new"),
        text: "GET /new".to_string(),
        source: "a.log".to_string(),
        // 4 from its first row in the frame, 3 from its second.
        occurrences: 7,
        // Label, group, flag and vector are those of the first row that brought the id.
        label: "bad".to_string(),
        group_key: None,
        truncated: 0,
        text_longer_than_input: 0,
        empty: 0,
        vector: le_bytes(&unit_vector("GET /new", 2, DIM)),
        encoder_revision: REVISION.to_string(),
    });
    assert_eq!(after, wanted);
    assert_fts_consistent(&paths.store_path("s"));
    // The repeated text is in the text index once.
    assert_eq!(
        fts_ids(&paths.store_path("s"), "GET /new"),
        [log_id("a.log", "GET /new")]
    );
}

#[test]
fn the_same_text_from_another_source_is_another_log() {
    let scratch = Scratch::new("sources");
    let paths = scratch.paths();
    let logs = three_logs();
    let mut store = Store::create(&paths, "s", VectorOrigin::without_release(&identity())).unwrap();
    store
        .add_with(
            &rows(&logs, "monday.log", 1),
            VectorOrigin::without_release(&identity()),
            &mut budget(),
        )
        .unwrap();
    let report = store
        .add_with(
            &rows(&logs, "tuesday.log", 1),
            VectorOrigin::without_release(&identity()),
            &mut budget(),
        )
        .unwrap();
    assert_eq!((report.rows, report.added, report.repeated), (3, 3, 0));
    drop(store);

    let stored = dump(&paths.store_path("s"));
    assert_eq!(stored.len(), 6);
    let mut wanted = expected(&logs, "monday.log", 1);
    wanted.extend(
        expected(&logs, "tuesday.log", 1)
            .into_iter()
            .map(|row| Raw {
                seq: row.seq + 3,
                ..row
            }),
    );
    assert_eq!(stored, wanted);
}

#[test]
fn an_empty_frame_adds_nothing() {
    let scratch = Scratch::new("empty-frame");
    let paths = scratch.paths();
    let mut store = Store::create(&paths, "s", VectorOrigin::without_release(&identity())).unwrap();
    let report = store
        .add_with(
            &rows(&LogsFrame::empty(), "a.log", 1),
            VectorOrigin::without_release(&identity()),
            &mut budget(),
        )
        .expect("no rows is not an error");
    assert_eq!((report.rows, report.added, report.repeated), (0, 0, 0));
    assert_eq!(store.len().unwrap(), 0);
}

// ---------------------------------------------------------------------------------------
// Encoder identity (requirement 5.6)
// ---------------------------------------------------------------------------------------

#[test]
fn vectors_of_another_identity_are_refused_with_both_identities_named() {
    let scratch = Scratch::new("mismatch");
    let paths = scratch.paths();
    let logs = three_logs();
    let mut store = Store::create(&paths, "s", VectorOrigin::without_release(&identity())).unwrap();
    store
        .add_with(
            &rows(&logs, "a.log", 1),
            VectorOrigin::without_release(&identity()),
            &mut budget(),
        )
        .unwrap();
    drop(store);
    let before = dump(&paths.store_path("s"));

    let others = [
        EncoderIdentity {
            name: "wordcnn".to_string(),
            ..identity()
        },
        EncoderIdentity {
            revision: OTHER_REVISION.to_string(),
            ..identity()
        },
        EncoderIdentity {
            dimension: 16,
            ..identity()
        },
    ];
    // After a restart the identity comes from the file.
    let mut store = Store::open(&paths, "s").unwrap();
    for given in others {
        // Rows that would otherwise be accepted: only the identity differs.
        let more = rows(
            &logs_of(&[record("GET /new", Label::Bad, None, 1)]),
            "a.log",
            1,
        );
        let error = store
            .add_with(&more, VectorOrigin::without_release(&given), &mut budget())
            .expect_err("another identity is refused");
        assert_eq!(
            error,
            StoreError::IdentityMismatch {
                store: identity(),
                given: given.clone(),
            }
        );
        assert_eq!(store.require_identity(&given), Err(error.clone()));
        let message = error.to_string();
        for part in [
            "bytecnn",
            REVISION,
            &DIM.to_string(),
            given.name.as_str(),
            given.revision.as_str(),
            &given.dimension.to_string(),
        ] {
            assert!(message.contains(part), "'{part}' is not in: {message}");
        }
        // Requirement 5.6 through the tool-wide error: a refusal, exit code 4, with the
        // same text.
        match L2dError::from(error) {
            L2dError::Refused { reason } => assert_eq!(reason, message),
            other => panic!("expected Refused, got {other:?}"),
        }
    }
    assert_eq!(store.require_identity(&identity()), Ok(()));
    assert_eq!(store.len().unwrap(), 3);
    drop(store);
    assert_eq!(dump(&paths.store_path("s")), before);
}
