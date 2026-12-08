//! Restrictions by label and source (5.5) use the SQL indexes, and the export returns
//! the matching rows with their vectors (section Export); both on the store of
//! `two_sources`.

use super::*;

// ---------------------------------------------------------------------------------------
// Label and source (5.5)
// ---------------------------------------------------------------------------------------

/// Restrictions by label and by source, alone, together and with a phrase, and the SQL
/// index each of them uses.
#[test]
fn restrictions_by_label_and_source_use_the_sql_indexes() {
    let scratch = Scratch::new("restrict");
    let (store, logs) = two_sources(&scratch);
    let all = scan(&logs, |_| true);
    let bad: Vec<String> = logs
        .records()
        .filter(|record| record.label == Label::Bad)
        .map(|record| record.text)
        .collect();
    assert_eq!(bad.len(), 20);

    let by_label = Filter {
        label: Some(Label::Bad),
        ..Filter::default()
    };
    let frame = store.text_search(&by_label, usize::MAX).unwrap();
    assert_eq!(texts(&frame), [bad.clone(), bad.clone()].concat());
    assert!(
        strings(&frame, LABEL)
            .iter()
            .all(|l| l.as_deref() == Some("bad"))
    );

    let by_source = Filter {
        source: Some("second.log".to_string()),
        ..Filter::default()
    };
    let frame = store.text_search(&by_source, usize::MAX).unwrap();
    assert_eq!(texts(&frame), all);
    assert!(
        strings(&frame, SOURCE)
            .iter()
            .all(|s| s.as_deref() == Some("second.log"))
    );
    assert_eq!(
        ids(&frame),
        all.iter()
            .map(|text| log_id("second.log", text))
            .collect::<Vec<_>>()
    );

    let both = Filter {
        label: Some(Label::Bad),
        source: Some("first.log".to_string()),
        ..Filter::default()
    };
    assert_eq!(found(&store, &both), bad);
    let with_phrase = Filter {
        contains: vec!["id=3".to_string()],
        ..both.clone()
    };
    assert_eq!(
        found(&store, &with_phrase),
        scan(&logs, |text| text.contains("id=3"))
            .into_iter()
            .filter(|text| bad.contains(text))
            .collect::<Vec<_>>()
    );
    let unknown = Filter {
        label: Some(Label::Unknown),
        ..Filter::default()
    };
    assert_eq!(found(&store, &unknown), [] as [&str; 0]);
    // The source is compared whole and case-exactly.
    for source in ["second", "SECOND.LOG", "second.log "] {
        let filter = Filter {
            source: Some(source.to_string()),
            ..Filter::default()
        };
        assert_eq!(found(&store, &filter), [] as [&str; 0], "{source}");
    }

    // How SQLite finds the rows: through the index of the restriction, and without
    // sorting them afterwards (the rows come in insertion order as they are read).
    let steps = |filter: &Filter| store.explain(filter).unwrap().steps;
    let uses = |filter: &Filter, index: &str| {
        let steps = steps(filter);
        assert!(
            steps.iter().any(|step| step.contains(index)),
            "{filter:?}: {steps:?}"
        );
    };
    uses(&by_label, "USING INDEX logs_label");
    uses(&by_source, "USING INDEX logs_source");
    let plan = steps(&both);
    assert!(
        plan.iter()
            .any(|step| step.contains("USING INDEX logs_label")
                || step.contains("USING INDEX logs_source")),
        "{plan:?}"
    );
    for filter in [
        &Filter::default(),
        &by_label,
        &by_source,
        &both,
        &with_phrase,
        &contains(&["id=3"]),
        &contains(&["=3"]),
    ] {
        let plan = steps(filter);
        assert!(!plan.is_empty());
        assert!(
            !plan.iter().any(|step| step.contains("TEMP B-TREE")),
            "{filter:?} sorts its rows: {plan:?}"
        );
    }
}

// ---------------------------------------------------------------------------------------
// Export (the vectors for assessment and shift)
// ---------------------------------------------------------------------------------------

/// `vectors` returns every matching row with the vector as it was added, bit for bit.
#[test]
fn vectors_returns_the_matching_rows_with_their_vectors() {
    let scratch = Scratch::new("export");
    let (store, logs) = two_sources(&scratch);
    let added = rows(&logs, "first.log");

    let all = store
        .vectors(
            VectorOrigin::without_release(&identity()),
            &Filter::default(),
        )
        .unwrap();
    assert_eq!(**all.schema(), stored_schema());
    assert_eq!(all.height(), 120);
    assert_eq!(vectors(&all)[..60], vectors(&added));
    assert_eq!(vectors(&all)[60..], vectors(&added));

    let good_of_second = Filter {
        label: Some(Label::Good),
        source: Some("second.log".to_string()),
        ..Filter::default()
    };
    let frame = store
        .vectors(VectorOrigin::without_release(&identity()), &good_of_second)
        .unwrap();
    let expected: Vec<(String, Vec<f32>)> = logs
        .records()
        .filter(|record| record.label == Label::Good)
        .map(|record| (record.text.clone(), unit_vector(&record.text)))
        .collect();
    assert_eq!(frame.height(), 40);
    assert_eq!(
        texts(&frame),
        expected
            .iter()
            .map(|(text, _)| text.clone())
            .collect::<Vec<_>>()
    );
    let got = vectors(&frame);
    for (got, (text, want)) in got.iter().zip(&expected) {
        let bits = |vector: &[f32]| vector.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
        assert_eq!(bits(got), bits(want), "{text}");
    }
    assert!(
        strings(&frame, LABEL)
            .iter()
            .all(|l| l.as_deref() == Some("good"))
    );
    assert_eq!(
        strings(&frame, GROUP),
        logs.records()
            .filter(|record| record.label == Label::Good)
            .map(|record| record.group)
            .collect::<Vec<_>>()
    );

    // With a phrase as well, and what was exported can be added to another store as it
    // is (the id column apart).
    let filter = Filter {
        source: Some("first.log".to_string()),
        ..contains(&["id=2"])
    };
    let frame = store
        .vectors(VectorOrigin::without_release(&identity()), &filter)
        .unwrap();
    assert_eq!(texts(&frame), scan(&logs, |text| text.contains("id=2")));
    let mut copy = Store::create(
        &scratch.paths(),
        "copy",
        VectorOrigin::without_release(&identity()),
    )
    .unwrap();
    let report = copy
        .add_with(
            &frame.drop(ID).unwrap(),
            VectorOrigin::without_release(&identity()),
            &mut budget(),
        )
        .unwrap();
    assert_eq!(report.added, frame.height() as u64);
    assert_eq!(
        ids(&copy
            .vectors(
                VectorOrigin::without_release(&identity()),
                &Filter::default()
            )
            .unwrap()),
        ids(&frame)
    );
}
