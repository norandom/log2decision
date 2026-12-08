//! Rows that cannot be stored: a frame with another schema, a vector that is not of the
//! store's dimension and occurrences beyond 32 bits are not added; with the helpers
//! that build such `vector` columns (section Helpers, whose banner is in `main.rs`).

use super::*;

/// A `vector` column from rows that may be absent, ragged or hold absent values.
fn vector_column(rows: &[Option<Vec<Option<f32>>>]) -> Column {
    let mut builder = ListPrimitiveChunkedBuilder::<Float32Type>::new(
        VECTOR.into(),
        rows.len(),
        rows.len() * usize::from(DIM),
        DataType::Float32,
    );
    for row in rows {
        match row {
            Some(values) => builder
                .append_series(&Series::new("".into(), values.as_slice()))
                .expect("the values are 32-bit floats"),
            None => builder.append_null(),
        }
    }
    builder.finish().into_column()
}

/// `frame` with its `vector` column replaced by `vectors`.
fn with_vectors(mut frame: DataFrame, vectors: &[Option<Vec<Option<f32>>>]) -> DataFrame {
    frame
        .with_column(vector_column(vectors))
        .expect("the column replaces the vectors");
    frame
}

fn present(vector: Vec<f32>) -> Option<Vec<Option<f32>>> {
    Some(vector.into_iter().map(Some).collect())
}

// ---------------------------------------------------------------------------------------
// Rows that cannot be stored
// ---------------------------------------------------------------------------------------

#[test]
fn a_frame_with_another_schema_is_not_added() {
    let scratch = Scratch::new("schema-mismatch");
    let paths = scratch.paths();
    let logs = three_logs();
    let mut store = Store::create(&paths, "s", VectorOrigin::without_release(&identity())).unwrap();

    // The logs frame itself: no source, flag or vector.
    let detail = invalid_rows(
        store
            .add_with(
                logs.frame(),
                VectorOrigin::without_release(&identity()),
                &mut budget(),
            )
            .unwrap_err(),
    );
    assert!(detail.contains("vector"), "{detail}");
    // A column of another type.
    let mut wrong = rows(&logs, "a.log", 1);
    wrong
        .with_column(Column::new("occurrences".into(), [1u64, 2, 3]))
        .unwrap();
    let detail = invalid_rows(
        store
            .add_with(
                &wrong,
                VectorOrigin::without_release(&identity()),
                &mut budget(),
            )
            .unwrap_err(),
    );
    assert!(detail.contains("occurrences"), "{detail}");
    // An absent value outside `group`.
    let mut absent = rows(&logs, "a.log", 1);
    absent
        .with_column(Column::new(
            "source".into(),
            [Some("a.log"), None, Some("a.log")],
        ))
        .unwrap();
    let detail = invalid_rows(
        store
            .add_with(
                &absent,
                VectorOrigin::without_release(&identity()),
                &mut budget(),
            )
            .unwrap_err(),
    );
    assert!(detail.contains("source"), "{detail}");
    // A label that is none of the three.
    let mut label = rows(&logs, "a.log", 1);
    label
        .with_column(Column::new("label".into(), ["good", "evil", "bad"]))
        .unwrap();
    let detail = invalid_rows(
        store
            .add_with(
                &label,
                VectorOrigin::without_release(&identity()),
                &mut budget(),
            )
            .unwrap_err(),
    );
    assert!(
        detail.contains("evil") && detail.contains("row 2"),
        "{detail}"
    );
    // No occurrence at all.
    let mut none = rows(&logs, "a.log", 1);
    none.with_column(Column::new("occurrences".into(), [1u32, 1, 0]))
        .unwrap();
    let detail = invalid_rows(
        store
            .add_with(
                &none,
                VectorOrigin::without_release(&identity()),
                &mut budget(),
            )
            .unwrap_err(),
    );
    assert!(detail.contains("row 3"), "{detail}");

    assert!(matches!(
        L2dError::from(StoreError::InvalidRows {
            detail: String::new()
        }),
        L2dError::Runtime { .. }
    ));
    assert_eq!(store.len().unwrap(), 0);
}

#[test]
fn a_vector_that_is_not_one_of_the_stores_dimension_is_not_added() {
    let scratch = Scratch::new("vectors");
    let paths = scratch.paths();
    let logs = three_logs();
    let good = |index: usize| {
        let text = logs.records().nth(index).unwrap().text;
        unit_vector(&text, 1, DIM)
    };
    let mut store = Store::create(&paths, "s", VectorOrigin::without_release(&identity())).unwrap();

    let cases: [(&str, Option<Vec<Option<f32>>>); 6] = [
        ("7 values", present(good(1)[..7].to_vec())),
        ("9 values", present([good(1), vec![0.0]].concat())),
        ("no vector", None),
        ("an absent value", {
            let mut values = present(good(1)).unwrap();
            values[3] = None;
            Some(values)
        }),
        ("not a number", {
            let mut values = good(1);
            values[0] = f32::NAN;
            present(values)
        }),
        ("infinite", {
            let mut values = good(1);
            values[7] = f32::INFINITY;
            present(values)
        }),
    ];
    for (what, bad) in cases {
        let frame = with_vectors(
            rows(&logs, "a.log", 1),
            &[present(good(0)), bad, present(good(2))],
        );
        // One row to a batch: the first row is already written when the second fails.
        let error = store
            .add_with(
                &frame,
                VectorOrigin::without_release(&identity()),
                &mut budget_with(None, Some(1)),
            )
            .expect_err(what);
        let detail = invalid_rows(error);
        if what == "no vector" {
            // An absent value is found by the check of the columns, before any row.
            assert!(detail.contains("'vector'"), "{what}: {detail}");
        } else {
            assert!(detail.contains("row 2"), "{what}: {detail}");
        }
        // Nothing of the frame stays: an add is all or nothing.
        assert_eq!(store.len().unwrap(), 0, "{what}");
    }
    drop(store);
    assert!(dump(&paths.store_path("s")).is_empty());
    assert_fts_consistent(&paths.store_path("s"));

    // The database itself holds the rule, whatever writes to the file.
    let connection = Connection::open(paths.store_path("s")).unwrap();
    let insert = |label: &str, vector: Vec<u8>| {
        connection.execute(
            "INSERT INTO logs (id, text, source, occurrences, label, group_key, truncated, \
             text_longer_than_input, empty, vector, encoder_revision) \
             VALUES ('x', 't', 's', 1, ?1, NULL, 0, 0, 0, ?2, 'r')",
            rusqlite::params![label, vector],
        )
    };
    insert("good", vec![0; 28]).expect_err("a vector of 7 values");
    insert("evil", vec![0; 32]).expect_err("an unknown label");
    insert("good", vec![0; 32]).expect("a row that keeps the rules");
}

#[test]
fn occurrences_beyond_32_bits_fail_and_leave_the_store_unchanged() {
    let scratch = Scratch::new("overflow");
    let paths = scratch.paths();
    let logs = logs_of(&[
        record("GET /a", Label::Good, None, 1),
        record("GET /b", Label::Good, None, u32::MAX),
    ]);
    let mut store = Store::create(&paths, "s", VectorOrigin::without_release(&identity())).unwrap();
    store
        .add_with(
            &rows(&logs, "a.log", 1),
            VectorOrigin::without_release(&identity()),
            &mut budget(),
        )
        .unwrap();
    let before = dump(&paths.store_path("s"));
    assert_eq!(before[1].occurrences, i64::from(u32::MAX));

    let error = store
        .add_with(
            &rows(&logs, "a.log", 1),
            VectorOrigin::without_release(&identity()),
            &mut budget(),
        )
        .expect_err("the count does not fit 32 bits");
    assert!(matches!(error, StoreError::Failed { .. }), "{error:?}");
    drop(store);
    // The first row of the failed add was not counted either.
    assert_eq!(dump(&paths.store_path("s")), before);
}
