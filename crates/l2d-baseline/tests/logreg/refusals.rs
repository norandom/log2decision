//! Refusals for degenerate training inputs, invalid sparse rows and invalid settings.
//! An invalid row leaves the sparse matrix unchanged.

use super::*;

// ---------------------------------------------------------------------------------------
// Degenerate input is refused.
// ---------------------------------------------------------------------------------------

#[test]
fn degenerate_training_input_is_refused() {
    let chosen = LogRegSettings::default();
    let rows = [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]];

    // No rows.
    let none: [[f64; 2]; 0] = [];
    assert_eq!(
        LogReg::fit_dense(&none, &[], &chosen).unwrap_err(),
        LogRegError::NoRows
    );
    assert_eq!(
        LogReg::fit_sparse(&[], 8, &[], &chosen).unwrap_err(),
        LogRegError::NoRows
    );
    assert_eq!(
        LogReg::fit_matrix(&SparseMatrix::new(8), &[], &chosen).unwrap_err(),
        LogRegError::NoRows
    );

    // As many labels as rows.
    assert_eq!(
        LogReg::fit_dense(&rows, &[true, false], &chosen).unwrap_err(),
        LogRegError::LabelCount { rows: 3, labels: 2 }
    );
    assert_eq!(
        LogReg::fit_sparse(&[SparseRow::default()], 8, &[true, false], &chosen).unwrap_err(),
        LogRegError::LabelCount { rows: 1, labels: 2 }
    );

    // Both classes.
    assert_eq!(
        LogReg::fit_dense(&rows, &[true, true, true], &chosen).unwrap_err(),
        LogRegError::SingleClass {
            positive: 3,
            negative: 0
        }
    );
    assert_eq!(
        LogReg::fit_dense(&rows, &[false, false, false], &chosen).unwrap_err(),
        LogRegError::SingleClass {
            positive: 0,
            negative: 3
        }
    );

    // Rows of one length.
    let ragged = vec![vec![1.0, 2.0], vec![3.0], vec![5.0, 6.0]];
    assert_eq!(
        LogReg::fit_dense(&ragged, &[true, false, true], &chosen).unwrap_err(),
        LogRegError::RowLength {
            row: 1,
            expected: 2,
            found: 1
        }
    );

    // Finite values only.
    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let rows = [[1.0, 2.0], [3.0, 4.0], [bad, 6.0]];
        assert_eq!(
            LogReg::fit_dense(&rows, &[true, false, true], &chosen).unwrap_err(),
            LogRegError::NonFinite { row: 2 }
        );
    }
    let single = [[1.0f32, f32::NAN], [3.0, 4.0]];
    assert_eq!(
        LogReg::fit_dense(&single, &[true, false], &chosen).unwrap_err(),
        LogRegError::NonFinite { row: 0 }
    );

    // Hashed rows inside the stated dimension.
    let hasher = CharHasher::default();
    let hashed = [hasher.row("GET /a?x=1"), hasher.row("GET /a?x=<script>")];
    assert!(matches!(
        LogReg::fit_sparse(&hashed, 16, &[false, true], &chosen).unwrap_err(),
        LogRegError::IndexOutOfRange {
            row: 0,
            dimension: 16,
            ..
        }
    ));
    // The isolate mode doubles the dimension; sizing by the bucket count is caught.
    let isolating = CharHasher::new(HashingSettings {
        routing: RoutingMode::Isolate,
        ..HashingSettings::default()
    })
    .unwrap();
    let isolated = [
        isolating.row("GET /a?x=1"),
        isolating.row("GET /a?x=<script>"),
    ];
    assert!(matches!(
        LogReg::fit_sparse(&isolated, 65_536, &[false, true], &chosen).unwrap_err(),
        LogRegError::IndexOutOfRange { .. }
    ));
    assert!(LogReg::fit_sparse(&isolated, isolating.dimension(), &[false, true], &chosen).is_ok());
}

#[test]
fn unusable_matrix_rows_are_refused() {
    let mut matrix = SparseMatrix::new(4);
    assert_eq!(matrix.dimension(), 4);
    matrix.push_row(&[0, 3], &[1.0, -1.0]).unwrap();
    matrix.push_row(&[], &[]).unwrap();
    assert_eq!(
        matrix.push_row(&[0, 4], &[1.0, 1.0]),
        Err(LogRegError::IndexOutOfRange {
            row: 2,
            index: 4,
            dimension: 4
        })
    );
    assert_eq!(
        matrix.push_row(&[2, 2], &[1.0, 1.0]),
        Err(LogRegError::UnorderedIndices { row: 2 })
    );
    assert_eq!(
        matrix.push_row(&[3, 1], &[1.0, 1.0]),
        Err(LogRegError::UnorderedIndices { row: 2 })
    );
    assert_eq!(
        matrix.push_row(&[1, 2], &[1.0]),
        Err(LogRegError::EntryCount {
            row: 2,
            indices: 2,
            values: 1
        })
    );
    assert_eq!(
        matrix.push_row(&[1], &[f64::NAN]),
        Err(LogRegError::NonFinite { row: 2 })
    );
    // A refused row leaves the matrix as it was.
    assert_eq!(matrix.rows(), 2);
    assert_eq!(matrix.stored(), 2);
    matrix.push_row(&[1], &[0.5]).unwrap();
    assert_eq!(matrix.rows(), 3);
    assert_eq!(matrix.stored(), 3);

    let hasher = CharHasher::default();
    let rows = [hasher.row("abc"), SparseRow::default(), hasher.row("abd")];
    let built = SparseMatrix::from_rows(hasher.dimension(), &rows).unwrap();
    assert_eq!(built.rows(), 3);
    assert_eq!(built.stored(), rows[0].len() + rows[2].len());
}

#[test]
fn unusable_settings_are_refused() {
    let rows = [[1.0], [-1.0]];
    let labels = [true, false];
    let refused = |chosen: LogRegSettings| LogReg::fit_dense(&rows, &labels, &chosen).unwrap_err();
    for l2 in [-1.0, f64::NAN, f64::INFINITY] {
        assert!(matches!(
            refused(settings(l2, 100, 1e-4)),
            LogRegError::InvalidSettings { name: "l2", .. }
        ));
    }
    for tolerance in [-1e-9, f64::NAN, f64::INFINITY] {
        assert!(matches!(
            refused(settings(1.0, 100, tolerance)),
            LogRegError::InvalidSettings {
                name: "tolerance",
                ..
            }
        ));
    }
    assert_eq!(
        refused(settings(1.0, 0, 1e-4)),
        LogRegError::InvalidSettings {
            name: "max_iter",
            value: 0.0
        }
    );
    // The defaults are usable and are the documented ones.
    let defaults = LogRegSettings::default();
    assert_eq!(
        (defaults.l2, defaults.max_iter, defaults.tolerance),
        (1.0, 100, 1e-4)
    );
    assert!(LogReg::fit_dense(&rows, &labels, &defaults).is_ok());
    // Error messages name what was found.
    assert_eq!(
        LogRegError::SingleClass {
            positive: 7,
            negative: 0
        }
        .to_string(),
        "only one class is present: 7 positive and 0 negative rows"
    );
}
