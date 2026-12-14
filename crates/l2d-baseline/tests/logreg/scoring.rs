//! Probabilities for valid input and refusals for rows that do not fit the model.
//! An empty sparse row is scored from the bias.

use super::*;

// ---------------------------------------------------------------------------------------
// Scoring.
// ---------------------------------------------------------------------------------------

#[test]
fn an_empty_sparse_row_scores_the_sigmoid_of_the_bias() {
    let model = LogReg::from_parts(vec![2.0, -1.0, 0.5], 0.3).unwrap();
    assert_eq!(model.weights(), &[2.0, -1.0, 0.5]);
    assert_eq!(model.bias(), 0.3);
    assert_eq!(model.dimension(), 3);
    let empty = model.probability_sparse(&SparseRow::default()).unwrap();
    assert!((empty - sigmoid(0.3)).abs() < 1e-15);
    assert_eq!(
        model.probability_entries(&[], &[]).unwrap().to_bits(),
        empty.to_bits()
    );
    assert_eq!(
        model.probability_dense(&[0.0, 0.0, 0.0]).unwrap().to_bits(),
        empty.to_bits()
    );
}

#[test]
fn probabilities_follow_the_weights_and_stay_in_range() {
    let model = LogReg::from_parts(vec![2.0, -1.0, 0.5], 0.3).unwrap();
    let expected = sigmoid(2.0 * 0.5 - 4.0 + 0.3);
    let sparse = model.probability_entries(&[0, 1], &[0.5, 4.0]).unwrap();
    let dense = model.probability_dense(&[0.5f32, 4.0, 0.0]).unwrap();
    assert!((sparse - expected).abs() < 1e-15);
    assert_eq!(sparse.to_bits(), dense.to_bits());

    // Far out the probability saturates without leaving the range or becoming NaN.
    let steep = LogReg::from_parts(vec![1.0], 0.0).unwrap();
    assert_eq!(steep.probability_dense(&[1e6]).unwrap(), 1.0);
    assert_eq!(steep.probability_dense(&[-1e6]).unwrap(), 0.0);
    assert!(steep.probability_dense(&[-700.0]).unwrap() > 0.0);
}

#[test]
fn rows_that_do_not_fit_the_model_are_refused_when_scoring() {
    let model = LogReg::from_parts(vec![2.0, -1.0, 0.5], 0.3).unwrap();
    assert_eq!(
        model.probability_dense(&[1.0, 2.0]),
        Err(LogRegError::RowLength {
            row: 0,
            expected: 3,
            found: 2
        })
    );
    assert_eq!(
        model.probability_dense(&[1.0, f64::NAN, 2.0]),
        Err(LogRegError::NonFinite { row: 0 })
    );
    assert_eq!(
        model.probability_entries(&[1, 3], &[1.0, 1.0]),
        Err(LogRegError::IndexOutOfRange {
            row: 0,
            index: 3,
            dimension: 3
        })
    );
    assert_eq!(
        model.probability_entries(&[2, 1], &[1.0, 1.0]),
        Err(LogRegError::UnorderedIndices { row: 0 })
    );
    assert_eq!(
        model.probability_entries(&[1], &[1.0, 1.0]),
        Err(LogRegError::EntryCount {
            row: 0,
            indices: 1,
            values: 2
        })
    );
    assert_eq!(
        model.probability_entries(&[1], &[f64::INFINITY]),
        Err(LogRegError::NonFinite { row: 0 })
    );
    // A hashed row of the default feature space does not fit a three-column model.
    let row = CharHasher::default().row("GET /index.jsp");
    assert!(matches!(
        model.probability_sparse(&row),
        Err(LogRegError::IndexOutOfRange { dimension: 3, .. })
    ));

    assert_eq!(
        LogReg::from_parts(vec![1.0, f64::NAN], 0.0),
        Err(LogRegError::NonFiniteModel)
    );
    assert_eq!(
        LogReg::from_parts(vec![1.0], f64::NEG_INFINITY),
        Err(LogRegError::NonFiniteModel)
    );
}
