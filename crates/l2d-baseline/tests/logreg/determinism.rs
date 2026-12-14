//! Determinism within one process across repeat fits and sparse or dense representations.
//! Reversing the input rows still gives the same optimum within tolerance.

use super::*;

// ---------------------------------------------------------------------------------------
// Determinism.
// ---------------------------------------------------------------------------------------

#[test]
fn a_second_fit_gives_bit_equal_weights() {
    let (data, labels) = noisy_problem(300, 500, 20, 1);
    let sparse = matrix(500, &data);
    let chosen = settings(0.5, 100, 1e-6);
    let (first, first_report) = LogReg::fit_matrix(&sparse, &labels, &chosen).unwrap();
    let (second, second_report) = LogReg::fit_matrix(&sparse, &labels, &chosen).unwrap();
    assert!(first.weights().iter().any(|w| *w != 0.0));
    assert_eq!(bits(&first), bits(&second));
    assert_eq!(first_report, second_report);

    let dense = densified(500, &data);
    let (third, _) = LogReg::fit_dense(&dense, &labels, &chosen).unwrap();
    let (fourth, _) = LogReg::fit_dense(&dense, &labels, &chosen).unwrap();
    assert_eq!(bits(&third), bits(&fourth));
}

#[test]
fn sparse_and_dense_rows_give_bit_equal_models() {
    for (seed, l2) in [(2, 1.0), (3, 0.05), (4, 10.0)] {
        let (data, labels) = noisy_problem(200, 64, 9, seed);
        let chosen = settings(l2, 100, 1e-6);
        let (sparse, sparse_report) =
            LogReg::fit_matrix(&matrix(64, &data), &labels, &chosen).unwrap();
        let (dense, dense_report) =
            LogReg::fit_dense(&densified(64, &data), &labels, &chosen).unwrap();
        assert_eq!(bits(&sparse), bits(&dense), "seed {seed}");
        assert_eq!(sparse_report, dense_report, "seed {seed}");
        // And both score a row alike.
        let row = &densified(64, &data)[0];
        let indices: Vec<u32> = data[0].iter().map(|(index, _)| *index).collect();
        let values: Vec<f64> = data[0].iter().map(|(_, value)| *value).collect();
        assert_eq!(
            sparse
                .probability_entries(&indices, &values)
                .unwrap()
                .to_bits(),
            dense.probability_dense(row).unwrap().to_bits()
        );
    }
}

#[test]
fn row_order_is_part_of_the_input() {
    // Not a promise of order independence: the same rows in the same order give the same
    // bits, and that is all that is claimed. Reversed rows still reach the same optimum.
    let (data, labels) = noisy_problem(150, 40, 6, 5);
    let chosen = settings(1.0, 300, 1e-8);
    let (forward, _) = LogReg::fit_matrix(&matrix(40, &data), &labels, &chosen).unwrap();
    let reversed_data: Vec<Entries> = data.iter().rev().cloned().collect();
    let reversed_labels: Vec<bool> = labels.iter().rev().copied().collect();
    let (backward, _) =
        LogReg::fit_matrix(&matrix(40, &reversed_data), &reversed_labels, &chosen).unwrap();
    assert!(max_difference(&forward, &backward) < 1e-6);
}
