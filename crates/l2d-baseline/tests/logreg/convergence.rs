//! The documented optimum and the fit's termination conditions.
//! `reference_objective` and `norm` come from Helpers, whose banner is in `main.rs`.

use super::*;

/// The documented objective and its gradient, written a second time in the plainest form
/// on dense rows. The gradient holds the weights first and the bias last.
fn reference_objective(
    rows: &[Vec<f64>],
    labels: &[bool],
    l2: f64,
    weights: &[f64],
    bias: f64,
) -> (f64, Vec<f64>) {
    let mut objective = 0.0;
    let mut gradient = vec![0.0; weights.len() + 1];
    for (row, label) in rows.iter().zip(labels) {
        let margin: f64 = row.iter().zip(weights).map(|(x, w)| x * w).sum::<f64>() + bias;
        let sign = if *label { 1.0 } else { -1.0 };
        objective += (1.0 + (-sign * margin).exp()).ln();
        let residual = sigmoid(margin) - if *label { 1.0 } else { 0.0 };
        for (slot, x) in gradient.iter_mut().zip(row) {
            *slot += residual * x;
        }
        gradient[weights.len()] += residual;
    }
    for (slot, w) in gradient.iter_mut().zip(weights) {
        *slot += l2 * w;
        objective += 0.5 * l2 * w * w;
    }
    (objective, gradient)
}

fn norm(vector: &[f64]) -> f64 {
    vector.iter().map(|v| v * v).sum::<f64>().sqrt()
}

// ---------------------------------------------------------------------------------------
// The optimum, verified independently.
// ---------------------------------------------------------------------------------------

#[test]
fn rows_without_features_give_the_closed_form_bias() {
    // With no features the optimum is bias = ln(positive / negative), whatever the
    // penalty: the bias is not penalized.
    let rows = vec![SparseRow::default(); 40];
    let labels: Vec<bool> = (0..40).map(|i| i < 30).collect();
    for l2 in [0.0, 1.0, 1e6] {
        let (model, report) =
            LogReg::fit_sparse(&rows, 16, &labels, &settings(l2, 100, 1e-9)).unwrap();
        assert!(report.converged(), "{report:?}");
        assert!(model.weights().iter().all(|w| *w == 0.0));
        assert!(
            (model.bias() - 3.0f64.ln()).abs() < 1e-8,
            "l2 {l2}: bias {}",
            model.bias()
        );
        let probability = model.probability_sparse(&SparseRow::default()).unwrap();
        assert!((probability - 0.75).abs() < 1e-8);
    }
}

#[test]
fn the_gradient_of_the_documented_objective_vanishes_at_the_solution() {
    let (data, labels) = noisy_problem(250, 30, 5, 6);
    let dense = densified(30, &data);
    for l2 in [0.1, 1.0, 25.0] {
        let (model, report) =
            LogReg::fit_matrix(&matrix(30, &data), &labels, &settings(l2, 500, 1e-7)).unwrap();
        assert!(report.converged(), "{report:?}");
        let (objective, gradient) =
            reference_objective(&dense, &labels, l2, model.weights(), model.bias());
        assert!(
            norm(&gradient) < 1e-6,
            "l2 {l2}: gradient norm {}",
            norm(&gradient)
        );
        assert!((report.gradient_norm - norm(&gradient)).abs() < 1e-9);
        assert!((report.objective - objective).abs() < 1e-9 * objective.max(1.0));

        // The objective is convex, so no nearby point is better.
        let mut sequence = Sequence(9);
        for _ in 0..20 {
            let weights: Vec<f64> = model
                .weights()
                .iter()
                .map(|w| w + 0.01 * sequence.next_signed())
                .collect();
            let bias = model.bias() + 0.01 * sequence.next_signed();
            let (moved, _) = reference_objective(&dense, &labels, l2, &weights, bias);
            assert!(moved > objective);
        }
    }
}

#[test]
fn the_loss_is_a_sum_over_rows() {
    // Every row twice with twice the penalty is the same problem times two.
    let (data, labels) = noisy_problem(120, 20, 4, 7);
    let mut twice = data.clone();
    twice.extend(data.iter().cloned());
    let mut twice_labels = labels.clone();
    twice_labels.extend(&labels);
    let (once, _) =
        LogReg::fit_matrix(&matrix(20, &data), &labels, &settings(0.5, 500, 1e-8)).unwrap();
    let (doubled, _) = LogReg::fit_matrix(
        &matrix(20, &twice),
        &twice_labels,
        &settings(1.0, 500, 1e-8),
    )
    .unwrap();
    assert!(max_difference(&once, &doubled) < 1e-6);
    // The same rows with the same penalty are a different problem.
    let (other, _) = LogReg::fit_matrix(
        &matrix(20, &twice),
        &twice_labels,
        &settings(0.5, 500, 1e-8),
    )
    .unwrap();
    assert!(max_difference(&once, &other) > 1e-3);
}

#[test]
fn a_stronger_penalty_gives_smaller_weights() {
    let (data, labels) = noisy_problem(200, 30, 5, 8);
    let sparse = matrix(30, &data);
    let mut previous = f64::INFINITY;
    for l2 in [0.01, 1.0, 100.0] {
        let (model, _) = LogReg::fit_matrix(&sparse, &labels, &settings(l2, 500, 1e-7)).unwrap();
        let size = norm(model.weights());
        assert!(size < previous, "l2 {l2}: {size} is not below {previous}");
        previous = size;
    }
}

#[test]
fn the_dense_fit_agrees_with_linfa_logistic() {
    use linfa::prelude::*;
    use linfa_logistic::LogisticRegression;
    use ndarray::{Array1, Array2};

    let (data, labels) = noisy_problem(180, 12, 4, 10);
    let dense = densified(12, &data);
    let (model, report) = LogReg::fit_dense(&dense, &labels, &settings(0.7, 500, 1e-8)).unwrap();
    assert!(report.converged(), "{report:?}");

    let flat: Vec<f64> = dense.iter().flatten().copied().collect();
    let records = Array2::from_shape_vec((dense.len(), 12), flat).unwrap();
    let targets = Array1::from_vec(labels.clone());
    let reference = LogisticRegression::default()
        .alpha(0.7)
        .max_iterations(500)
        .gradient_tolerance(1e-8)
        .fit(&Dataset::new(records, targets))
        .expect("linfa-logistic fits the same data");

    // linfa-logistic chooses which class counts as positive from the order and the counts
    // of the labels, so its model may be the mirror image.
    let sign = if (reference.intercept() - model.bias()).abs()
        <= (reference.intercept() + model.bias()).abs()
    {
        1.0
    } else {
        -1.0
    };
    assert!(model.bias().abs() > 1e-3 && norm(model.weights()) > 0.1);
    assert!((sign * reference.intercept() - model.bias()).abs() < 1e-6);
    for (theirs, ours) in reference.params().iter().zip(model.weights()) {
        assert!(
            (sign * theirs - ours).abs() < 1e-6,
            "linfa {theirs}, own {ours}"
        );
    }
}

// ---------------------------------------------------------------------------------------
// The iteration cap.
// ---------------------------------------------------------------------------------------

#[test]
fn the_iteration_cap_stops_the_fit_and_is_reported() {
    let (data, labels) = noisy_problem(300, 200, 12, 11);
    let sparse = matrix(200, &data);

    let (_, full_report) =
        LogReg::fit_matrix(&sparse, &labels, &settings(0.01, 2000, 1e-6)).unwrap();
    assert_eq!(full_report.termination, Termination::Converged);
    assert!(full_report.iterations > 3 && full_report.iterations < 2000);
    assert!(full_report.gradient_norm < 1e-6);

    let capped_settings = settings(0.01, 3, 1e-6);
    let (capped, capped_report) = LogReg::fit_matrix(&sparse, &labels, &capped_settings).unwrap();
    assert_eq!(capped_report.termination, Termination::IterationCap);
    assert!(!capped_report.converged());
    assert_eq!(capped_report.iterations, 3);
    assert!(capped_report.gradient_norm > 1e-6);
    assert!(capped_report.objective > full_report.objective);
    // A capped fit is still a usable, finite model, better than the zero model ...
    assert!(capped.weights().iter().all(|w| w.is_finite()) && capped.bias().is_finite());
    let zero_objective = labels.len() as f64 * 2.0f64.ln();
    assert!(capped_report.objective < zero_objective);
    // ... and as reproducible as a converged one.
    let (again, again_report) = LogReg::fit_matrix(&sparse, &labels, &capped_settings).unwrap();
    assert_eq!(bits(&capped), bits(&again));
    assert_eq!(capped_report, again_report);
}

#[test]
fn a_problem_solved_by_the_zero_model_needs_no_iteration() {
    // The same row once with each label: the zero model is the optimum.
    let rows = [[1.0, -2.0], [1.0, -2.0]];
    let (model, report) =
        LogReg::fit_dense(&rows, &[true, false], &LogRegSettings::default()).unwrap();
    assert_eq!(
        report,
        FitReport {
            iterations: 0,
            termination: Termination::Converged,
            objective: 2.0 * 2.0f64.ln(),
            gradient_norm: 0.0,
        }
    );
    assert_eq!(model.weights(), &[0.0, 0.0]);
    assert_eq!(model.bias(), 0.0);
    assert_eq!(model.probability_dense(&rows[0]).unwrap(), 0.5);
}
