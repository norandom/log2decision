//! The objective a fit minimizes (`Objective`, its value and its gradient) and the fit
//! itself (`fit`): the L-BFGS solver with its line search, run on a sparse or a dense
//! design, and the report of how it ended.

use std::cell::RefCell;

use argmin::core::{CostFunction, Error as SolverError, Executor, Gradient, State};
use argmin::core::{TerminationReason, TerminationStatus};
use argmin::solver::linesearch::MoreThuenteLineSearch;
use argmin::solver::quasinewton::LBFGS;
use ndarray::Array1;

use super::design::Design;
use super::{FitReport, LogReg, LogRegError, LogRegSettings, Termination};

/// Number of past steps the L-BFGS solver keeps, as in `linfa-logistic`.
const HISTORY: usize = 10;

/// The logistic function, evaluated without overflow for any finite `z`.
pub(super) fn sigmoid(z: f64) -> f64 {
    if z >= 0.0 {
        1.0 / (1.0 + (-z).exp())
    } else {
        let e = z.exp();
        e / (1.0 + e)
    }
}

/// `ln(1 + exp(t))`, evaluated without overflow for any finite `t`.
fn softplus(t: f64) -> f64 {
    t.max(0.0) + (-t.abs()).exp().ln_1p()
}

/// The objective of the module documentation over a row matrix. The parameter vector
/// holds the weights first and the bias last.
///
/// The solver asks for the value and then the gradient at one point, and for the gradient
/// of an accepted point a second time. The margins and the gradient of the last point are
/// therefore kept. Both are pure functions of the point, so reusing them changes no bit
/// of the result; it only saves passes over the rows.
struct Objective<'a, D> {
    design: &'a D,
    positive: &'a [bool],
    l2: f64,
    last: RefCell<Option<Evaluation>>,
}

/// What is known about the objective at one parameter vector.
struct Evaluation {
    parameters: Vec<f64>,
    /// `x_i . w + b` for every row.
    margins: Vec<f64>,
    gradient: Option<Vec<f64>>,
}

impl<'a, D: Design> Objective<'a, D> {
    fn new(design: &'a D, positive: &'a [bool], l2: f64) -> Self {
        Self {
            design,
            positive,
            l2,
            last: RefCell::new(None),
        }
    }

    /// Runs `use_evaluation` on the evaluation at `parameters`, computing the margins
    /// first unless the last point was the same, bit for bit.
    fn at<R>(&self, parameters: &[f64], use_evaluation: impl FnOnce(&mut Evaluation) -> R) -> R {
        let mut last = self.last.borrow_mut();
        let known = last.as_ref().is_some_and(|evaluation| {
            evaluation.parameters.len() == parameters.len()
                && evaluation
                    .parameters
                    .iter()
                    .zip(parameters)
                    .all(|(a, b)| a.to_bits() == b.to_bits())
        });
        if !known {
            let columns = self.design.columns();
            let mut margins = vec![0.0; self.design.rows()];
            self.design
                .margins(&parameters[..columns], parameters[columns], &mut margins);
            *last = Some(Evaluation {
                parameters: parameters.to_vec(),
                margins,
                gradient: None,
            });
        }
        use_evaluation(last.as_mut().expect("the evaluation was just stored"))
    }

    fn value(&self, parameters: &[f64]) -> f64 {
        let loss = self.at(parameters, |evaluation| {
            let mut loss = 0.0;
            for (margin, positive) in evaluation.margins.iter().zip(self.positive) {
                loss += softplus(if *positive { -margin } else { *margin });
            }
            loss
        });
        let mut squares = 0.0;
        for weight in &parameters[..self.design.columns()] {
            squares += weight * weight;
        }
        loss + 0.5 * self.l2 * squares
    }

    fn gradient(&self, parameters: &[f64]) -> Vec<f64> {
        self.at(parameters, |evaluation| {
            if evaluation.gradient.is_none() {
                evaluation.gradient = Some(self.gradient_from(parameters, &evaluation.margins));
            }
            evaluation.gradient.clone().unwrap_or_default()
        })
    }

    fn gradient_from(&self, parameters: &[f64], margins: &[f64]) -> Vec<f64> {
        let columns = self.design.columns();
        // Residual of a row: probability minus target, written so that neither class
        // loses digits near a probability of 0 or 1.
        let residuals: Vec<f64> = margins
            .iter()
            .zip(self.positive)
            .map(|(margin, positive)| {
                if *positive {
                    -sigmoid(-margin)
                } else {
                    sigmoid(*margin)
                }
            })
            .collect();
        let mut gradient = vec![0.0; columns + 1];
        self.design
            .add_weighted_rows(&residuals, &mut gradient[..columns]);
        for (slot, weight) in gradient.iter_mut().zip(&parameters[..columns]) {
            *slot += self.l2 * weight;
        }
        let mut bias_slope = 0.0;
        for residual in &residuals {
            bias_slope += residual;
        }
        gradient[columns] = bias_slope;
        gradient
    }
}

fn contiguous(parameters: &Array1<f64>) -> Result<&[f64], SolverError> {
    parameters
        .as_slice()
        .ok_or_else(|| SolverError::msg("the parameter vector is not contiguous"))
}

impl<D: Design> CostFunction for Objective<'_, D> {
    type Param = Array1<f64>;
    type Output = f64;

    fn cost(&self, parameters: &Self::Param) -> Result<Self::Output, SolverError> {
        Ok(self.value(contiguous(parameters)?))
    }
}

impl<D: Design> Gradient for Objective<'_, D> {
    type Param = Array1<f64>;
    type Gradient = Array1<f64>;

    fn gradient(&self, parameters: &Self::Param) -> Result<Self::Gradient, SolverError> {
        Ok(Array1::from_vec(Objective::gradient(
            self,
            contiguous(parameters)?,
        )))
    }
}

fn solver_error(error: SolverError) -> LogRegError {
    LogRegError::Solver(error.to_string())
}

/// Fits the model on a checked row matrix.
pub(super) fn fit<D: Design>(
    design: &D,
    labels: &[bool],
    settings: &LogRegSettings,
) -> Result<(LogReg, FitReport), LogRegError> {
    settings.validate()?;
    if design.rows() == 0 {
        return Err(LogRegError::NoRows);
    }
    if labels.len() != design.rows() {
        return Err(LogRegError::LabelCount {
            rows: design.rows(),
            labels: labels.len(),
        });
    }
    let positive = labels.iter().filter(|label| **label).count();
    let negative = labels.len() - positive;
    if positive == 0 || negative == 0 {
        return Err(LogRegError::SingleClass { positive, negative });
    }

    let columns = design.columns();
    let line_search: MoreThuenteLineSearch<Array1<f64>, Array1<f64>, f64> =
        MoreThuenteLineSearch::new();
    let solver = LBFGS::new(line_search, HISTORY)
        .with_tolerance_grad(settings.tolerance)
        .map_err(solver_error)?;
    let start = Array1::<f64>::zeros(columns + 1);
    let result = Executor::new(Objective::new(design, labels, settings.l2), solver)
        .configure(|state| state.param(start).max_iters(u64::from(settings.max_iter)))
        .run()
        .map_err(solver_error)?;

    let mut state = result.state;
    let termination = match state.get_termination_status() {
        TerminationStatus::Terminated(TerminationReason::SolverConverged) => Termination::Converged,
        TerminationStatus::Terminated(TerminationReason::MaxItersReached) => {
            Termination::IterationCap
        }
        TerminationStatus::Terminated(TerminationReason::SolverExit(_)) => {
            Termination::LineSearchStopped
        }
        other => return Err(LogRegError::Solver(format!("unexpected end: {other:?}"))),
    };
    let iterations = state.get_iter();
    let parameters = match state.take_best_param() {
        Some(best) => best.to_vec(),
        None => vec![0.0; columns + 1],
    };
    if parameters.iter().any(|value| !value.is_finite()) {
        return Err(LogRegError::NonFiniteModel);
    }

    let objective = Objective::new(design, labels, settings.l2);
    let gradient = objective.gradient(&parameters);
    let mut squares = 0.0;
    for slope in &gradient {
        squares += slope * slope;
    }
    let report = FitReport {
        iterations,
        termination,
        objective: objective.value(&parameters),
        gradient_norm: squares.sqrt(),
    };
    let model = LogReg {
        bias: parameters[columns],
        weights: {
            let mut weights = parameters;
            weights.truncate(columns);
            weights
        },
    };
    Ok((model, report))
}
