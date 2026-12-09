//! Deterministic L2-penalized logistic regression over sparse or dense rows.
//!
//! # Objective
//!
//! For weights `w`, bias `b`, rows `x_i` and signs `s_i` (`+1` for a positive row, `-1`
//! for a negative one) the fit minimizes
//!
//! ```text
//! F(w, b) = sum_i ln(1 + exp(-s_i * (x_i . w + b))) + (l2 / 2) * ||w||^2
//! ```
//!
//! - The loss is the **sum** over rows, not the mean: with twice the rows, the same `l2`
//!   penalizes half as strongly. `l2` is the `alpha` of `linfa-logistic` and the inverse
//!   of the `C` of scikit-learn.
//! - The **bias is not penalized**. A model always has a bias (intercept).
//! - A positive row is one whose label is `true`; [`LogReg::probability_sparse`] and its
//!   siblings return the probability of that class.
//!
//! # Solver
//!
//! The optimizer is the L-BFGS solver of the `argmin` crate (0.11) with a history of ten
//! steps and its Moré–Thuente line search, started from the zero vector. This is the
//! solver, the history length, the line search and the start that `linfa-logistic` 0.8
//! uses; its objective is the one above. `linfa-logistic` itself is not called because it
//! fits dense matrices only, and a dense matrix of one training fold of the baseline
//! (20,000 rows by 65,536 columns) would need more than 10 GB. The optimizer's vector
//! arithmetic runs on `ndarray` vectors through `argmin-math`.
//!
//! The fit stops when the Euclidean norm of the gradient of `F` falls below
//! [`LogRegSettings::tolerance`], when `F` changes by less than the machine epsilon
//! between two iterations (both reported as [`Termination::Converged`]), or after
//! [`LogRegSettings::max_iter`] iterations ([`Termination::IterationCap`]). A capped fit
//! is not an error: it returns the best parameters seen, and [`FitReport`] says so.
//!
//! # Determinism
//!
//! Equal rows in equal order with equal labels and settings give bit-equal weights, in
//! every run and process of the same build on the same machine:
//!
//! - no random number is drawn; the start is the zero vector,
//! - nothing runs in parallel: neither `argmin` (its `rayon` feature is off) nor `ndarray`
//!   (no thread pool, no BLAS backend) nor this module starts a thread,
//! - every sum is taken in one fixed order: rows in input order, entries of a row in
//!   ascending column order, and the fixed order of `ndarray`'s dot product,
//! - no time, address, hash-map order or environment value enters the arithmetic.
//!
//! A sparse matrix and the dense matrix with the same entries give bit-equal models as
//! well, because the dense kernels add the same terms in the same order plus zeros.
//!
//! Row order is part of the input: other orders reach the same optimum only up to
//! rounding. Across machines or toolchains the bits may differ, because `exp` and `ln_1p`
//! come from the platform's mathematics library.
//!
//! # Scale
//!
//! Memory is the stored entries (12 bytes each) plus a few dozen vectors of the model's
//! length; one iteration costs a handful of passes over the entries.

mod design;
mod solver;

use crate::hashing::SparseRow;

pub use design::SparseMatrix;

use design::{check_entries, dot_entries};
use solver::{fit, sigmoid};

/// Settings of a fit. The defaults are those of `linfa-logistic`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LogRegSettings {
    /// Strength of the L2 penalty (see the module documentation), finite and not
    /// negative. With `0.0` separable rows have no finite optimum; the fit then stops at
    /// the iteration cap or when the loss no longer changes.
    pub l2: f64,
    /// Largest number of L-BFGS iterations, at least 1.
    pub max_iter: u32,
    /// The fit has converged when the Euclidean norm of the gradient of the objective is
    /// below this value. Finite and not negative. It is an absolute bound on the gradient
    /// of the summed loss, so it is stricter the more rows there are.
    pub tolerance: f64,
}

impl Default for LogRegSettings {
    fn default() -> Self {
        Self {
            l2: 1.0,
            max_iter: 100,
            tolerance: 1e-4,
        }
    }
}

impl LogRegSettings {
    fn validate(&self) -> Result<(), LogRegError> {
        if !self.l2.is_finite() || self.l2 < 0.0 {
            return Err(LogRegError::InvalidSettings {
                name: "l2",
                value: self.l2,
            });
        }
        if !self.tolerance.is_finite() || self.tolerance < 0.0 {
            return Err(LogRegError::InvalidSettings {
                name: "tolerance",
                value: self.tolerance,
            });
        }
        if self.max_iter == 0 {
            return Err(LogRegError::InvalidSettings {
                name: "max_iter",
                value: 0.0,
            });
        }
        Ok(())
    }
}

/// Why a fit or a score was refused. Row numbers count from 0; a single scored row is
/// row 0.
#[derive(Debug, Clone, PartialEq, thiserror::Error)]
pub enum LogRegError {
    /// A setting is outside its documented range.
    #[error("setting `{name}` has the unusable value {value}")]
    InvalidSettings { name: &'static str, value: f64 },
    /// There is nothing to fit.
    #[error("no rows were supplied")]
    NoRows,
    /// Rows and labels differ in number.
    #[error("{rows} rows but {labels} labels")]
    LabelCount { rows: usize, labels: usize },
    /// All labels are equal.
    #[error("only one class is present: {positive} positive and {negative} negative rows")]
    SingleClass { positive: usize, negative: usize },
    /// A dense row is not as long as the first row or as the model.
    #[error("row {row} has {found} values where {expected} are expected")]
    RowLength {
        row: usize,
        expected: usize,
        found: usize,
    },
    /// The index and value lists of a sparse row differ in length.
    #[error("row {row} has {indices} indices but {values} values")]
    EntryCount {
        row: usize,
        indices: usize,
        values: usize,
    },
    /// A sparse row holds a column at or above the dimension.
    #[error("row {row} holds index {index}, outside the dimension {dimension}")]
    IndexOutOfRange {
        row: usize,
        index: u32,
        dimension: usize,
    },
    /// The columns of a sparse row are not strictly ascending.
    #[error("the indices of row {row} are not strictly ascending")]
    UnorderedIndices { row: usize },
    /// A row holds NaN or an infinity.
    #[error("row {row} holds a value that is not finite")]
    NonFinite { row: usize },
    /// A weight or the bias is NaN or an infinity.
    #[error("a model parameter is not finite")]
    NonFiniteModel,
    /// The solver reported an error of its own.
    #[error("the solver failed: {0}")]
    Solver(String),
}

/// Why a fit ended.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Termination {
    /// The gradient norm fell below the tolerance, or the objective stopped changing.
    Converged,
    /// [`LogRegSettings::max_iter`] iterations were used up.
    IterationCap,
    /// The line search could not improve on the current point (for example at the limit
    /// of floating-point resolution). The best parameters seen are returned.
    LineSearchStopped,
}

/// How a fit ended. `objective` and `gradient_norm` are evaluated at the returned model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FitReport {
    /// L-BFGS iterations performed.
    pub iterations: u64,
    /// Why the fit ended.
    pub termination: Termination,
    /// Value of the objective at the returned model.
    pub objective: f64,
    /// Euclidean norm of the gradient of the objective at the returned model.
    pub gradient_norm: f64,
}

impl FitReport {
    /// Whether the fit ended by convergence rather than at the cap or in the line search.
    pub fn converged(&self) -> bool {
        self.termination == Termination::Converged
    }
}

/// Dense rows of equal length, one after the other.
struct DenseMatrix {
    rows: usize,
    columns: usize,
    values: Vec<f64>,
}

/// A fitted logistic regression: one weight per column and a bias.
#[derive(Debug, Clone, PartialEq)]
pub struct LogReg {
    weights: Vec<f64>,
    bias: f64,
}

impl LogReg {
    /// Fits hashed rows whose columns are `0..dimension`; `labels[i]` is `true` when row
    /// `i` is positive. Size `dimension` from [`crate::hashing::CharHasher::dimension`].
    pub fn fit_sparse(
        rows: &[SparseRow],
        dimension: u32,
        labels: &[bool],
        settings: &LogRegSettings,
    ) -> Result<(Self, FitReport), LogRegError> {
        fit(&SparseMatrix::from_rows(dimension, rows)?, labels, settings)
    }

    /// Fits the rows of a sparse matrix; `labels[i]` is `true` when row `i` is positive.
    pub fn fit_matrix(
        matrix: &SparseMatrix,
        labels: &[bool],
        settings: &LogRegSettings,
    ) -> Result<(Self, FitReport), LogRegError> {
        fit(matrix, labels, settings)
    }

    /// Fits dense rows of equal length (`f64` or `f32` values, as vectors, arrays or
    /// slices); `labels[i]` is `true` when row `i` is positive. The dimension is the
    /// length of the first row.
    pub fn fit_dense<R: AsRef<[T]>, T: Copy + Into<f64>>(
        rows: &[R],
        labels: &[bool],
        settings: &LogRegSettings,
    ) -> Result<(Self, FitReport), LogRegError> {
        let columns = rows.first().map_or(0, |row| row.as_ref().len());
        let mut values = Vec::with_capacity(rows.len() * columns);
        for (row, cells) in rows.iter().enumerate() {
            let cells = cells.as_ref();
            if cells.len() != columns {
                return Err(LogRegError::RowLength {
                    row,
                    expected: columns,
                    found: cells.len(),
                });
            }
            for cell in cells {
                let value: f64 = (*cell).into();
                if !value.is_finite() {
                    return Err(LogRegError::NonFinite { row });
                }
                values.push(value);
            }
        }
        let matrix = DenseMatrix {
            rows: rows.len(),
            columns,
            values,
        };
        fit(&matrix, labels, settings)
    }

    /// A model from stored parameters, which must be finite.
    pub fn from_parts(weights: Vec<f64>, bias: f64) -> Result<Self, LogRegError> {
        if !bias.is_finite() || weights.iter().any(|weight| !weight.is_finite()) {
            return Err(LogRegError::NonFiniteModel);
        }
        Ok(Self { weights, bias })
    }

    /// The weight of every column.
    pub fn weights(&self) -> &[f64] {
        &self.weights
    }

    /// The bias (intercept).
    pub fn bias(&self) -> f64 {
        self.bias
    }

    /// Number of columns the model was fitted on.
    pub fn dimension(&self) -> usize {
        self.weights.len()
    }

    /// Probability, in `0.0..=1.0`, that a hashed row is positive. An empty row scores the
    /// logistic function of the bias.
    pub fn probability_sparse(&self, row: &SparseRow) -> Result<f64, LogRegError> {
        self.probability_entries(row.indices(), row.values())
    }

    /// Probability that a sparse row, given as strictly ascending column indices and
    /// their values, is positive.
    pub fn probability_entries(&self, indices: &[u32], values: &[f64]) -> Result<f64, LogRegError> {
        check_entries(0, indices, values, self.weights.len())?;
        Ok(sigmoid(
            dot_entries(indices, values, &self.weights) + self.bias,
        ))
    }

    /// Probability that a dense row of the model's dimension is positive.
    pub fn probability_dense<T: Copy + Into<f64>>(&self, row: &[T]) -> Result<f64, LogRegError> {
        if row.len() != self.weights.len() {
            return Err(LogRegError::RowLength {
                row: 0,
                expected: self.weights.len(),
                found: row.len(),
            });
        }
        let mut sum = 0.0;
        for (cell, weight) in row.iter().zip(&self.weights) {
            let value: f64 = (*cell).into();
            if !value.is_finite() {
                return Err(LogRegError::NonFinite { row: 0 });
            }
            sum += value * weight;
        }
        Ok(sigmoid(sum + self.bias))
    }
}
