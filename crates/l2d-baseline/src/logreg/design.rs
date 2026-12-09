//! The row matrices a fit reads and the two products the objective takes of them: the
//! sparse matrix in compressed row form (`SparseMatrix`) with the check of a sparse
//! row, and the `Design` it shares with the dense matrix of the parent (`DenseMatrix`).

use crate::hashing::SparseRow;

use super::{DenseMatrix, LogRegError};

// Named by intra-doc links only.
#[cfg(doc)]
use super::LogReg;

/// Checks one sparse row: as many indices as values, strictly ascending indices below
/// `dimension`, finite values.
pub(super) fn check_entries(
    row: usize,
    indices: &[u32],
    values: &[f64],
    dimension: usize,
) -> Result<(), LogRegError> {
    if indices.len() != values.len() {
        return Err(LogRegError::EntryCount {
            row,
            indices: indices.len(),
            values: values.len(),
        });
    }
    if indices.windows(2).any(|pair| pair[0] >= pair[1]) {
        return Err(LogRegError::UnorderedIndices { row });
    }
    if let Some(&index) = indices.last()
        && index as usize >= dimension
    {
        return Err(LogRegError::IndexOutOfRange {
            row,
            index,
            dimension,
        });
    }
    if values.iter().any(|value| !value.is_finite()) {
        return Err(LogRegError::NonFinite { row });
    }
    Ok(())
}

/// Sparse rows in compressed row form: the training input of [`LogReg::fit_matrix`].
#[derive(Debug, Clone, PartialEq)]
pub struct SparseMatrix {
    dimension: u32,
    /// `starts[i]..starts[i + 1]` is the entry range of row `i`.
    starts: Vec<usize>,
    indices: Vec<u32>,
    values: Vec<f64>,
}

impl SparseMatrix {
    /// A matrix without rows whose columns are `0..dimension`.
    pub fn new(dimension: u32) -> Self {
        Self {
            dimension,
            starts: vec![0],
            indices: Vec::new(),
            values: Vec::new(),
        }
    }

    /// A matrix without rows that has room for exactly `rows` rows and `stored` entries,
    /// so that appending up to that many does not allocate again.
    pub fn with_capacity(dimension: u32, rows: usize, stored: usize) -> Self {
        let mut starts = Vec::with_capacity(rows + 1);
        starts.push(0);
        Self {
            dimension,
            starts,
            indices: Vec::with_capacity(stored),
            values: Vec::with_capacity(stored),
        }
    }

    /// Makes room for exactly `additional` more entries.
    pub fn reserve_entries(&mut self, additional: usize) {
        self.indices.reserve_exact(additional);
        self.values.reserve_exact(additional);
    }

    /// The matrix of `rows`, in their order. Size `dimension` from
    /// [`crate::hashing::CharHasher::dimension`].
    pub fn from_rows(dimension: u32, rows: &[SparseRow]) -> Result<Self, LogRegError> {
        let stored = rows.iter().map(SparseRow::len).sum();
        let mut matrix = Self::new(dimension);
        matrix.starts.reserve(rows.len());
        matrix.indices.reserve(stored);
        matrix.values.reserve(stored);
        for row in rows {
            matrix.push_row(row.indices(), row.values())?;
        }
        Ok(matrix)
    }

    /// Appends a row given as strictly ascending column indices and their finite values.
    /// A refused row leaves the matrix unchanged.
    pub fn push_row(&mut self, indices: &[u32], values: &[f64]) -> Result<(), LogRegError> {
        check_entries(self.rows(), indices, values, self.dimension as usize)?;
        self.indices.extend_from_slice(indices);
        self.values.extend_from_slice(values);
        self.starts.push(self.indices.len());
        Ok(())
    }

    /// Number of rows.
    pub fn rows(&self) -> usize {
        self.starts.len() - 1
    }

    /// Number of columns.
    pub fn dimension(&self) -> u32 {
        self.dimension
    }

    /// Number of stored entries.
    pub fn stored(&self) -> usize {
        self.indices.len()
    }
}

/// The two products of a row matrix the objective needs. Both implementations add the
/// terms of a sum in the same order (rows in order, columns ascending within a row), and
/// a dense matrix only adds further zeros, so equal matrices give equal bits.
pub(super) trait Design {
    fn rows(&self) -> usize;
    fn columns(&self) -> usize;
    /// `out[i] = x_i . weights + bias`.
    fn margins(&self, weights: &[f64], bias: f64, out: &mut [f64]);
    /// `sums[j] += sum_i x_ij * factors[i]`.
    fn add_weighted_rows(&self, factors: &[f64], sums: &mut [f64]);
}

impl Design for SparseMatrix {
    fn rows(&self) -> usize {
        SparseMatrix::rows(self)
    }

    fn columns(&self) -> usize {
        self.dimension as usize
    }

    fn margins(&self, weights: &[f64], bias: f64, out: &mut [f64]) {
        for (row, slot) in out.iter_mut().enumerate() {
            let range = self.starts[row]..self.starts[row + 1];
            *slot = dot_entries(&self.indices[range.clone()], &self.values[range], weights) + bias;
        }
    }

    fn add_weighted_rows(&self, factors: &[f64], sums: &mut [f64]) {
        // Plain index loops here and in `dot_entries`: these two loops are the whole cost
        // of a fit, and iterator chains make an unoptimized build several times slower.
        for (row, factor) in factors.iter().enumerate() {
            let mut entry = self.starts[row];
            let end = self.starts[row + 1];
            while entry < end {
                sums[self.indices[entry] as usize] += self.values[entry] * factor;
                entry += 1;
            }
        }
    }
}

impl Design for DenseMatrix {
    fn rows(&self) -> usize {
        self.rows
    }

    fn columns(&self) -> usize {
        self.columns
    }

    fn margins(&self, weights: &[f64], bias: f64, out: &mut [f64]) {
        for (row, slot) in out.iter_mut().enumerate() {
            let values = &self.values[row * self.columns..(row + 1) * self.columns];
            *slot = dot_dense(values, weights) + bias;
        }
    }

    fn add_weighted_rows(&self, factors: &[f64], sums: &mut [f64]) {
        for (row, factor) in factors.iter().enumerate() {
            let values = &self.values[row * self.columns..(row + 1) * self.columns];
            for (sum, value) in sums.iter_mut().zip(values) {
                *sum += value * factor;
            }
        }
    }
}

/// `sum_k values[k] * weights[indices[k]]`, added in the order of the entries.
pub(super) fn dot_entries(indices: &[u32], values: &[f64], weights: &[f64]) -> f64 {
    let mut sum = 0.0;
    let mut entry = 0;
    while entry < indices.len() {
        sum += values[entry] * weights[indices[entry] as usize];
        entry += 1;
    }
    sum
}

/// `sum_j values[j] * weights[j]`, added in ascending order of `j`.
fn dot_dense(values: &[f64], weights: &[f64]) -> f64 {
    let mut sum = 0.0;
    for (value, weight) in values.iter().zip(weights) {
        sum += value * weight;
    }
    sum
}
