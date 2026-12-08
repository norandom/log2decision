//! The exact search by vector (requirements 5.3, 5.4, 5.6; task 1.9).
//!
//! [`Store::nearest`] compares query vectors with the stored vectors of the logs that a
//! [`Filter`] names and returns, for each query, the nearest of them with their
//! distances. Every stored vector that passes the filter is compared: there is no
//! approximate index.
//!
//! # The distance
//!
//! The distance is the squared L2 distance, in 32-bit floats:
//! `(v - q) · (v - q)` for a stored vector `v` and a query `q`. The difference is
//! formed first and its product with itself, a `1 × d` by `d × 1` matrix product, is
//! computed by `faer` (`faer::linalg::matmul::dot::inner_prod`, its SIMD kernel for the
//! CPU at hand). It is not computed as `|v|² + |q|² - 2 v·q` with one matrix product
//! over a whole batch, although that is faster: that form loses the small distances to
//! cancellation (two equal unit vectors come out at about 1e-7, not 0, and the nearest
//! are the ones that suffer), and the store does not require unit vectors. As it is, a
//! stored vector equal to the query is at the distance 0 exactly, and a distance
//! depends on its two vectors only, so it is the same whatever batch the stored vector
//! was read in (requirement 12.6). It can differ in its last bits between CPUs with
//! different SIMD widths.
//!
//! # Order
//!
//! The hits of a query come nearest first. Among equal distances the log that was
//! stored first comes first (the order of `seq`, the insertion order of the store), and
//! where the cut at `k` falls inside such a tie, the logs stored first are kept. Two
//! distances are equal when their 32-bit values are.
//!
//! # Filter before distance (requirement 5.4)
//!
//! The filter is applied by the statement that yields the stored vectors (the text
//! index, the label and the source in SQL, the rest per row, see [`crate::query`]), so
//! only the logs it names are compared and ranked.
//!
//! # Memory (requirement 12)
//!
//! The search holds, for as long as it runs, the share of any search with its filter
//! ([`crate::Explain::held_bytes`]: SQLite's fixed share, and with a phrase what the
//! text index and the reading of texts take, see [`crate::query`]) and the best hits
//! so far of every query (16 bytes per hit kept). The stored vectors are read in
//! batches sized by the caller's budget, [`NEAREST_ROW_BYTES`] and the vector per row,
//! with the free memory read again before each batch; a batch is compared with every
//! query and then dropped. Many queries are answered in one pass over the store. The
//! hits are then read back as rows, which is counted first and asked of the budget
//! like any reading of rows.
//!
//! faer is used for that one inner product and for nothing else.

mod search;

use std::cmp::Ordering;
use std::collections::BinaryHeap;

use faer::linalg::matmul::dot::inner_prod;
use faer::{Conj, col::ColRef, row::RowRef};
use l2d_core::BatchPlan;
use l2d_core::polars::prelude::DataFrame;

// Named by intra-doc links only.
#[cfg(doc)]
use crate::{Filter, Store};

/// What the budget is asked for per stored vector of a batch, beside the vector
/// itself: its place in the insertion order (8 bytes), doubled.
pub const NEAREST_ROW_BYTES: u64 = 16;

/// What a kept hit takes while the store is searched: a distance and a row number.
const HIT_BYTES: u64 = 16;

/// What [`Store::nearest`] found.
#[derive(Debug, Clone)]
pub struct Nearest {
    /// The hits frame ([`crate::hits_schema`]): for each query, in the order of the
    /// queries, its nearest logs, nearest first. `query` is the number of the query
    /// from 0, `distance` the squared L2 distance; the other columns are those of the
    /// stored row without the vector (`group` for requirement 6.7).
    pub hits: DataFrame,
    /// The query vectors given.
    pub queries: u64,
    /// The stored logs the filter named, each of which was compared with every query.
    pub candidates: u64,
    /// What the search held of the budget for as long as it ran: the share of a search
    /// with its filter ([`crate::Explain::held_bytes`]) and the best hits of every
    /// query. 0 when nothing was read.
    pub held_bytes: u64,
    /// What the budget was asked for the hits frame.
    pub hits_bytes: u64,
    /// The free memory observed, the limit, the bytes per stored vector and the batch
    /// sizes used (requirement 12.3, 12.8); `None` when nothing was read (no query,
    /// `k` = 0, an empty store, a phrase no text can hold).
    pub plan: Option<BatchPlan>,
}
/// A stored log as a hit: ordered by distance, then by insertion order.
#[derive(Debug, Clone, Copy)]
struct Near {
    distance: f32,
    seq: i64,
}

impl Ord for Near {
    fn cmp(&self, other: &Self) -> Ordering {
        self.distance
            .total_cmp(&other.distance)
            .then(self.seq.cmp(&other.seq))
    }
}

impl PartialOrd for Near {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl PartialEq for Near {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == Ordering::Equal
    }
}

impl Eq for Near {}

/// The squared L2 distance of `a` and `b`; `difference` is scratch of their length.
fn squared_l2(a: &[f32], b: &[f32], difference: &mut [f32]) -> f32 {
    for ((d, x), y) in difference.iter_mut().zip(a).zip(b) {
        *d = x - y;
    }
    inner_prod(
        RowRef::from_slice(difference),
        Conj::No,
        ColRef::from_slice(difference),
        Conj::No,
    )
}

/// Compares the stored vectors of a batch (`vectors`, one after the other, with their
/// places `seqs` in the insertion order) with every query and keeps the `keep` best of
/// each.
fn rank(
    vectors: &[f32],
    seqs: &[i64],
    queries: &[f32],
    dimension: usize,
    keep: usize,
    best: &mut [BinaryHeap<Near>],
    difference: &mut [f32],
) {
    for (query, best) in queries.chunks_exact(dimension).zip(best) {
        for (vector, &seq) in vectors.chunks_exact(dimension).zip(seqs) {
            let near = Near {
                distance: squared_l2(vector, query, difference),
                seq,
            };
            if best.len() < keep {
                best.push(near);
            } else if let Some(mut worst) = best.peek_mut()
                && near < *worst
            {
                *worst = near;
            }
        }
    }
}
