//! The candidates a top-k keeps.

use std::cmp::Reverse;
use std::collections::BinaryHeap;

/// A candidate of a top-k. The greater one is the better one: the higher score, and
/// among equal scores the lower record ID.
pub(super) struct Kept {
    pub(super) score: f32,
    pub(super) position: u64,
    pub(super) row: u64,
}

impl PartialEq for Kept {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == std::cmp::Ordering::Equal
    }
}

impl Eq for Kept {}

impl Ord for Kept {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.score
            .total_cmp(&other.score)
            .then(other.position.cmp(&self.position))
    }
}

impl PartialOrd for Kept {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

pub(super) const KEPT_BYTES: u64 = std::mem::size_of::<Kept>() as u64;

/// The best `most` candidates seen so far.
pub(super) struct Best {
    pub(super) kept: BinaryHeap<Reverse<Kept>>,
    most: u64,
}

impl Best {
    pub(super) fn new(most: u64) -> Self {
        Self {
            kept: BinaryHeap::with_capacity(most as usize),
            most,
        }
    }

    /// Forgets the candidates and keeps their room: a selection that reads its
    /// source again holds one list of candidates, the one it asked the budget for.
    pub(super) fn clear(&mut self) {
        self.kept.clear();
    }

    pub(super) fn offer(&mut self, candidate: Kept) {
        if (self.kept.len() as u64) < self.most {
            self.kept.push(Reverse(candidate));
        } else if self.kept.peek().is_some_and(|worst| candidate > worst.0) {
            self.kept.pop();
            self.kept.push(Reverse(candidate));
        }
    }
}
