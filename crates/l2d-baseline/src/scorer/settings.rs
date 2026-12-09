//! The settings of a scorer (`BaselineSettings`): everything that decides the model,
//! with the defaults of the iteration cap and of the tolerance, and how they become the
//! hashing and the solver settings, or why they are not usable.

use crate::hashing::{CharHasher, HashingSettings, RoutingMode};
use crate::logreg::LogRegSettings;

// Named by intra-doc links only.
#[cfg(doc)]
use super::BaselineScorer;

/// Default iteration cap of a fit: about five times what HTTP CSIC 2010 needs at the
/// default tolerance (see [`DEFAULT_TOLERANCE`]), so the cap is a safety limit and not
/// the usual way a fit ends.
pub const DEFAULT_MAX_ITER: u32 = 1_000;
/// Default bound on the gradient norm of the summed loss.
///
/// Measured on HTTP CSIC 2010 (25,608 distinct texts, 65,536 buckets, `l2` 1.0, release
/// build, `tests/scorer_csic/measurements.rs`):
///
/// | Tolerance | keep | strip | isolate | Largest ratio change against `1e-6` |
/// |-----------|------|-------|---------|--------------------------------------|
/// | `1e-1` | 99 iterations | 81 | 84 | 6.1e-4 |
/// | `1e-2` | 141 | 114 | 122 | 6.4e-5 |
/// | `1e-3` | 178 | 149 | 154 | 5.7e-6 |
/// | `1e-4` | 221 | 202 | 201 | 3.0e-7 |
/// | `1e-5`, `1e-6` | 236 | 206 | 219 | reference |
///
/// At `1e-3` every mode ends by the gradient criterion (norms 8.1e-4 to 1.0e-3). The
/// smallest gradient norm double precision reaches on this data is between 3.6e-5 and
/// 1.2e-4: at `1e-5` no mode meets the gradient criterion (keep and strip stop because
/// the objective no longer changes, isolate stops in the line search at 1.2e-4), and
/// `1e-4` sits on that floor. `1e-3` is ten times above the floor and changes no ratio
/// by more than 6e-6, far below what a ranking or a `f32` ratio can show. A fit of the
/// whole dataset takes about 5 to 15 s in a release build and about 95 s in a debug
/// build.
///
/// The bound is absolute on the summed loss, so the floor rises with the number of
/// rows; for much larger inputs check [`BaselineScorer::gradient_converged`].
pub const DEFAULT_TOLERANCE: f64 = 1e-3;

/// Everything that decides the model. All of it is saved and is part of the revision.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BaselineSettings {
    /// Hash buckets per feature space.
    pub buckets: u32,
    /// Longest n-gram in bytes.
    pub ngram_max: u8,
    /// Treatment of the routing part of a text (requirement 2.6).
    pub routing: RoutingMode,
    /// Strength of the L2 penalty on the summed loss; the bias is not penalized.
    pub l2: f64,
    /// Largest number of solver iterations.
    pub max_iter: u32,
    /// The fit has converged when the gradient norm of the summed loss is below this. It
    /// is an absolute bound, so it is stricter the more rows there are.
    pub tolerance: f64,
}

impl Default for BaselineSettings {
    fn default() -> Self {
        let hashing = HashingSettings::default();
        Self {
            buckets: hashing.buckets,
            ngram_max: hashing.ngram_max,
            routing: hashing.routing,
            l2: 1.0,
            max_iter: DEFAULT_MAX_ITER,
            tolerance: DEFAULT_TOLERANCE,
        }
    }
}

impl BaselineSettings {
    /// The feature rule of these settings.
    pub fn hashing(&self) -> HashingSettings {
        HashingSettings {
            buckets: self.buckets,
            ngram_max: self.ngram_max,
            routing: self.routing,
        }
    }

    /// The solver settings.
    pub fn logreg(&self) -> LogRegSettings {
        LogRegSettings {
            l2: self.l2,
            max_iter: self.max_iter,
            tolerance: self.tolerance,
        }
    }

    /// The hasher of these settings, or why the settings are not usable.
    pub(super) fn hasher(&self) -> Result<CharHasher, String> {
        let hasher = CharHasher::new(self.hashing()).map_err(|error| error.to_string())?;
        if !self.l2.is_finite() || self.l2 < 0.0 {
            return Err(format!(
                "the L2 penalty must be finite and not negative, not {}",
                self.l2
            ));
        }
        if !self.tolerance.is_finite() || self.tolerance < 0.0 {
            return Err(format!(
                "the tolerance must be finite and not negative, not {}",
                self.tolerance
            ));
        }
        if self.max_iter == 0 {
            return Err("the iteration cap must be at least 1".into());
        }
        Ok(hasher)
    }
}
