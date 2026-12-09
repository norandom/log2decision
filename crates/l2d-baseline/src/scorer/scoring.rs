//! Scoring texts with a fitted scorer: the columns of the scores frame, the memory a
//! load and a scored text take (`load_bytes`, `scoring_bytes`) with the few entries of
//! `baseline.json` the first reads, the fitted weights and bias, the ratios and the
//! scores frame.

use std::fs;
use std::path::Path;

use l2d_core::marks::{LOAD_FACTOR, REGEX_HELD_BYTES};
use l2d_core::polars::prelude::{Column, DataFrame};
use l2d_core::{L2dError, LogsFrame};
use serde::Deserialize;

use super::fitting::{CHECKED, HASHING_BYTES_PER_NGRAM};
use super::{
    BaselineScorer, FITTED_TEXTS_FILE, LOAD_FIXED_BYTES, MANIFEST_FILE, MARK_SET_FILE,
    OTHER_MARK_SET_FILE, WEIGHTS_FILE,
};

// Named by intra-doc links only.
#[cfg(doc)]
use crate::redact::RedactionRules;

/// Value of the `scorer` column of the scores frame.
pub const SCORER_KIND: &str = "baseline";
/// Scores frame column: the log text (String).
pub const SCORES_TEXT: &str = "text";
/// Value of the `scorer` column for a score fitted from a mark set (requirement 6.6:
/// `a score fitted from a mark set` is named as such; task 1.23).
pub const MARK_SET_SCORER_KIND: &str = "mark-set";
/// Scores frame column: the scorer kind (String): [`SCORER_KIND`], or
/// [`MARK_SET_SCORER_KIND`] for a score fitted from a mark set.
pub const SCORES_SCORER: &str = "scorer";
/// Scores frame column: the bad/good ratio (Float32), never null for this scorer.
pub const SCORES_RATIO: &str = "ratio";
/// Scores frame column: whether the scorer abstained (Boolean), always `false`.
pub const SCORES_ABSTAINED: &str = "abstained";
/// Scores frame column owned by this scorer (Boolean): the text has no features, and its
/// ratio is the constant of the module documentation.
pub const SCORES_NO_FEATURES: &str = "no_features";

/// The few entries of `baseline.json` [`BaselineScorer::load_bytes`] reads; the rest is
/// passed over.
#[derive(Debug, Deserialize)]
struct LoadPeek {
    #[serde(default)]
    redactions: Option<PatternPeek>,
}

#[derive(Debug, Deserialize)]
struct PatternPeek {
    pattern_rules: u64,
}

impl BaselineScorer {
    /// The memory [`BaselineScorer::load`] of `dir` takes at its peak, in bytes, from
    /// the sizes of the files and without reading them: the weights once (they are
    /// read in pieces of 64 KiB straight into their final form and hashed as they
    /// pass), the hash file once, `baseline.json` eight times (the text and what is
    /// parsed from it), and [`LOAD_FIXED_BYTES`] for the piece being read and the
    /// rest. 0 when no file is there; the load itself reports that.
    /// `tests/scorer_memory.rs` holds the heap of a load to this figure.
    ///
    /// A score with redaction rules or marks (format 3, task 1.23) adds the copies of
    /// its mark sets, `LOAD_FACTOR` times each (as `MarkSet::load` counts a mark-set
    /// file), and `REGEX_HELD_BYTES` for every rule that is a pattern. That count is the
    /// one figure read from `baseline.json` here (its `redactions.pattern_rules`, checked
    /// against the rules on load); a file that cannot be read adds nothing, and the load
    /// refuses it.
    pub fn load_bytes(dir: &Path) -> u64 {
        let size = |file: &str| fs::metadata(dir.join(file)).map_or(0, |found| found.len());
        let copies = size(MARK_SET_FILE)
            .saturating_add(size(OTHER_MARK_SET_FILE))
            .saturating_mul(LOAD_FACTOR);
        let files = size(WEIGHTS_FILE)
            .saturating_add(size(FITTED_TEXTS_FILE))
            .saturating_add(size(MANIFEST_FILE).saturating_mul(8))
            .saturating_add(copies);
        let patterns = fs::read(dir.join(MANIFEST_FILE))
            .ok()
            .and_then(|bytes| serde_json::from_slice::<LoadPeek>(&bytes).ok())
            .and_then(|peek| peek.redactions)
            .map_or(0, |redactions| {
                redactions.pattern_rules.saturating_mul(REGEX_HELD_BYTES)
            });
        match files {
            0 => 0,
            files => files
                .saturating_add(patterns)
                .saturating_add(LOAD_FIXED_BYTES),
        }
    }

    /// The fitted weights, one per column of the feature space.
    pub fn weights(&self) -> &[f64] {
        self.model.weights()
    }

    /// The fitted bias.
    pub fn bias(&self) -> f64 {
        self.model.bias()
    }

    /// The memory hashing one text of `longest_text_bytes` bytes is estimated to take
    /// while it is scored, in bytes: the figure the fit's estimate uses for its longest
    /// text (40 bytes per n-gram, `ngram_max` n-grams per byte). Texts are scored one
    /// after another, so the longest text of a set decides (task 1.10, for the memory
    /// budget of triage).
    ///
    /// With redaction rules the text is hashed after them: the figure is that of the
    /// longest the text can be after the rules ([`RedactionRules::redacted_bound`]; a
    /// placeholder longer than what it replaces makes the text longer), and the redacted
    /// buffers (previous output plus growth capacity of the next output) are added.
    pub fn scoring_bytes(&self, longest_text_bytes: u64) -> u64 {
        let (hashed, copy) = if self.rules.is_empty() {
            (longest_text_bytes, 0)
        } else {
            let redacted = self.rules.redacted_bound(longest_text_bytes);
            (redacted, redacted.saturating_mul(3))
        };
        hashed
            .saturating_mul(u64::from(self.settings.ngram_max))
            .saturating_mul(HASHING_BYTES_PER_NGRAM)
            .saturating_add(copy)
    }

    /// The ratio of `text` and whether the text has no features.
    fn score_one(&self, text: &str) -> (f32, bool) {
        // The score's rules first (16.7), the same as at fitting.
        let row = self.hasher.row_redacted(text, &self.rules);
        let probability = self
            .model
            .probability_sparse(&row)
            .expect("rows of the scorer's hasher fit the scorer's model");
        (probability as f32, row.is_empty())
    }

    /// The bad/good ratio of one text: `0.0..=1.0`, higher is more likely bad. A text
    /// without features gets the constant of the module documentation.
    pub fn ratio(&self, text: &str) -> f32 {
        self.score_one(text).0
    }

    /// The scores frame of the rows of `logs`, in the same row order. Labels play no
    /// part. Columns: `text` String, `scorer` String ([`BaselineScorer::scorer_kind`]), `ratio` Float32
    /// (never null), `abstained` Boolean (always `false`), `no_features` Boolean.
    pub fn score(&self, logs: &LogsFrame) -> Result<DataFrame, L2dError> {
        let text = logs.frame().column(LogsFrame::TEXT).expect(CHECKED).clone();
        self.scores(text)
    }

    /// The scores frame of `texts`, in the same order; see [`BaselineScorer::score`].
    pub fn score_texts(&self, texts: &[&str]) -> Result<DataFrame, L2dError> {
        self.scores(Column::new(SCORES_TEXT.into(), texts))
    }

    fn scores(&self, text: Column) -> Result<DataFrame, L2dError> {
        let failed = |error: &dyn std::fmt::Display| L2dError::Runtime {
            detail: format!("building the scores frame failed: {error}"),
        };
        let texts = text.str().map_err(|error| failed(&error))?;
        let rows = texts.len();
        let mut ratios = Vec::with_capacity(rows);
        let mut no_features = Vec::with_capacity(rows);
        for (row, text) in texts.iter().enumerate() {
            let text = text.ok_or_else(|| L2dError::InvalidInput {
                detail: format!("row {row} has no text to score"),
            })?;
            let (ratio, empty) = self.score_one(text);
            ratios.push(ratio);
            no_features.push(empty);
        }
        DataFrame::new(vec![
            text.with_name(SCORES_TEXT.into()),
            Column::new(SCORES_SCORER.into(), vec![self.scorer_kind(); rows]),
            Column::new(SCORES_RATIO.into(), ratios),
            Column::new(SCORES_ABSTAINED.into(), vec![false; rows]),
            Column::new(SCORES_NO_FEATURES.into(), no_features),
        ])
        .map_err(|error| failed(&error))
    }
}
