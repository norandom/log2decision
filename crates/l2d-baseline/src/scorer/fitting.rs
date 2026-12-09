//! The fit of a scorer: the limits it refuses under, the error it returns (`FitError`)
//! and what each case is as an error of `l2d-core`, the labelled rows it reads, the
//! memory estimate it is checked against before anything is allocated (`FitEstimate`),
//! and the methods `fit`, `fit_with` and `fit_redacted_with` of `BaselineScorer`.

use l2d_core::polars::prelude::Column;
use l2d_core::{InputSummary, L2dError, Label, LogsFrame, MemoryBudget, MemorySettings};

use crate::hashing::CharHasher;
use crate::logreg::{LogReg, LogRegError, SparseMatrix};
use crate::redact::RedactionRules;

use super::provenance::FittedTexts;
use super::revision::revision_of;
use super::{
    BaselineFitReport, BaselineScorer, BaselineSettings, FittingInput, TEXT_HASH_BYTES, text_hash,
};

/// Fewest labelled rows a fit accepts (requirement 2.3).
pub const MIN_LABELLED: u64 = 10;
/// Fewest rows of each label a fit accepts (requirement 2.3).
pub const MIN_PER_LABEL: u64 = 5;

/// Most labelled rows hashed for the memory estimate of a fit.
pub const ESTIMATE_SAMPLE_ROWS: usize = 1_024;

const ENTRY_BYTES: u64 = 12;
const SOLVER_VECTORS: u64 = 48;
const SOLVER_ROW_VECTORS: u64 = 6;
pub(super) const HASHING_BYTES_PER_NGRAM: u64 = 40;
const ESTIMATE_MARGIN: f64 = 1.25;
const OPERATION: &str = "fitting the baseline scorer";

pub(super) const CHECKED: &str = "the logs frame was checked on construction";

/// Why a fit did not produce a scorer.
#[derive(Debug, Clone, PartialEq, thiserror::Error)]
pub enum FitError {
    /// Requirement 2.3: too few labelled logs, with the counts of distinct texts found.
    #[error(
        "fitting the baseline scorer needs at least {MIN_LABELLED} labelled logs and at least \
         {MIN_PER_LABEL} of each label; found {} labelled ({good} good, {bad} bad)",
        .good + .bad
    )]
    TooFewLabels { good: u64, bad: u64 },
    /// A setting is outside its range.
    #[error("unusable baseline settings: {detail}")]
    InvalidSettings { detail: String },
    /// The memory limit does not allow the fit (requirement 12.5), or the free memory
    /// could not be read. Carries the refusal of the memory budget unchanged.
    #[error("{0}")]
    Memory(L2dError),
    /// The solver or the feature matrix failed.
    #[error("the baseline fit failed: {0}")]
    Solver(LogRegError),
}

impl From<FitError> for L2dError {
    fn from(error: FitError) -> Self {
        match error {
            FitError::TooFewLabels { .. } => L2dError::Refused {
                reason: error.to_string(),
            },
            FitError::InvalidSettings { .. } => L2dError::InvalidInput {
                detail: error.to_string(),
            },
            FitError::Memory(inner) => inner,
            FitError::Solver(_) => L2dError::Runtime {
                detail: error.to_string(),
            },
        }
    }
}

/// The labelled rows of a logs frame in frame order: the text, and whether it is bad.
fn labelled_rows(logs: &LogsFrame) -> impl Iterator<Item = (&str, bool)> + '_ {
    let frame = logs.frame();
    let texts = frame
        .column(LogsFrame::TEXT)
        .and_then(Column::str)
        .expect(CHECKED);
    let labels = frame
        .column(LogsFrame::LABEL)
        .and_then(Column::str)
        .expect(CHECKED);
    texts.iter().zip(labels.iter()).filter_map(|(text, label)| {
        match label.and_then(Label::from_name).expect(CHECKED) {
            Label::Good => Some((text.expect(CHECKED), false)),
            Label::Bad => Some((text.expect(CHECKED), true)),
            Label::Unknown => None,
        }
    })
}

/// Most entries a text of `bytes` bytes can have: its number of n-grams, and never more
/// than the dimension.
fn entry_bound(bytes: usize, ngram_max: u8, dimension: u32) -> u64 {
    let mut grams: u64 = 0;
    for n in 1..=usize::from(ngram_max) {
        if bytes < n {
            break;
        }
        grams += (bytes - n + 1) as u64;
    }
    grams.min(u64::from(dimension))
}

/// The memory estimate of a fit (see the module documentation).
#[derive(Debug, Clone, Copy)]
struct FitEstimate {
    /// Entries the feature matrix gets room for.
    entries: u64,
    /// Bytes checked against the memory budget.
    bytes: u64,
    longest_text: u64,
}

impl FitEstimate {
    fn bytes_for(entries: u64, rows: u64, hasher: &CharHasher, longest_text: u64) -> u64 {
        let matrix = entries
            .saturating_mul(ENTRY_BYTES)
            .saturating_add((rows + 1) * 8);
        let solver = SOLVER_VECTORS
            .saturating_mul(u64::from(hasher.dimension()) + 1)
            .saturating_mul(8)
            .saturating_add(SOLVER_ROW_VECTORS.saturating_mul(rows).saturating_mul(8));
        let hashing = longest_text
            .saturating_mul(u64::from(hasher.settings().ngram_max))
            .saturating_mul(HASHING_BYTES_PER_NGRAM);
        matrix
            .saturating_add(rows)
            .saturating_add(solver)
            .saturating_add(hashing)
            .saturating_add(rows.saturating_mul(TEXT_HASH_BYTES as u64))
    }

    /// Estimates the fit of the `rows` labelled rows of `logs` from a sample of them,
    /// hashed after `rules`.
    fn sample(logs: &LogsFrame, hasher: &CharHasher, rules: &RedactionRules, rows: usize) -> Self {
        let settings = hasher.settings();
        let sample = rows.min(ESTIMATE_SAMPLE_ROWS);
        let mut text_bytes: u64 = 0;
        let mut longest_text: u64 = 0;
        let mut bound: u64 = 0;
        let mut sample_bytes: u64 = 0;
        let mut sample_entries: u64 = 0;
        let mut taken = 0;
        for (index, (text, _)) in labelled_rows(logs).enumerate() {
            let bytes = text.len() as u64;
            text_bytes += bytes;
            longest_text = longest_text.max(bytes);
            bound = bound.saturating_add(entry_bound(
                text.len(),
                settings.ngram_max,
                hasher.dimension(),
            ));
            // Sample row `taken` is the labelled row `taken * rows / sample`.
            if taken < sample && index == taken * rows / sample {
                sample_entries += hasher.row_redacted(text, rules).len() as u64;
                sample_bytes += bytes;
                taken += 1;
            }
        }
        let entries = if sample == rows {
            sample_entries
        } else if sample_bytes == 0 {
            bound
        } else {
            let per_byte = sample_entries as f64 / sample_bytes as f64;
            ((per_byte * text_bytes as f64 * ESTIMATE_MARGIN).ceil() as u64).min(bound)
        };
        Self {
            entries,
            bytes: Self::bytes_for(entries, rows as u64, hasher, longest_text),
            longest_text,
        }
    }

    /// The estimate after the matrix has to grow to `entries`: the new size, plus the
    /// old entries, which exist a second time while they are moved.
    fn regrown(&self, entries: u64, rows: u64, hasher: &CharHasher) -> Self {
        Self {
            entries,
            bytes: Self::bytes_for(entries, rows, hasher, self.longest_text)
                .saturating_add(self.entries.saturating_mul(ENTRY_BYTES)),
            longest_text: self.longest_text,
        }
    }
}

impl BaselineScorer {
    /// Fits a scorer under a memory budget observed now with the default settings (half
    /// of the free physical memory). See [`BaselineScorer::fit_with`].
    ///
    /// This is a numerical primitive: standalone expensive callers must hold a
    /// `l2d_core::resource::ResourceGuard` for their operation. CLI baseline fitting,
    /// mark-set fitting and fold evaluation acquire admission at their operation
    /// entry; fold workers share that operation and do not acquire independent gates.
    pub fn fit(
        logs: &LogsFrame,
        inputs: &[InputSummary],
        settings: &BaselineSettings,
    ) -> Result<Self, FitError> {
        let budget = MemoryBudget::observe(&MemorySettings::default()).map_err(FitError::Memory)?;
        Self::fit_with(logs, inputs, settings, &budget)
    }

    /// Fits a scorer on the rows of `logs` labelled good or bad, in frame order; rows
    /// labelled unknown are ignored. `inputs` are the summaries of the sources `logs`
    /// was read from; their content hashes are kept with the scorer.
    ///
    /// The fit is refused before the feature matrix is allocated when its estimated
    /// memory exceeds what `budget` leaves. See the module documentation for the
    /// refusal rule, determinism and the memory estimate.
    /// Operation admission is caller-owned, as documented on [`BaselineScorer::fit`].
    pub fn fit_with(
        logs: &LogsFrame,
        inputs: &[InputSummary],
        settings: &BaselineSettings,
        budget: &MemoryBudget,
    ) -> Result<Self, FitError> {
        Self::fit_redacted_with(logs, inputs, settings, &RedactionRules::none(), budget)
    }

    /// Fits a scorer as [`BaselineScorer::fit_with`] does, with `rules` applied to every
    /// text before it is hashed (requirement 16.6, task 1.23). The scorer keeps the rules
    /// and applies them first to every text it scores (16.7); they are part of its
    /// revision and saved with it. The rows stay the texts of `logs` as they were read:
    /// texts that are equal after redaction are fitted as rows of their own, and the
    /// hashes of the fitted texts are those of the texts as read. With no rules this is
    /// [`BaselineScorer::fit_with`], bit for bit and with the same revision.
    ///
    /// The memory estimate adds the rules ([`RedactionRules::held_bytes`]) and, with
    /// rules, both replacement buffers (including growth capacity). The longest text
    /// is bounded without applying any rule, before allocating or hashing a row.
    pub fn fit_redacted_with(
        logs: &LogsFrame,
        inputs: &[InputSummary],
        settings: &BaselineSettings,
        rules: &RedactionRules,
        budget: &MemoryBudget,
    ) -> Result<Self, FitError> {
        let hasher = settings
            .hasher()
            .map_err(|detail| FitError::InvalidSettings { detail })?;

        let bad = labelled_rows(logs).filter(|(_, bad)| *bad).count() as u64;
        let good = labelled_rows(logs).count() as u64 - bad;
        if good + bad < MIN_LABELLED || good < MIN_PER_LABEL || bad < MIN_PER_LABEL {
            return Err(FitError::TooFewLabels { good, bad });
        }
        let rows = (good + bad) as usize;

        // Before a row is hashed: what the fit needs whatever its rows hash to (hashing
        // the longest text, the solver's vectors, the per-row vectors, the hashes of
        // the texts). A fit that cannot have even that is refused here, with nothing
        // allocated (requirement 12.5). The sample below hashes one row at a time, so
        // it stays within the hashing term that was just asked for.
        // Bound every intermediate without running replacements. Applying rules just
        // to measure their output could allocate gigabytes before this first check.
        // Three copies cover the previous buffer and the growing replacement (2x).
        let longest_text = labelled_rows(logs)
            .map(|(text, _)| {
                if rules.is_empty() {
                    text.len() as u64
                } else {
                    rules.redacted_bound(text.len() as u64)
                }
            })
            .max()
            .unwrap_or(0);
        let beside = if rules.is_empty() {
            0
        } else {
            rules
                .held_bytes()
                .saturating_add(longest_text.saturating_mul(3))
        };
        budget
            .require_whole(
                FitEstimate::bytes_for(0, rows as u64, &hasher, longest_text)
                    .saturating_add(beside),
                OPERATION,
            )
            .map_err(FitError::Memory)?;

        let mut estimate = FitEstimate::sample(logs, &hasher, rules, rows);
        estimate.longest_text = estimate.longest_text.max(longest_text);
        estimate.bytes =
            FitEstimate::bytes_for(estimate.entries, rows as u64, &hasher, longest_text)
                .saturating_add(beside);
        budget
            .require_whole(estimate.bytes, OPERATION)
            .map_err(FitError::Memory)?;

        let mut matrix =
            SparseMatrix::with_capacity(hasher.dimension(), rows, estimate.entries as usize);
        let mut labels = Vec::with_capacity(rows);
        let mut text_hashes = Vec::with_capacity(rows);
        let mut no_feature_rows = 0;
        for (index, (text, bad)) in labelled_rows(logs).enumerate() {
            // The hash is of the text as read; the row is of the text after the rules.
            text_hashes.push(text_hash(text));
            let row = hasher.row_redacted(text, rules);
            if (matrix.stored() + row.len()) as u64 > estimate.entries {
                // The sample was not typical. Count the rest exactly and ask again.
                let rest: usize = labelled_rows(logs)
                    .skip(index + 1)
                    .map(|(text, _)| hasher.row_redacted(text, rules).len())
                    .sum();
                let needed = (matrix.stored() + row.len() + rest) as u64;
                let mut regrown = estimate.regrown(needed, rows as u64, &hasher);
                regrown.bytes = regrown.bytes.saturating_add(beside);
                budget
                    .require_whole(regrown.bytes, OPERATION)
                    .map_err(FitError::Memory)?;
                matrix.reserve_entries(row.len() + rest);
                estimate = regrown;
            }
            no_feature_rows += u64::from(row.is_empty());
            matrix
                .push_row(row.indices(), row.values())
                .map_err(FitError::Solver)?;
            labels.push(bad);
        }

        let stored_entries = matrix.stored() as u64;
        let (model, fit) =
            LogReg::fit_matrix(&matrix, &labels, &settings.logreg()).map_err(FitError::Solver)?;
        drop(matrix);

        let report = BaselineFitReport {
            termination: fit.termination,
            iterations: fit.iterations,
            objective: fit.objective,
            gradient_norm: fit.gradient_norm,
            rows: good + bad,
            good,
            bad,
            unknown_ignored: logs.len() as u64 - good - bad,
            no_feature_rows,
            stored_entries,
            estimated_bytes: estimate.bytes,
        };
        let revision = revision_of(settings, model.weights(), model.bias(), rules, None);
        Ok(Self {
            settings: *settings,
            hasher,
            model,
            revision,
            report,
            fitting_inputs: inputs.iter().map(FittingInput::from).collect(),
            fitted_texts: Some(FittedTexts::from_hashes(text_hashes, true)),
            rules: rules.clone(),
            origin: None,
        })
    }
}
