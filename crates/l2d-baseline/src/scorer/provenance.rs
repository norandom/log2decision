//! What says what a scorer was fitted on: the report of the fit (`BaselineFitReport`),
//! the inputs it was fitted on (`FittingInput`), the hash of a text (`text_hash`) and
//! of all of them (`FittedTexts`), and the methods of `BaselineScorer` that give them
//! with its kind, rules, mark sets, settings and revision.

use l2d_core::InputSummary;
use l2d_core::input::content_sha256;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::logreg::Termination;
use crate::markscore::MarkSetOrigin;
use crate::redact::RedactionRules;

use super::directory::FittedTextsFile;
use super::revision::revision_of;
use super::{
    BaselineScorer, BaselineSettings, FITTED_TEXTS_FILE, MARK_SET_SCORER_KIND, SCORER_KIND,
    TEXT_HASH_BYTES, TEXT_HASH_NAME,
};

/// How the fit of a scorer went. Saved with the scorer.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BaselineFitReport {
    /// Why the solver stopped. [`Termination::Converged`] also covers a stop because the
    /// objective no longer changed; compare `gradient_norm` with the tolerance when the
    /// gradient criterion matters ([`BaselineScorer::gradient_converged`]).
    pub termination: Termination,
    /// Solver iterations performed.
    pub iterations: u64,
    /// Value of the objective at the fitted model.
    pub objective: f64,
    /// Gradient norm of the objective at the fitted model.
    pub gradient_norm: f64,
    /// Labelled rows (distinct texts) fitted: `good + bad`.
    pub rows: u64,
    /// Rows labelled good.
    pub good: u64,
    /// Rows labelled bad.
    pub bad: u64,
    /// Rows labelled unknown, which were ignored.
    pub unknown_ignored: u64,
    /// Fitted rows whose text has no features (see the module documentation).
    pub no_feature_rows: u64,
    /// Entries of the feature matrix.
    pub stored_entries: u64,
    /// The memory estimate the fit was checked against, in bytes.
    pub estimated_bytes: u64,
}

/// One input a scorer was fitted on. Calibration refuses an input whose content hash is
/// among a scorer's fitting inputs (requirement 11.1).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FittingInput {
    /// Where the input was read from. Information only; never opened.
    pub source_path: String,
    /// SHA-256 of the input's bytes, as in [`InputSummary::content_sha256`].
    pub content_sha256: String,
    /// Records read from the input.
    pub records: u64,
    /// Distinct texts of the input.
    pub distinct_texts: u64,
}

impl From<&InputSummary> for FittingInput {
    fn from(summary: &InputSummary) -> Self {
        Self {
            source_path: summary.source_path.to_string_lossy().into_owned(),
            content_sha256: summary.content_sha256.clone(),
            records: summary.records,
            distinct_texts: summary.distinct_texts,
        }
    }
}

/// The hash of a text for the held-out check per log: the first [`TEXT_HASH_BYTES`]
/// bytes of the SHA-256 of its bytes (see "Fitted texts" in the module documentation).
pub fn text_hash(text: &str) -> [u8; TEXT_HASH_BYTES] {
    let digest = Sha256::digest(text.as_bytes());
    let mut hash = [0_u8; TEXT_HASH_BYTES];
    hash.copy_from_slice(&digest[..TEXT_HASH_BYTES]);
    hash
}

/// The hashes of the texts a scorer was fitted on: [`TEXT_HASH_BYTES`] bytes each, end
/// to end, sorted ascending, each once. This is also the content of
/// [`FITTED_TEXTS_FILE`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct FittedTexts {
    pub(super) bytes: Vec<u8>,
    /// Whether the hashes cover every fitting input the scorer names. `false` after
    /// hashes were merged into a directory whose earlier fitting inputs came without
    /// hashes (module documentation, "Fitted texts").
    pub(super) complete: bool,
}

impl FittedTexts {
    pub(super) fn from_hashes(mut hashes: Vec<[u8; TEXT_HASH_BYTES]>, complete: bool) -> Self {
        hashes.sort_unstable();
        hashes.dedup();
        Self {
            bytes: hashes.into_flattened(),
            complete,
        }
    }

    /// The hashes of a file, or what is wrong with it.
    pub(super) fn from_file_bytes(bytes: Vec<u8>, complete: bool) -> Result<Self, String> {
        let (hashes, rest) = bytes.as_chunks::<TEXT_HASH_BYTES>();
        if !rest.is_empty() {
            return Err(format!(
                "its {} bytes are not a whole number of {TEXT_HASH_BYTES}-byte hashes",
                bytes.len()
            ));
        }
        if !hashes.windows(2).all(|pair| pair[0] < pair[1]) {
            return Err("its hashes are not sorted, or one occurs twice".into());
        }
        Ok(Self { bytes, complete })
    }

    fn hashes(&self) -> &[[u8; TEXT_HASH_BYTES]] {
        self.bytes.as_chunks::<TEXT_HASH_BYTES>().0
    }

    pub(super) fn len(&self) -> u64 {
        self.hashes().len() as u64
    }

    fn contains(&self, hash: &[u8; TEXT_HASH_BYTES]) -> bool {
        self.hashes().binary_search(hash).is_ok()
    }

    pub(super) fn union(&self, other: &Self) -> Self {
        let mut hashes = self.hashes().to_vec();
        hashes.extend_from_slice(other.hashes());
        Self::from_hashes(hashes, self.complete && other.complete)
    }

    pub(super) fn file(&self) -> FittedTextsFile {
        FittedTextsFile {
            file: FITTED_TEXTS_FILE.into(),
            hash: TEXT_HASH_NAME.into(),
            count: self.len(),
            sha256: content_sha256(&self.bytes),
            complete: self.complete,
        }
    }
}

impl BaselineScorer {
    /// The scorer as a score fitted from the mark sets of `origin` (task 1.23): the
    /// origin is kept, saved and part of the revision, which is computed again.
    pub(crate) fn with_origin(mut self, origin: MarkSetOrigin) -> Self {
        self.revision = revision_of(
            &self.settings,
            self.model.weights(),
            self.model.bias(),
            &self.rules,
            Some(&origin),
        );
        self.origin = Some(Box::new(origin));
        self
    }

    /// Which scorer this is, as the scores frame names it (requirement 6.6):
    /// [`MARK_SET_SCORER_KIND`] for a score fitted from a mark set, else [`SCORER_KIND`].
    /// The kind in `baseline.json` stays [`SCORER_KIND`]: the model is the baseline's.
    pub fn scorer_kind(&self) -> &'static str {
        if self.origin.is_some() {
            MARK_SET_SCORER_KIND
        } else {
            SCORER_KIND
        }
    }

    /// The redaction rules the scorer applies to every text before it hashes it, at
    /// fitting and at scoring (requirement 16.7); none for a plain scorer.
    pub fn rules(&self) -> &RedactionRules {
        &self.rules
    }

    /// The mark sets the score was fitted from, with what the fit took of the logs;
    /// `None` for a scorer fitted on a labelled dataset (requirement 6.6: the scorer is
    /// then "a score fitted from a mark set").
    pub fn mark_set_origin(&self) -> Option<&MarkSetOrigin> {
        self.origin.as_deref()
    }

    /// The settings the scorer was fitted with.
    pub fn settings(&self) -> &BaselineSettings {
        &self.settings
    }

    /// The revision: 40 hexadecimal characters (see the module documentation).
    pub fn revision(&self) -> &str {
        &self.revision
    }

    /// How the fit went.
    pub fn fit_report(&self) -> &BaselineFitReport {
        &self.report
    }

    /// Whether the fit met the gradient criterion: the gradient norm at the fitted model
    /// is not above the tolerance of the settings. `false` for a fit that stopped at the
    /// iteration cap, in the line search, or because the objective no longer changed
    /// before the gradient was that small.
    pub fn gradient_converged(&self) -> bool {
        self.report.gradient_norm <= self.settings.tolerance
    }

    /// The inputs the scorer was fitted on.
    pub fn fitting_inputs(&self) -> &[FittingInput] {
        &self.fitting_inputs
    }

    /// Whether the scorer names at least one fitting input. A scorer fitted without
    /// input summaries has unknown provenance: [`BaselineScorer::was_fitted_on`] is then
    /// `false` for every input, which says nothing about what it was fitted on.
    pub fn has_known_fitting_inputs(&self) -> bool {
        !self.fitting_inputs.is_empty()
    }

    /// Whether an input with this content SHA-256 is among the fitting inputs
    /// (requirement 11.1). The comparison ignores the case of the hexadecimal digits.
    pub fn was_fitted_on(&self, content_sha256: &str) -> bool {
        self.fitting_inputs
            .iter()
            .any(|input| input.content_sha256.eq_ignore_ascii_case(content_sha256))
    }

    /// Whether the scorer knows the texts it was fitted on (module documentation,
    /// "Fitted texts"). `false` for a scorer saved before task 1.11: for it only the
    /// whole-input check of [`BaselineScorer::was_fitted_on`] exists.
    pub fn has_fitted_text_hashes(&self) -> bool {
        self.fitted_texts.is_some()
    }

    /// How many distinct texts the scorer knows it was fitted on; `None` when it does
    /// not know them.
    pub fn fitted_text_hashes(&self) -> Option<u64> {
        self.fitted_texts.as_ref().map(FittedTexts::len)
    }

    /// Whether the hashes cover every fitting input the scorer names: `Some(false)`
    /// after hashes were merged into a saved scorer whose earlier fitting inputs came
    /// without them, so that [`BaselineScorer::was_fitted_on_text`] can say yes for a
    /// text but its no is not a proof; `None` when the scorer has no hashes.
    pub fn fitted_text_hashes_complete(&self) -> Option<bool> {
        self.fitted_texts.as_ref().map(|texts| texts.complete)
    }

    /// Whether the scorer was fitted on a log with exactly this text (requirement
    /// 11.1, per log); `None` when the scorer does not know the texts it was fitted on.
    pub fn was_fitted_on_text(&self, text: &str) -> Option<bool> {
        self.fitted_texts
            .as_ref()
            .map(|texts| texts.contains(&text_hash(text)))
    }

    /// The memory the scorer keeps for as long as it lives, fitted or loaded, in bytes
    /// (requirement 12.9): the weights (8 bytes per column), the hashes of the fitted
    /// texts ([`TEXT_HASH_BYTES`] each), and the description of its fitting inputs.
    pub fn held_bytes(&self) -> u64 {
        let inputs: usize = self
            .fitting_inputs
            .iter()
            .map(|input| {
                size_of::<FittingInput>() + input.source_path.len() + input.content_sha256.len()
            })
            .sum();
        let texts = self
            .fitted_texts
            .as_ref()
            .map_or(0, |texts| texts.bytes.capacity());
        (size_of::<Self>()
            + size_of_val(self.model.weights())
            + texts
            + inputs
            + self.revision.len()) as u64
            + self.rules.held_bytes()
            + self.origin.as_ref().map_or(0, |origin| origin.held_bytes())
    }
}
