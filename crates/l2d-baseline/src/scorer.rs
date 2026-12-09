//! The baseline scorer: a bad/good ratio from character n-grams, without an encoder.
//!
//! # Model
//!
//! A text is hashed into a sparse feature row ([`crate::hashing`]) and scored by an
//! L2-penalized logistic regression ([`crate::logreg`]). The **ratio** of a text is the
//! logistic function of `row . weights + bias`: a value in `0.0..=1.0`, where higher means
//! more likely bad (requirement 2.2). The baseline never abstains.
//!
//! ## Texts without features
//!
//! A text can hash to an empty row: an empty text, a text whose n-gram signs all cancel,
//! and above all a text without payload when the routing mode is
//! [`RoutingMode::Strip`] (any text without `?` and line feed, for example an ordinary
//! log line). Its ratio is defined as the logistic function of the bias alone. The bias
//! is not penalized, so this is the model's answer to "nothing is known about the text":
//! a constant near the share of bad logs the fit saw, the same for every such text. The
//! value says nothing about the text itself. In a ranking all such texts tie at that
//! constant, above every text the model considers less suspicious than its prior and
//! below every text it considers more suspicious. The scores frame therefore carries the
//! column `no_features`, so a consumer can tell these rows apart; the fit report counts
//! them among the fitted rows ([`BaselineFitReport::no_feature_rows`]). When every fitted
//! row is without features the model is the bias alone and ranks nothing.
//!
//! # Fitting
//!
//! [`BaselineScorer::fit_with`] takes the logs frame and fits on its rows labelled `good`
//! or `bad`, in frame order; rows labelled `unknown` are ignored. The frame holds one row
//! per distinct text, so the counts below are counts of distinct labelled texts.
//!
//! - **Refusal** (requirement 2.3): fewer than 10 labelled rows, or fewer than 5 of either
//!   label, is [`FitError::TooFewLabels`] with the counts found.
//! - **Determinism** (requirement 2.4): equal frames (same rows in the same order) with
//!   equal settings give bit-equal weights, hence equal ratios and the same revision, in
//!   every run and process of one build on one machine. Row order is part of the input.
//! - **Termination**: a fit that stops at the iteration cap is not an error. How the fit
//!   ended, the iterations used and the gradient norm are kept in the
//!   [`BaselineFitReport`], which is saved with the scorer.
//!   [`BaselineScorer::gradient_converged`] says whether the gradient criterion was met.
//!
//! ## Memory
//!
//! Fitting needs all rows at once (requirement 12.5). Before the feature matrix is
//! built, its size is estimated and checked with
//! [`MemoryBudget::require_whole`]; a fit whose estimate exceeds what the limit leaves is
//! refused with the estimate and the limit, and nothing is allocated. The estimate is
//!
//! ```text
//! entries * 12 + (rows + 1) * 8          feature matrix (u32 index + f64 value per entry)
//! + rows                                 labels
//! + 48 * (dimension + 1) * 8             weights and the solver's vectors (L-BFGS history
//!                                        of ten pairs, line search, kept evaluations)
//! + 6 * rows * 8                         per-row vectors of the solver
//! + longest_text_bytes * ngram_max * 40  hashing one text
//! + rows * 16                            the hashes of the fitted texts (below)
//! ```
//!
//! `entries` comes from hashing a sample of up to [`ESTIMATE_SAMPLE_ROWS`] labelled rows
//! spread evenly over the frame: stored entries per text byte in the sample, times the
//! text bytes of all labelled rows, times 1.25, and never more than the number of n-grams
//! the texts can have. With at most that many labelled rows the sample is every row and
//! the count is exact. The matrix is allocated once with exactly the estimated room. If
//! the rows turn out to need more (a sample that is not typical of the frame), the rest
//! is counted exactly and the budget is asked again before the matrix grows.
//!
//! Hashing a row takes memory too, and the sample hashes rows. So the budget is asked
//! twice before the matrix exists: first, before any row is hashed, for every term but
//! the entries (with the longest labelled text, found by a scan that allocates
//! nothing); then for the whole estimate. A fit whose longest text alone cannot be
//! hashed within the limit is refused by the first question, with nothing allocated;
//! the sample hashes one row at a time and so stays within the hashing term.
//! `tests/scorer_memory.rs` counts the heap of such a refusal (a few hundred bytes for
//! a text of 2 MiB, where the sample used to take 64 MiB first).
//!
//! A load takes the files once: the weights are read in pieces of 64 KiB straight into
//! their final form and the revision is hashed over the pieces as they pass, so the
//! weights are never in memory twice ([`BaselineScorer::load_bytes`]; the same test
//! file holds the heap of a load to that figure). Saving and the revision of a fit go
//! over the weights in the same pieces.
//!
//! Measured on HTTP CSIC 2010 (25,608 rows, release build): keep is estimated at
//! 161.6 MiB, the heap grows by 154.0 MiB at its peak and the working set of the process
//! by 128 MiB; isolate is estimated at 193.6 MiB against 179.5 MiB of heap and 152 MiB
//! of working set. `tests/scorer_csic/measurements.rs` asserts on every run that the heap a fit
//! takes stays within its estimate.
//!
//! # Saved form
//!
//! [`BaselineScorer::save`] writes `models/baselines/<name>-<rev12>/` with three files
//! (two for a scorer that does not know the texts it was fitted on, see below):
//!
//! - `weights.bin`: the weights as IEEE 754 doubles, little-endian, 8 bytes each, in
//!   column order; `dimension * 8` bytes, where the dimension is
//!   [`CharHasher::dimension`] (`buckets`, or `2 * buckets` with
//!   [`RoutingMode::Isolate`]).
//! - `fitted-texts.bin`: one hash per distinct text the scorer was fitted on, 16 bytes
//!   each, sorted ascending as byte strings, each once (see "Fitted texts").
//! - `baseline.json`: format number, kind, revision, tool version, the settings, the
//!   dimension and the bias, the fit report, the fitting inputs (source path, content
//!   SHA-256, record and distinct-text counts), and under `fitted_texts` the name of
//!   the hash file, the hash rule, the number of hashes and the SHA-256 of the file.
//!   Every floating-point number is written
//!   as `{"value": 1.0, "bits": "3ff0000000000000"}`; `bits` is the exact bit pattern in
//!   hexadecimal and is what is read back, `value` is for the reader.
//!
//! - For a scorer with redaction rules or fitted from a mark set (task 1.23,
//!   [`crate::markscore`]), `baseline.json` has format 3 and two more entries:
//!   `redactions` (the rules in order, their `RedactionRules::content_sha256` and the
//!   number of pattern rules) and, for a score fitted from a mark set, `mark_set` (its
//!   name and label, the number of de-selected logs, what it was fitted against, the
//!   counts of the fit, and the name and SHA-256 of each copy). The copies are
//!   `mark-set.json` and, when the score was fitted against a mark set of the other
//!   label, `other-mark-set.json`: the mark-set files as `MarkSet::save` writes them,
//!   with the de-selections and the rules. A load checks every SHA-256, that the mark
//!   set carries the rules of `redactions`, and the revision with them; a reader of
//!   format 2 refuses format 3 instead of scoring without the rules.
//!
//! The directory is written under a temporary name beside its final place and renamed
//! when complete, so a scorer directory is either complete or absent.
//!
//! Saving a scorer whose directory already exists with the same revision does not write
//! the model again. The fitting inputs are not part of the revision, so they can differ
//! (another file with the same distinct labelled texts in the same order gives the same
//! model). The stored inputs then become the union of the stored ones and the new
//! ones, stored first, deduplicated by content hash, and `baseline.json` is replaced
//! through a temporary file in the same directory. The stored fit report is kept. A
//! saved scorer therefore always names every input any saved copy of it was fitted on
//! (requirement 11.1).
//!
//! ## Fitted texts
//!
//! The whole-input hashes above tell an identical file apart and nothing else: the same
//! logs reordered, re-exported or cut into a subset have other bytes. So a fit also
//! keeps a hash of every text it was fitted on (the rows labelled good or bad; rows
//! labelled unknown are not fitted on), and calibration leaves out every calibration
//! log whose text is among them (requirement 11.1, owner decision of 2026-11-12,
//! task 1.11). The hash of a text is the first 16 bytes of the SHA-256 of its bytes
//! ([`text_hash`], rule name `sha256-128`); a text is compared as its bytes, nothing is
//! trimmed or folded. Two different texts share a hash with a probability of about
//! `n^2 / 2^129` for `n` texts, which no dataset reaches; the effect would be one
//! calibration log left out without need.
//!
//! The hashes are not part of the revision, like the fitting inputs: they describe
//! what the model was fitted on, not the model. The revision of a model is the same
//! with and without them, so calibrations made for a scorer stay valid when it gains
//! its hashes. `baseline.json` carries the SHA-256 of `fitted-texts.bin`, and a load
//! refuses a hash file that does not match it, has another length than its count, or
//! is not sorted; `baseline.json` itself is not covered by the revision, as before.
//!
//! **Format numbers.** Format 1 (tasks 1.7 to 1.10) has no `fitted_texts` entry and no
//! hash file. Format 2 (task 1.11 on) is format 1 plus the optional entry. Both load;
//! a scorer of format 1 has [`BaselineScorer::has_fitted_text_hashes`] false and
//! [`BaselineScorer::was_fitted_on_text`] `None`, and calibration falls back to the
//! whole-input check for it. A plain scorer is written as format 2, one with redaction
//! rules or marks as format 3 (format 2 plus `redactions` and `mark_set`, see "Saved
//! form"); all three load. A scorer without
//! hashes that is saved again stays without them (format 2 without the entry).
//!
//! On a save over a directory of the same revision the hashes are merged like the
//! fitting inputs: a directory without hashes gains those of the scorer being saved
//! (equal revisions mean bit-equal weights from equal settings, which this module
//! already takes to mean the same fit), and two sets become their union. The hash file
//! is replaced first and `baseline.json` second, each through a temporary file; when
//! the process dies between the two after a union changed an existing hash file, the
//! directory no longer loads (the file does not match the stated SHA-256) and the
//! scorer has to be fitted again. A scorer without hashes saved over a directory that
//! has them changes nothing, unless it names a fitting input the directory did not
//! have.
//!
//! **Complete and incomplete sets.** The entry carries `complete`. A set is complete
//! while it covers every fitting input the scorer names, and a fit's own set always
//! is. It becomes incomplete, for good, when hashes join fitting inputs that were saved
//! without hashes: a directory of format 1 gains the hashes of a new fit, but the
//! texts of its earlier inputs are not known, unless the new fit was fitted on every
//! one of those inputs (the same content hash means the same texts) and the directory
//! names at least one. The same holds the other way round, when a scorer without
//! hashes adds a fitting input to a directory that has them, and a union is complete
//! only when both sets are. [`BaselineScorer::fitted_text_hashes_complete`] says
//! which; for an incomplete set [`BaselineScorer::was_fitted_on_text`] still finds the
//! texts it has, but its no is not a proof, and calibration reports the check per log
//! as partial. Saving the refitted scorer under a new name gives a complete set.
//!
//! **What the check per log does and does not catch.** The text is hashed as the
//! adapter read it, before any routing rule and before any redaction rule, so the hash
//! is the same under keep, strip and isolate, and with or without rules. A text that differs in one byte (a trailing space, another case,
//! another encoding of the same request) is another text, by design. Under strip a
//! calibration log with the same payload on another path is not left out, although the
//! model sees the two alike. A text that occurred with both labels is unlabelled, is
//! not fitted on and is not hashed.
//!
//! A loaded scorer keeps the hashes for as long as it lives, 16 bytes per fitted text
//! ([`BaselineScorer::held_bytes`]); a fit counts them in its estimate.
//!
//! ## Revision
//!
//! The revision is the first 40 hexadecimal characters of the SHA-256 of these bytes, in
//! this order (all integers and bit patterns little-endian):
//!
//! ```text
//! "l2d-baseline-scorer/1\n"     22 bytes
//! buckets                       u32
//! ngram_max                     u8
//! routing                       u8: 0 keep, 1 strip, 2 isolate
//! l2                            f64 bit pattern
//! max_iter                      u32
//! tolerance                     f64 bit pattern
//! dimension                     u64
//! weights                       dimension f64 bit patterns (the bytes of weights.bin)
//! bias                          f64 bit pattern
//! ```
//!
//! A scorer with redaction rules or fitted from a mark set (task 1.23) adds, after the
//! bias:
//!
//! ```text
//! "l2d-baseline-rules/1\n"      21 bytes
//! rules                         RedactionRules::content_sha256, 64 hexadecimal characters
//! marks                         u8: 0 none; 1, then the SHA-256 of mark-set.json (64
//!                               characters) and u8: 0 against the unmarked logs, or 1
//!                               and the SHA-256 of other-mark-set.json
//! ```
//!
//! A plain scorer adds nothing, so its revision is what it was before task 1.23. The
//! rules change what the model computes and the marks (with their de-selections) are
//! what it was fitted on, so the same weights with other rules or marks are another
//! revision; a directory of one revision therefore always holds the same rules and mark
//! sets, and saving over it only merges the fitting inputs and text hashes, as before.
//!
//! That is every setting that can change the model, and the model. The fit report and
//! the fitting inputs are not part of the revision. [`BaselineScorer::load`] computes the
//! revision again from the files and refuses a directory whose stored revision or
//! directory name does not match.
//!
//! # Untrusted data
//!
//! Log text is hashed as bytes only. The scorer name is the only caller-supplied part of
//! a path and is restricted to letters, digits, `.`, `_` and `-`. A stored source path
//! is information for the reader and is never opened. The file name under
//! `fitted_texts` must be `fitted-texts.bin`; any other name is refused and not opened.

// The blocks of `impl BaselineScorer` are in `fitting`, `provenance`, `scoring`, `saving`
// and `loading`, in the order they had in this file. rustdoc lists the methods of a type
// in the order of the `mod` lines, which rustfmt sorts inside a group: `saving` and
// `loading` stand apart, or `saving` would come before `scoring` and `loading` before `fitting`.
mod directory;
mod fitting;
mod provenance;
mod revision;
mod scoring;
mod settings;

mod saving;

mod loading;

use serde::{Deserialize, Serialize};

use crate::hashing::CharHasher;
use crate::logreg::LogReg;
use crate::markscore::MarkSetOrigin;
use crate::redact::RedactionRules;

pub use directory::{
    FITTED_TEXTS_FILE, LOAD_FIXED_BYTES, MANIFEST_FILE, MARK_SET_FILE, OTHER_MARK_SET_FILE,
    TEXT_HASH_BYTES, TEXT_HASH_NAME, WEIGHTS_FILE,
};
pub use fitting::{ESTIMATE_SAMPLE_ROWS, FitError, MIN_LABELLED, MIN_PER_LABEL};
pub use provenance::{BaselineFitReport, FittingInput, text_hash};
pub use saving::{MAX_NAME_BYTES, validate_name};
pub use scoring::{
    MARK_SET_SCORER_KIND, SCORER_KIND, SCORES_ABSTAINED, SCORES_NO_FEATURES, SCORES_RATIO,
    SCORES_SCORER, SCORES_TEXT,
};
pub use settings::{BaselineSettings, DEFAULT_MAX_ITER, DEFAULT_TOLERANCE};

use directory::{Exact, FittedTextsFile, MarkSetFile, RedactionsFile};
use provenance::FittedTexts;
use revision::REVISION_RULES_DOMAIN;

// Named by intra-doc links only.
#[cfg(doc)]
use crate::hashing::RoutingMode;
#[cfg(doc)]
use l2d_core::MemoryBudget;

/// A fitted baseline scorer.
#[derive(Debug, Clone, PartialEq)]
pub struct BaselineScorer {
    settings: BaselineSettings,
    hasher: CharHasher,
    model: LogReg,
    revision: String,
    report: BaselineFitReport,
    fitting_inputs: Vec<FittingInput>,
    /// `None` for a scorer saved before task 1.11 (module documentation, "Fitted
    /// texts").
    fitted_texts: Option<FittedTexts>,
    /// Applied to every text before it is hashed, at fitting and at scoring (task
    /// 1.23); none for a plain scorer.
    rules: RedactionRules,
    /// The mark sets a score was fitted from (task 1.23); `None` for a plain scorer.
    origin: Option<Box<MarkSetOrigin>>,
}

/// What a scorer with redaction rules or marks adds to its revision (module
/// documentation, "Revision"); `None` for a plain scorer, whose revision stays what it
/// was before task 1.23.
fn rules_revision_bytes(rules: &RedactionRules, origin: Option<&MarkSetOrigin>) -> Option<Vec<u8>> {
    if rules.is_empty() && origin.is_none() {
        return None;
    }
    let mut bytes = REVISION_RULES_DOMAIN.to_vec();
    bytes.extend_from_slice(rules.content_sha256().as_bytes());
    match origin {
        None => bytes.push(0),
        Some(origin) => {
            bytes.push(1);
            bytes.extend_from_slice(origin.marks_sha256().as_bytes());
            match origin.other_sha256() {
                None => bytes.push(0),
                Some(other) => {
                    bytes.push(1);
                    bytes.extend_from_slice(other.as_bytes());
                }
            }
        }
    }
    Some(bytes)
}

#[derive(Debug, Serialize, Deserialize)]
struct SettingsFile {
    buckets: u32,
    ngram_max: u8,
    routing: String,
    l2: Exact,
    max_iter: u32,
    tolerance: Exact,
}

#[derive(Debug, Serialize, Deserialize)]
struct ModelFile {
    dimension: u64,
    bias: Exact,
}

#[derive(Debug, Serialize, Deserialize)]
struct FitFile {
    termination: String,
    iterations: u64,
    objective: Exact,
    gradient_norm: Exact,
    rows: u64,
    good: u64,
    bad: u64,
    unknown_ignored: u64,
    no_feature_rows: u64,
    stored_entries: u64,
    estimated_bytes: u64,
}

/// The content of `baseline.json`.
#[derive(Debug, Serialize, Deserialize)]
struct Manifest {
    format: u32,
    kind: String,
    revision: String,
    tool_version: String,
    settings: SettingsFile,
    model: ModelFile,
    fit: FitFile,
    fitting_inputs: Vec<FittingInput>,
    /// Absent in format 1 and for a scorer that does not know its fitted texts.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    fitted_texts: Option<FittedTextsFile>,
    /// Format 3: the redaction rules the scorer applies first (task 1.23).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    redactions: Option<RedactionsFile>,
    /// Format 3: the mark sets a score was fitted from (task 1.23).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    mark_set: Option<MarkSetFile>,
}
