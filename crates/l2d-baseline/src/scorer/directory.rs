//! The scorer directory on disk, beside what the parent holds of `baseline.json`: the
//! names of the files, the format numbers, how the routing mode and the termination are
//! named in it, `Exact`, the entries of format 3 and `fitted_texts`, and how a file is
//! read, written or refused.

use std::fs;
use std::io::Write;
use std::path::Path;

use l2d_core::{L2dError, Label, RedactionRule};
use serde::{Deserialize, Serialize};

use crate::hashing::RoutingMode;
use crate::logreg::Termination;
use crate::markscore::MarkFitCounts;

// Named by intra-doc links only.
#[cfg(doc)]
use super::BaselineScorer;

/// Name of the settings and report file in a scorer directory.
pub const MANIFEST_FILE: &str = "baseline.json";
/// Name of the weights file in a scorer directory.
pub const WEIGHTS_FILE: &str = "weights.bin";
/// Name of the file with the hashes of the fitted texts in a scorer directory.
pub const FITTED_TEXTS_FILE: &str = "fitted-texts.bin";
/// Memory of a load beside the files: the piece of the weights being read (64 KiB) and
/// what the description of the scorer takes. See [`BaselineScorer::load_bytes`].
pub const LOAD_FIXED_BYTES: u64 = 128 * 1024;
/// Bytes of the hash of one fitted text.
pub const TEXT_HASH_BYTES: usize = 16;
/// Name of the hash rule in `baseline.json`: the first 128 bits of the SHA-256.
pub const TEXT_HASH_NAME: &str = "sha256-128";

/// Format number of `baseline.json` as it is written: format 1 and the optional entry
/// `fitted_texts`.
pub(super) const FORMAT: u32 = 2;
/// The format of tasks 1.7 to 1.10, which is still read: no `fitted_texts`.
pub(super) const FORMAT_WITHOUT_TEXT_HASHES: u32 = 1;
/// The format of a scorer with redaction rules or fitted from a mark set (task 1.23):
/// format 2 and the entries `redactions` and `mark_set`. A reader of format 2 refuses
/// it instead of scoring without its rules.
pub(super) const FORMAT_WITH_RULES: u32 = 3;

/// Name of the copy of the mark set a score was fitted from.
pub const MARK_SET_FILE: &str = "mark-set.json";
/// Name of the copy of the mark set of the other label, when the score was fitted
/// against one.
pub const OTHER_MARK_SET_FILE: &str = "other-mark-set.json";

pub(super) fn routing_name(routing: RoutingMode) -> &'static str {
    match routing {
        RoutingMode::Keep => "keep",
        RoutingMode::Strip => "strip",
        RoutingMode::Isolate => "isolate",
    }
}

pub(super) fn routing_from_name(name: &str) -> Option<RoutingMode> {
    match name {
        "keep" => Some(RoutingMode::Keep),
        "strip" => Some(RoutingMode::Strip),
        "isolate" => Some(RoutingMode::Isolate),
        _ => None,
    }
}

pub(super) fn termination_name(termination: Termination) -> &'static str {
    match termination {
        Termination::Converged => "converged",
        Termination::IterationCap => "iteration_cap",
        Termination::LineSearchStopped => "line_search_stopped",
    }
}

pub(super) fn termination_from_name(name: &str) -> Option<Termination> {
    match name {
        "converged" => Some(Termination::Converged),
        "iteration_cap" => Some(Termination::IterationCap),
        "line_search_stopped" => Some(Termination::LineSearchStopped),
        _ => None,
    }
}

/// A floating-point number in `baseline.json`: readable, and exact.
#[derive(Debug, Serialize, Deserialize)]
pub(super) struct Exact {
    /// For the reader; absent when the number is not finite.
    value: Option<f64>,
    /// The bit pattern, 16 hexadecimal digits. This is what is read back.
    bits: String,
}

impl Exact {
    pub(super) fn of(number: f64) -> Self {
        Self {
            value: number.is_finite().then_some(number),
            bits: format!("{:016x}", number.to_bits()),
        }
    }

    pub(super) fn get(&self) -> Option<f64> {
        if self.bits.len() != 16 {
            return None;
        }
        u64::from_str_radix(&self.bits, 16).ok().map(f64::from_bits)
    }
}

/// The entry `redactions` of `baseline.json`.
#[derive(Debug, Serialize, Deserialize)]
pub(super) struct RedactionsFile {
    /// `RedactionRules::content_sha256` of the rules.
    pub(super) sha256: String,
    /// How many of the rules are patterns: each is counted as `REGEX_HELD_BYTES` by
    /// [`BaselineScorer::load_bytes`].
    pub(super) pattern_rules: u64,
    pub(super) rules: Vec<RedactionRule>,
}

/// The entry `mark_set` of `baseline.json`: what the copies of the mark sets are, and
/// what the fit took of the logs. The copies are the mark-set files as
/// `MarkSet::save` writes them.
#[derive(Debug, Serialize, Deserialize)]
pub(super) struct MarkSetFile {
    pub(super) name: String,
    pub(super) label: Label,
    /// Always [`MARK_SET_FILE`]; any other name is refused, never opened.
    pub(super) file: String,
    /// SHA-256 of that file.
    pub(super) sha256: String,
    /// The marked logs the analyst de-selected (16.3), kept out of fitting.
    pub(super) deselected: u64,
    pub(super) other: OtherFile,
    /// What the fit took and left out of the logs it read.
    pub(super) counts: MarkFitCounts,
}

/// What a score was fitted against (16.6).
#[derive(Debug, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub(super) enum OtherFile {
    /// The logs of the same input or store that the mark set does not mark.
    Unmarked,
    /// The analyst's marks of the other label.
    MarkSet {
        name: String,
        /// Always [`OTHER_MARK_SET_FILE`].
        file: String,
        sha256: String,
    },
}

/// The entry `fitted_texts` of `baseline.json`.
#[derive(Debug, Serialize, Deserialize)]
pub(super) struct FittedTextsFile {
    /// Always [`FITTED_TEXTS_FILE`]; any other name is refused, never opened.
    pub(super) file: String,
    /// Always [`TEXT_HASH_NAME`].
    pub(super) hash: String,
    /// The number of hashes in the file.
    pub(super) count: u64,
    /// SHA-256 of the file's bytes.
    pub(super) sha256: String,
    /// Whether the hashes cover every fitting input named in `fitting_inputs`; absent
    /// means yes.
    #[serde(default = "complete_by_default")]
    pub(super) complete: bool,
}

fn complete_by_default() -> bool {
    true
}

pub(super) fn io_failure(doing: &str, path: &Path, error: &std::io::Error) -> L2dError {
    L2dError::Runtime {
        detail: format!("{doing} {} failed: {error}", path.display()),
    }
}

pub(super) fn not_a_scorer(dir: &Path, why: impl std::fmt::Display) -> L2dError {
    L2dError::Refused {
        reason: format!(
            "{} does not hold a usable baseline scorer: {why}",
            dir.display()
        ),
    }
}

/// Reads a file of a scorer directory; a file that is not there is
/// [`L2dError::Missing`].
pub(super) fn read_scorer_file(dir: &Path, file: &str) -> Result<Vec<u8>, L2dError> {
    let path = dir.join(file);
    fs::read(&path).map_err(|error| {
        if error.kind() == std::io::ErrorKind::NotFound {
            L2dError::Missing {
                item: format!("baseline scorer file {file}"),
                expected_at: path.clone(),
            }
        } else {
            io_failure("reading", &path, &error)
        }
    })
}

pub(super) fn write_file(path: &Path, bytes: &[u8]) -> Result<(), L2dError> {
    let failed = |error: std::io::Error| io_failure("writing", path, &error);
    let mut file = fs::File::create(path).map_err(failed)?;
    file.write_all(bytes).map_err(failed)?;
    file.sync_all().map_err(failed)
}
