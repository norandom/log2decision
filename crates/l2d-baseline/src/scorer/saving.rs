//! Saving a scorer under a checked name: what goes into `baseline.json` (`manifest`),
//! `save` with its merge of the fitting inputs and the text hashes into a directory of
//! the same revision, the files a new directory gets, the replaced `baseline.json`, and
//! the replacement of a file through a temporary name.

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use l2d_core::types::short_revision;
use l2d_core::{L2dError, ProjectPaths, RedactionKind};

use super::directory::{
    FORMAT, FORMAT_WITH_RULES, MarkSetFile, OtherFile, RedactionsFile, io_failure, routing_name,
    termination_name, write_file,
};
use super::provenance::FittedTexts;
use super::revision::write_weights;
use super::{
    BaselineScorer, Exact, FITTED_TEXTS_FILE, FitFile, MANIFEST_FILE, MARK_SET_FILE, Manifest,
    ModelFile, OTHER_MARK_SET_FILE, SCORER_KIND, SettingsFile, WEIGHTS_FILE,
};

/// Longest accepted scorer name, in bytes.
pub const MAX_NAME_BYTES: usize = 64;

/// Checks a scorer name: 1 to [`MAX_NAME_BYTES`] characters out of letters, digits, `.`,
/// `_` and `-`, not starting with a dot. That excludes path separators, `..`, drive
/// prefixes and anything a shell or the file system treats specially.
pub fn validate_name(name: &str) -> Result<(), L2dError> {
    let usable = !name.is_empty()
        && name.len() <= MAX_NAME_BYTES
        && !name.starts_with('.')
        && name
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'.' | b'_' | b'-'));
    if usable {
        Ok(())
    } else {
        Err(L2dError::InvalidInput {
            detail: format!(
                "the scorer name must be 1 to {MAX_NAME_BYTES} letters, digits, '.', '_' or \
                 '-' and must not start with a dot; got a name of {} bytes that is not",
                name.len()
            ),
        })
    }
}

/// Makes temporary directory names of one process distinct.
static SAVES: AtomicU64 = AtomicU64::new(0);

impl BaselineScorer {
    fn manifest(&self) -> Manifest {
        let with_rules = !self.rules.is_empty() || self.origin.is_some();
        Manifest {
            format: if with_rules {
                FORMAT_WITH_RULES
            } else {
                FORMAT
            },
            kind: SCORER_KIND.into(),
            revision: self.revision.clone(),
            tool_version: env!("CARGO_PKG_VERSION").into(),
            settings: SettingsFile {
                buckets: self.settings.buckets,
                ngram_max: self.settings.ngram_max,
                routing: routing_name(self.settings.routing).into(),
                l2: Exact::of(self.settings.l2),
                max_iter: self.settings.max_iter,
                tolerance: Exact::of(self.settings.tolerance),
            },
            model: ModelFile {
                dimension: self.model.dimension() as u64,
                bias: Exact::of(self.model.bias()),
            },
            fit: FitFile {
                termination: termination_name(self.report.termination).into(),
                iterations: self.report.iterations,
                objective: Exact::of(self.report.objective),
                gradient_norm: Exact::of(self.report.gradient_norm),
                rows: self.report.rows,
                good: self.report.good,
                bad: self.report.bad,
                unknown_ignored: self.report.unknown_ignored,
                no_feature_rows: self.report.no_feature_rows,
                stored_entries: self.report.stored_entries,
                estimated_bytes: self.report.estimated_bytes,
            },
            fitting_inputs: self.fitting_inputs.clone(),
            fitted_texts: self.fitted_texts.as_ref().map(FittedTexts::file),
            redactions: with_rules.then(|| RedactionsFile {
                sha256: self.rules.content_sha256(),
                pattern_rules: self
                    .rules
                    .rules()
                    .iter()
                    .filter(|rule| rule.kind == RedactionKind::Pattern)
                    .count() as u64,
                rules: self.rules.rules().to_vec(),
            }),
            mark_set: self.origin.as_ref().map(|origin| MarkSetFile {
                name: origin.marks().name().to_string(),
                label: origin.marks().label(),
                file: MARK_SET_FILE.into(),
                sha256: origin.marks_sha256().to_string(),
                deselected: (origin.marks().deselected().len()
                    + origin.marks().deselected_id_count()) as u64,
                other: match origin.other() {
                    None => OtherFile::Unmarked,
                    Some(other) => OtherFile::MarkSet {
                        name: other.name().to_string(),
                        file: OTHER_MARK_SET_FILE.into(),
                        sha256: origin.other_sha256().unwrap_or_default().to_string(),
                    },
                },
                counts: *origin.counts(),
            }),
        }
    }

    /// Saves the scorer as `models/baselines/<name>-<rev12>/` and returns that
    /// directory. The directory appears complete or not at all.
    ///
    /// - A name that is not 1 to [`MAX_NAME_BYTES`] letters, digits, `.`, `_` or `-` is
    ///   [`L2dError::InvalidInput`].
    /// - A target that is not directly below the project's `models/baselines/` is
    ///   [`L2dError::Refused`] (this includes a project root written with `..`).
    /// - When the directory already holds this very revision, the model is the same and
    ///   `weights.bin` is not written again. The stored fitting inputs become the union
    ///   of the stored ones and this scorer's: stored inputs keep their place and their
    ///   entry, and this scorer's inputs whose content hash is not yet stored (compared
    ///   without regard to case) follow in their order. The model was fitted on all of
    ///   them, so [`BaselineScorer::was_fitted_on`] of the loaded scorer is true for
    ///   each. If that adds an input, `baseline.json` is replaced atomically; otherwise
    ///   no file is touched. Everything else in `baseline.json` stays as stored, the
    ///   fit report included: equal revisions mean bit-equal weights from the same
    ///   settings, so the stored report describes this model too.
    /// - Only the stored file is merged. This scorer in memory keeps its own inputs,
    ///   which are a subset of what the directory then holds; load the directory to get
    ///   the union.
    /// - When the directory holds anything else (another revision, or content that
    ///   does not load), the save is [`L2dError::Refused`] and the directory is left
    ///   unchanged.
    pub fn save(&self, paths: &ProjectPaths, name: &str) -> Result<PathBuf, L2dError> {
        validate_name(name)?;
        let parent = paths.baselines_dir();
        let dir = paths.baseline_dir(name, &self.revision);
        if !paths.is_under_models(&dir) || dir.parent() != Some(parent.as_path()) {
            return Err(L2dError::Refused {
                reason: format!(
                    "baseline scorers are written only below the model directory {}; {} is \
                     not accepted as a place below it",
                    paths.models_dir().display(),
                    dir.display()
                ),
            });
        }
        if dir.exists() {
            return match Self::load(&dir) {
                Ok(mut stored) if stored.revision == self.revision => {
                    // The same model: only the fitting inputs can differ. Stored
                    // inputs keep their place; inputs not yet stored follow.
                    let known = stored.fitting_inputs.len();
                    // Whether this scorer was fitted on every input the directory
                    // names (and it names one): then this scorer's hashes cover them.
                    let covers_stored = known > 0
                        && stored
                            .fitting_inputs
                            .iter()
                            .all(|input| self.was_fitted_on(&input.content_sha256));
                    for input in &self.fitting_inputs {
                        if !stored.was_fitted_on(&input.content_sha256) {
                            stored.fitting_inputs.push(input.clone());
                        }
                    }
                    // The hashes of the fitted texts likewise: a directory without
                    // them gains this scorer's, two sets become their union.
                    // A set is complete only while it covers every input named: hashes
                    // that join inputs saved without hashes, or inputs that join
                    // without hashes, leave it incomplete.
                    let adds_inputs = stored.fitting_inputs.len() != known;
                    let texts = match (&stored.fitted_texts, &self.fitted_texts) {
                        (None, Some(own)) => Some(FittedTexts {
                            bytes: own.bytes.clone(),
                            complete: own.complete && covers_stored,
                        }),
                        (Some(have), Some(own)) => Some(have.union(own)).filter(|all| all != have),
                        (Some(have), None) if adds_inputs && have.complete => Some(FittedTexts {
                            bytes: have.bytes.clone(),
                            complete: false,
                        }),
                        (_, None) => None,
                    };
                    let texts_changed = texts.is_some();
                    if let Some(texts) = texts {
                        let same_file = stored
                            .fitted_texts
                            .as_ref()
                            .is_some_and(|have| have.bytes == texts.bytes);
                        if !same_file {
                            replace_file(&dir, FITTED_TEXTS_FILE, &texts.bytes)?;
                        }
                        stored.fitted_texts = Some(texts);
                    }
                    if stored.fitting_inputs.len() != known || texts_changed {
                        stored.replace_manifest(&dir)?;
                    }
                    Ok(dir)
                }
                _ => Err(L2dError::Refused {
                    reason: format!(
                        "{} already exists and does not hold revision {} of this scorer; it \
                         was left unchanged",
                        dir.display(),
                        self.revision
                    ),
                }),
            };
        }

        fs::create_dir_all(&parent).map_err(|error| io_failure("creating", &parent, &error))?;
        let temporary = parent.join(format!(
            ".{name}-{}.saving-{}-{}",
            short_revision(&self.revision),
            std::process::id(),
            SAVES.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir(&temporary).map_err(|error| io_failure("creating", &temporary, &error))?;
        let written = self.write_files(&temporary).and_then(|()| {
            fs::rename(&temporary, &dir).map_err(|error| io_failure("completing", &dir, &error))
        });
        if written.is_err() {
            // Best effort: the failure itself is what the caller has to see.
            let _ = fs::remove_dir_all(&temporary);
        }
        written.map(|()| dir)
    }

    fn manifest_json(&self) -> Result<String, L2dError> {
        serde_json::to_string_pretty(&self.manifest()).map_err(|error| L2dError::Runtime {
            detail: format!("describing the baseline scorer failed: {error}"),
        })
    }

    fn write_files(&self, dir: &Path) -> Result<(), L2dError> {
        write_weights(&dir.join(WEIGHTS_FILE), self.model.weights())?;
        if let Some(origin) = &self.origin {
            write_file(&dir.join(MARK_SET_FILE), origin.marks_file())?;
            if let Some(other) = origin.other_file() {
                write_file(&dir.join(OTHER_MARK_SET_FILE), other)?;
            }
        }
        if let Some(texts) = &self.fitted_texts {
            write_file(&dir.join(FITTED_TEXTS_FILE), &texts.bytes)?;
        }
        write_file(&dir.join(MANIFEST_FILE), self.manifest_json()?.as_bytes())
    }

    /// Replaces `baseline.json` of the existing scorer directory `dir` with this
    /// scorer's: written under a temporary name in `dir`, then renamed over the old
    /// file, so the directory holds the old file or the new one, never a partial one.
    fn replace_manifest(&self, dir: &Path) -> Result<(), L2dError> {
        replace_file(dir, MANIFEST_FILE, self.manifest_json()?.as_bytes())
    }
}

/// Replaces `file` of the existing scorer directory `dir`: written under a temporary
/// name in `dir`, then renamed over the old file, so the directory holds the old file
/// or the new one, never a partial one.
fn replace_file(dir: &Path, file: &str, bytes: &[u8]) -> Result<(), L2dError> {
    let target = dir.join(file);
    let temporary = dir.join(format!(
        ".{file}.saving-{}-{}",
        std::process::id(),
        SAVES.fetch_add(1, Ordering::Relaxed)
    ));
    let written = write_file(&temporary, bytes).and_then(|()| {
        fs::rename(&temporary, &target).map_err(|error| io_failure("replacing", &target, &error))
    });
    if written.is_err() {
        // Best effort: the failure itself is what the caller has to see.
        let _ = fs::remove_file(&temporary);
    }
    written
}
