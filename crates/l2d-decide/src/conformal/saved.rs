//! The saved form of a calibration: the bytes of `scores.bin`, the content of
//! `calibration.json`, the check of a calibration name, the reading and writing of the
//! files, the save below `models/calibrations/`, and the load with its checks.

use std::fmt;
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use l2d_core::types::short_revision;
use l2d_core::{L2dError, Label, ProjectPaths};
use serde::{Deserialize, Serialize};

use crate::ScorerKind;

use super::{
    CalibrationSettings, ConformalCalibrator, FORMAT, KIND, MANIFEST_FILE, MAX_NAME_BYTES,
    SCORES_FILE, Stratum,
};

fn score_bytes(scores: &[f64]) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(scores.len() * 8);
    for score in scores {
        bytes.extend_from_slice(&score.to_bits().to_le_bytes());
    }
    bytes
}

#[derive(Debug, Serialize, Deserialize)]
struct ScorerFile {
    kind: String,
    revision: String,
}

#[derive(Debug, Serialize, Deserialize)]
struct ListFile {
    label: String,
    /// `null` for the pooled list.
    group: Option<String>,
    logs: u64,
}

/// The content of `calibration.json`.
#[derive(Debug, Serialize, Deserialize)]
struct Manifest {
    format: u32,
    kind: String,
    revision: String,
    tool_version: String,
    scorer: ScorerFile,
    settings: CalibrationSettings,
    good: u64,
    bad: u64,
    lists: Vec<ListFile>,
}

/// Checks a calibration name: 1 to [`MAX_NAME_BYTES`] characters out of letters, digits,
/// `.`, `_` and `-`, not starting with a dot (the rule of the baseline scorer).
fn validate_name(name: &str) -> Result<(), L2dError> {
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
                "the calibration name must be 1 to {MAX_NAME_BYTES} letters, digits, '.', '_' \
                 or '-' and must not start with a dot; got a name of {} bytes that is not",
                name.len()
            ),
        })
    }
}

fn io_failure(doing: &str, path: &Path, error: &std::io::Error) -> L2dError {
    L2dError::Runtime {
        detail: format!("{doing} {} failed: {error}", path.display()),
    }
}

fn not_a_calibration(dir: &Path, why: impl fmt::Display) -> L2dError {
    L2dError::Refused {
        reason: format!(
            "{} does not hold a usable calibration: {why}",
            dir.display()
        ),
    }
}

/// Reads a file of a calibration directory; a file that is not there is
/// [`L2dError::Missing`].
fn read_calibration_file(dir: &Path, file: &str) -> Result<Vec<u8>, L2dError> {
    let path = dir.join(file);
    fs::read(&path).map_err(|error| {
        if error.kind() == std::io::ErrorKind::NotFound {
            L2dError::Missing {
                item: format!("calibration file {file}"),
                expected_at: path.clone(),
            }
        } else {
            io_failure("reading", &path, &error)
        }
    })
}

fn write_file(path: &Path, bytes: &[u8]) -> Result<(), L2dError> {
    let failed = |error: std::io::Error| io_failure("writing", path, &error);
    let mut file = fs::File::create(path).map_err(failed)?;
    file.write_all(bytes).map_err(failed)?;
    file.sync_all().map_err(failed)
}

/// Makes temporary directory names of one process distinct.
static SAVES: AtomicU64 = AtomicU64::new(0);

impl ConformalCalibrator {
    fn manifest_json(&self) -> Result<String, L2dError> {
        let manifest = Manifest {
            format: FORMAT,
            kind: KIND.into(),
            revision: self.revision.clone(),
            tool_version: env!("CARGO_PKG_VERSION").into(),
            scorer: ScorerFile {
                kind: self.scorer.as_str().into(),
                revision: self.scorer_revision.clone(),
            },
            settings: self.settings,
            good: self.good(),
            bad: self.bad(),
            lists: self
                .lists
                .iter()
                .map(|list| ListFile {
                    label: list.label().as_str().into(),
                    group: match &list.stratum {
                        Stratum::Pooled => None,
                        Stratum::Group(group) => Some(group.clone()),
                    },
                    logs: list.logs(),
                })
                .collect(),
        };
        serde_json::to_string_pretty(&manifest).map_err(|error| L2dError::Runtime {
            detail: format!("describing the calibration failed: {error}"),
        })
    }

    fn write_files(&self, dir: &Path) -> Result<(), L2dError> {
        let mut scores = Vec::new();
        for list in &self.lists {
            scores.extend_from_slice(&score_bytes(&list.scores));
        }
        write_file(&dir.join(SCORES_FILE), &scores)?;
        write_file(&dir.join(MANIFEST_FILE), self.manifest_json()?.as_bytes())
    }

    /// Saves the calibration as `models/calibrations/<name>-<rev12>/` and returns that
    /// directory. The directory appears complete or not at all.
    ///
    /// - A name that is not 1 to [`MAX_NAME_BYTES`] letters, digits, `.`, `_` or `-` is
    ///   [`L2dError::InvalidInput`].
    /// - A target that is not directly below the project's `models/calibrations/` is
    ///   [`L2dError::Refused`] (this includes a project root written with `..`).
    /// - When the directory already holds this very calibration, nothing is written.
    ///   When it holds anything else, the save is [`L2dError::Refused`] and the
    ///   directory is left unchanged.
    pub fn save(&self, paths: &ProjectPaths, name: &str) -> Result<PathBuf, L2dError> {
        validate_name(name)?;
        let parent = paths.calibrations_dir();
        let dir = paths.calibration_dir(name, &self.revision);
        if !paths.is_under_models(&dir) || dir.parent() != Some(parent.as_path()) {
            return Err(L2dError::Refused {
                reason: format!(
                    "calibrations are written only below the model directory {}; {} is not \
                     accepted as a place below it",
                    paths.models_dir().display(),
                    dir.display()
                ),
            });
        }
        if dir.exists() {
            return match Self::load(&dir) {
                Ok(stored) if stored == *self => Ok(dir),
                _ => Err(L2dError::Refused {
                    reason: format!(
                        "{} already exists and does not hold revision {} of this \
                         calibration; it was left unchanged",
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

    /// Loads a calibration directory after checking that `dir` lies below the project's
    /// model directory; anything else is [`L2dError::Refused`]. See
    /// [`ConformalCalibrator::load`].
    pub fn load_under(paths: &ProjectPaths, dir: &Path) -> Result<Self, L2dError> {
        if !paths.is_under_models(dir) {
            return Err(L2dError::Refused {
                reason: format!(
                    "calibrations are read only from below the model directory {}, not from {}",
                    paths.models_dir().display(),
                    dir.display()
                ),
            });
        }
        Self::load(dir)
    }

    /// Loads a saved calibration. The loaded calibration gives the same decisions.
    ///
    /// A directory or file that is not there is [`L2dError::Missing`], naming the item
    /// and where it was expected. Content that does not verify is [`L2dError::Refused`]:
    /// an unreadable `calibration.json`, another format or kind, a scores file of the
    /// wrong length, lists out of order, unsorted or with values outside `0.0..=1.0`, a
    /// revision that differs from the one computed from the files, or a directory name
    /// that does not end in the first twelve characters of the revision.
    pub fn load(dir: &Path) -> Result<Self, L2dError> {
        if !dir.is_dir() {
            return Err(L2dError::Missing {
                item: "calibration".into(),
                expected_at: dir.to_path_buf(),
            });
        }
        let manifest = read_calibration_file(dir, MANIFEST_FILE)?;
        let manifest: Manifest = serde_json::from_slice(&manifest).map_err(|error| {
            not_a_calibration(dir, format!("{MANIFEST_FILE} is not readable: {error}"))
        })?;
        if manifest.format != FORMAT || manifest.kind != KIND {
            return Err(not_a_calibration(
                dir,
                format!(
                    "{MANIFEST_FILE} has format {} and kind '{}', expected {FORMAT} and '{KIND}'",
                    manifest.format, manifest.kind
                ),
            ));
        }
        let scorer = ScorerKind::from_name(&manifest.scorer.kind).ok_or_else(|| {
            not_a_calibration(
                dir,
                format!(
                    "{MANIFEST_FILE} names the unknown scorer kind '{}'",
                    manifest.scorer.kind
                ),
            )
        })?;

        // The length is checked before the file is read, so a wrong file is never loaded.
        let expected_bytes = manifest
            .lists
            .iter()
            .try_fold(0_u64, |sum, list| sum.checked_add(list.logs))
            .and_then(|logs| logs.checked_mul(8))
            .ok_or_else(|| not_a_calibration(dir, "the list lengths do not add up"))?;
        let wrong_length = |found: u64| {
            not_a_calibration(
                dir,
                format!(
                    "{SCORES_FILE} has {found} bytes, but the lists of {MANIFEST_FILE} need \
                     {expected_bytes}"
                ),
            )
        };
        if let Ok(found) = fs::metadata(dir.join(SCORES_FILE))
            && found.len() != expected_bytes
        {
            return Err(wrong_length(found.len()));
        }
        let bytes = read_calibration_file(dir, SCORES_FILE)?;
        if bytes.len() as u64 != expected_bytes {
            return Err(wrong_length(bytes.len() as u64));
        }

        let mut values = bytes
            .as_chunks::<8>()
            .0
            .iter()
            .map(|bits| f64::from_bits(u64::from_le_bytes(*bits)));
        let mut parts = Vec::with_capacity(manifest.lists.len());
        for list in &manifest.lists {
            let bad = match Label::from_name(&list.label) {
                Some(Label::Good) => false,
                Some(Label::Bad) => true,
                _ => {
                    return Err(not_a_calibration(
                        dir,
                        format!("{MANIFEST_FILE} has a list with the label '{}'", list.label),
                    ));
                }
            };
            let stratum = match &list.group {
                None => Stratum::Pooled,
                Some(group) => Stratum::Group(group.clone()),
            };
            let scores: Vec<f64> = values.by_ref().take(list.logs as usize).collect();
            parts.push((bad, stratum, scores));
        }
        drop(bytes);

        let calibrator = Self::assemble(scorer, manifest.scorer.revision, manifest.settings, parts)
            .map_err(|detail| not_a_calibration(dir, detail))?;
        if calibrator.good() != manifest.good || calibrator.bad() != manifest.bad {
            return Err(not_a_calibration(
                dir,
                format!(
                    "{MANIFEST_FILE} states {} good and {} bad calibration logs, the lists \
                     hold {} and {}",
                    manifest.good,
                    manifest.bad,
                    calibrator.good(),
                    calibrator.bad()
                ),
            ));
        }
        let revision = &calibrator.revision;
        if *revision != manifest.revision {
            return Err(L2dError::Refused {
                reason: format!(
                    "the calibration in {} does not match its revision: {MANIFEST_FILE} \
                     states {}, the files give {revision}",
                    dir.display(),
                    manifest.revision
                ),
            });
        }
        let short = short_revision(revision);
        let named = dir
            .file_name()
            .and_then(|name| name.to_str())
            .is_some_and(|name| name.ends_with(&format!("-{short}")));
        if !named {
            return Err(L2dError::Refused {
                reason: format!(
                    "the calibration in {} has revision {revision}, but the directory name \
                     does not end in -{short}",
                    dir.display()
                ),
            });
        }
        Ok(calibrator)
    }
}
