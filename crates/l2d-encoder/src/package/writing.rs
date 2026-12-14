//! Computes revisions and publishes complete encoder packages.
//! Writes and syncs temporary files, then checks the result of publication.

use std::fs;
use std::io::Write as _;
use std::path::Path;
use std::sync::atomic::AtomicU64;

use l2d_core::types::short_revision;
use l2d_core::{L2dError, ProjectPaths};
use sha2::{Digest, Sha256};

use crate::codec::InputMode;

use super::package_files::{interface_of, require_location, table_of};
use super::{
    Budget, ENCODER_JSON, EncoderArch, EncoderPackage, FORMAT, FileEntry, Files, Identity, KIND,
    MAX_NAME_BYTES, MODEL_F32_FILE, MODEL_INT8_FILE, Manifest, ModelTensors, PackageFile,
    PackageParts, Quantization, REVISION_CHARS, REVISION_DOMAIN, TABLE_FILE, TRAINING_RECORD_FILE,
    create_temporary, hex, io_failure, usable_name,
};

/// Makes temporary directory names of one process distinct.
static WRITES: AtomicU64 = AtomicU64::new(0);

/// What a write found and did.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum WriteOutcome {
    /// Nothing was in the place; the package was written.
    Written,
    /// The very same package was there already; nothing was written.
    Unchanged,
    /// The same encoder (same name and revision, so the same model, table, architecture
    /// and input mode) was there already with other content in the files the revision
    /// does not cover. Nothing was written or overwritten: the package that was there is
    /// the one returned, and the new training record (or float model) was not stored.
    ExistsWithOtherRecord {
        /// The files that differ: `training-record.json`, `model.f32.onnx` or both.
        differing: Vec<&'static str>,
    },
}

/// The result of [`EncoderPackage::write`]: the package that is in the place now, and
/// how it got there.
#[derive(Debug, Clone)]
pub struct WrittenPackage {
    pub package: EncoderPackage,
    pub outcome: WriteOutcome,
}

/// Where a write stands; told to the observer of [`EncoderPackage::write_observed`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Progress {
    /// The temporary directory exists and is empty.
    Started,
    /// This file is written and synced.
    File(&'static str),
    /// Every file is written; the rename comes next.
    Complete,
}

fn write_new_file(path: &Path, bytes: &[u8]) -> Result<(), L2dError> {
    let failed = |error: std::io::Error| io_failure("writing", path, &error);
    let mut file = fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(path)
        .map_err(failed)?;
    file.write_all(bytes).map_err(failed)?;
    file.sync_all().map_err(failed)
}

/// Syncs a directory, so that the names in it are on disk. Windows has no such call for
/// a directory opened this way; there the files are synced and the rename is left to
/// the file system's journal.
fn sync_dir(dir: &Path) -> Result<(), L2dError> {
    #[cfg(unix)]
    fs::File::open(dir)
        .and_then(|opened| opened.sync_all())
        .map_err(|error| io_failure("syncing", dir, &error))?;
    #[cfg(not(unix))]
    let _ = dir;
    Ok(())
}

impl EncoderPackage {
    /// The revision of an encoder: see the module documentation for the bytes and their
    /// order. The function hashes what it is given; that the architecture fits the model
    /// and the table is checked when a package is written or opened.
    pub fn revision_of(
        arch: &EncoderArch,
        input_mode: InputMode,
        table: &[u8],
        model_int8: &[u8],
    ) -> String {
        let mode = input_mode.as_str().as_bytes();
        let mut hash = Sha256::new();
        hash.update(REVISION_DOMAIN);
        hash.update(arch.input.input_bytes.to_le_bytes());
        hash.update(arch.input.channels.to_le_bytes());
        hash.update(arch.input.batch.to_le_bytes());
        hash.update(u32::from(arch.dimension).to_le_bytes());
        hash.update((mode.len() as u64).to_le_bytes());
        hash.update(mode);
        hash.update((table.len() as u64).to_le_bytes());
        hash.update(table);
        hash.update((model_int8.len() as u64).to_le_bytes());
        hash.update(model_int8);
        let mut revision = hex(&hash.finalize());
        revision.truncate(REVISION_CHARS);
        revision
    }

    /// Writes a package as `models/encoders/<name>-<rev12>/` and returns it, opened and
    /// verified from the files as they lie on disk.
    ///
    /// Before anything is written: a name outside the rule, an architecture that does
    /// not validate or a training record that is not JSON is
    /// [`L2dError::InvalidInput`]; a table that is not the architecture's, a model that
    /// is not an 8-bit encoder model of the architecture's shapes, or a place that is
    /// not the project's own `models/encoders/` is [`L2dError::Refused`].
    ///
    /// A float model, when given, must have the input and output of the 8-bit model
    /// (names, 32-bit float, shapes), or the write is refused.
    ///
    /// The directory appears complete or not at all (see the module documentation). What
    /// happened is in the result ([`WriteOutcome`]), with the package that is now in the
    /// place, opened and verified:
    /// - nothing was there: the package was written ([`WriteOutcome::Written`]);
    /// - this very package was there: nothing was written ([`WriteOutcome::Unchanged`]);
    /// - the same encoder (same revision and name) was there with another training
    ///   record or float model: nothing was written or overwritten, the existing package
    ///   is returned, and the caller should say that the new record was not stored
    ///   ([`WriteOutcome::ExistsWithOtherRecord`]). A training run does not fail on it:
    ///   the encoder it produced is the one that is there.
    ///
    /// Anything else in the place (a damaged package, something that is no package) is
    /// [`L2dError::Refused`] and left unchanged.
    ///
    /// Memory: the caller holds the parts; the write adds the parsed table and, for the
    /// final verification, the model and the table once more.
    pub fn write(
        paths: &ProjectPaths,
        parts: &PackageParts<'_>,
    ) -> Result<WrittenPackage, L2dError> {
        Self::write_observed(paths, parts, &mut |_| Ok(()))
    }

    /// [`EncoderPackage::write`], telling `observer` where it stands. An error from the
    /// observer ends the write as a failed file operation would.
    pub(super) fn write_observed(
        paths: &ProjectPaths,
        parts: &PackageParts<'_>,
        observer: &mut dyn FnMut(Progress) -> Result<(), L2dError>,
    ) -> Result<WrittenPackage, L2dError> {
        let name = parts.name;
        if !usable_name(name) {
            return Err(L2dError::InvalidInput {
                detail: format!(
                    "the encoder name must be 1 to {MAX_NAME_BYTES} letters, digits, '.', '_' \
                     or '-' and must not start with a dot; got a name of {} bytes that is not",
                    name.len()
                ),
            });
        }
        parts.arch.validate()?;
        serde_json::from_slice::<serde::de::IgnoredAny>(parts.training_record).map_err(
            |error| L2dError::InvalidInput {
                detail: format!("{TRAINING_RECORD_FILE} must be JSON: {error}"),
            },
        )?;
        table_of(parts.table, &parts.arch)?;
        let model = interface_of(parts.model_int8, &parts.arch)
            .map_err(|reason| L2dError::Refused { reason })?;
        if let Some(float) = parts.model_f32 {
            // The float model is the source of the 8-bit one: the same input and output.
            let (input, output) =
                crate::onnx::float_tensors(float).map_err(|reason| L2dError::Refused {
                    reason: format!(
                        "{MODEL_F32_FILE} is not usable as the float model of the encoder: \
                         {reason}"
                    ),
                })?;
            if input != model.input || output != model.output {
                return Err(L2dError::Refused {
                    reason: format!(
                        "{MODEL_F32_FILE} is not the float model of {MODEL_INT8_FILE}: its \
                         input is {input} and its output {output}, the 8-bit model has {} and \
                         {}",
                        model.input, model.output
                    ),
                });
            }
        }

        let revision =
            Self::revision_of(&parts.arch, parts.input_mode, parts.table, parts.model_int8);
        let dir = paths.encoder_dir(name, &revision);
        require_location(paths, &dir)?;

        let manifest = Manifest {
            format: FORMAT,
            kind: KIND.into(),
            identity: Identity {
                name: name.into(),
                revision: revision.clone(),
                dimension: parts.arch.dimension,
            },
            arch: parts.arch,
            input_mode: parts.input_mode,
            model: ModelTensors {
                input: model.input.clone(),
                output: model.output.clone(),
            },
            quantization: Quantization {
                input: model.input_quantization.clone(),
                output: model.output_quantization.clone(),
            },
            files: Files {
                model_int8: FileEntry::of(parts.model_int8),
                table: FileEntry::of(parts.table),
                training_record: FileEntry::of(parts.training_record),
                model_f32: parts.model_f32.map(FileEntry::of),
            },
        };
        if fs::symlink_metadata(&dir).is_ok() {
            return Self::existing(paths, &dir, &manifest);
        }

        let encoders = paths.encoders_dir();
        fs::create_dir_all(&encoders).map_err(|error| io_failure("creating", &encoders, &error))?;
        // Again, now that the directories exist: none of them may have become a link.
        require_location(paths, &dir)?;
        let temporary = create_temporary(
            &encoders,
            &format!("{name}-{}", short_revision(&revision)),
            &WRITES,
        )?;

        let mut files: Vec<(&'static str, &[u8])> = vec![
            (MODEL_INT8_FILE, parts.model_int8),
            (TABLE_FILE, parts.table),
            (TRAINING_RECORD_FILE, parts.training_record),
        ];
        if let Some(float) = parts.model_f32 {
            files.push((MODEL_F32_FILE, float));
        }
        let manifest_bytes = manifest.to_bytes()?;
        // The description goes last: a directory without it is plainly unfinished.
        files.push((ENCODER_JSON, &manifest_bytes));

        let mut fill = || -> Result<(), L2dError> {
            observer(Progress::Started)?;
            for &(file, bytes) in &files {
                write_new_file(&temporary.join(file), bytes)?;
                observer(Progress::File(file))?;
            }
            sync_dir(&temporary)?;
            observer(Progress::Complete)
        };
        if let Err(error) = fill() {
            // Best effort: the failure itself is what the caller has to see.
            let _ = fs::remove_dir_all(&temporary);
            return Err(error);
        }
        if let Err(error) = fs::rename(&temporary, &dir) {
            let _ = fs::remove_dir_all(&temporary);
            // Another writer may have completed the same package in the meantime.
            if fs::symlink_metadata(&dir).is_ok() {
                return Self::existing(paths, &dir, &manifest);
            }
            return Err(io_failure("completing", &dir, &error));
        }
        sync_dir(&encoders)?;
        Ok(WrittenPackage {
            package: Self::open_checked(paths, &dir, Budget::Unchecked)?,
            outcome: WriteOutcome::Written,
        })
    }

    /// What is already in the place of the package to be written: the same package
    /// ([`WriteOutcome::Unchanged`]), the same encoder with another training record or
    /// float model ([`WriteOutcome::ExistsWithOtherRecord`]), or something that is a
    /// refusal. Nothing is written.
    pub(super) fn existing(
        paths: &ProjectPaths,
        dir: &Path,
        wanted: &Manifest,
    ) -> Result<WrittenPackage, L2dError> {
        let found = match Self::open_checked(paths, dir, Budget::Unchecked) {
            Ok(found) => found,
            Err(error) => {
                return Err(L2dError::Refused {
                    reason: format!(
                        "{} already exists and does not hold revision {} of the encoder `{}` \
                         ({error}); it was left unchanged",
                        dir.display(),
                        wanted.identity.revision,
                        wanted.identity.name
                    ),
                });
            }
        };
        // The directory name holds the first twelve characters of the revision only: two
        // encoders can meet in one name (the same files read in another mode or shape
        // would even have the same file list). The whole revision decides.
        if found.identity.revision != wanted.identity.revision
            || found.identity.name != wanted.identity.name
        {
            return Err(L2dError::Refused {
                reason: format!(
                    "{} already holds the encoder `{}` of revision {}, not revision {} of the \
                     encoder `{}` that was to be written; the two share the first twelve \
                     characters. It was left unchanged; give the new encoder another name",
                    dir.display(),
                    found.identity.name,
                    found.identity.revision,
                    wanted.identity.revision,
                    wanted.identity.name
                ),
            });
        }
        let wanted_files = wanted.files.list();
        if found.files == wanted_files {
            return Ok(WrittenPackage {
                package: found,
                outcome: WriteOutcome::Unchanged,
            });
        }
        let mut differing: Vec<&'static str> = Vec::new();
        for name in [
            MODEL_INT8_FILE,
            TABLE_FILE,
            TRAINING_RECORD_FILE,
            MODEL_F32_FILE,
        ] {
            let of = |files: &[PackageFile]| files.iter().find(|file| file.name == name).cloned();
            if of(&found.files) != of(&wanted_files) {
                differing.push(name);
            }
        }
        // The same encoder: the revision covers the model, the table, the architecture and
        // the input mode. Only what the revision does not cover can differ.
        if differing
            .iter()
            .all(|name| [TRAINING_RECORD_FILE, MODEL_F32_FILE].contains(name))
        {
            return Ok(WrittenPackage {
                package: found,
                outcome: WriteOutcome::ExistsWithOtherRecord { differing },
            });
        }
        Err(L2dError::Refused {
            reason: format!(
                "{} already holds revision {} of the encoder `{}` with other content in {}, \
                 which the revision covers; it was left unchanged",
                dir.display(),
                wanted.identity.revision,
                wanted.identity.name,
                differing.join(", ")
            ),
        })
    }
}
