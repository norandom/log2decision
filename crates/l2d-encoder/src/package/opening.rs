//! Opens and verifies packages within the applicable memory budget.
//! Checks the recorded identity, model interface, file hashes, and byte table.

use std::fs;
use std::path::Path;

use l2d_core::types::short_revision;
use l2d_core::{EncoderIdentity, L2dError, MemoryBudget, MemorySettings, ProjectPaths};
use sha2::{Digest, Sha256};

use crate::codec::ByteCodec;
use crate::runtime::sha256_of;

use super::package_files::{
    file_metadata, interface_of, read_file, require_location, require_resolved, table_of,
};
use super::{
    Budget, ENCODER_JSON, EncoderPackage, FORMAT, HASH_BUFFER_BYTES, Identity, KIND,
    MAX_ENCODER_JSON_BYTES, MODEL_INT8_FILE, Manifest, ManifestHead, OPEN_FIXED_BYTES, OPERATION,
    PackageFile, REVISION_CHARS, TABLE_FILE, hex, io_failure, is_revision, not_a_package,
    usable_name,
};

impl EncoderPackage {
    /// Opens and verifies a package directory (see the module documentation for what is
    /// checked). Nothing is written.
    ///
    /// - A place that is not a directory directly below the project's `models/encoders/`
    ///   is [`L2dError::Refused`], whether or not anything is there.
    /// - A package or a file of it that is not there is [`L2dError::Missing`], naming it
    ///   and where it was expected.
    /// - Anything that does not verify is [`L2dError::Refused`], naming the file.
    ///
    /// The memory an open needs ([`EncoderPackage::open_bytes`]) is checked against a
    /// budget observed with the default settings; [`EncoderPackage::open_with`] takes
    /// the caller's.
    pub fn open(paths: &ProjectPaths, dir: &Path) -> Result<Self, L2dError> {
        Self::open_checked(paths, dir, Budget::Observe)
    }

    /// [`EncoderPackage::open`] under the caller's memory budget: when the estimate of
    /// [`EncoderPackage::open_bytes`] is more than the budget leaves, the package is
    /// [`L2dError::Refused`] before a file is read.
    pub fn open_with(
        paths: &ProjectPaths,
        dir: &Path,
        budget: &MemoryBudget,
    ) -> Result<Self, L2dError> {
        Self::open_checked(paths, dir, Budget::Given(budget))
    }

    /// The memory an open of this directory needs at its peak, from the sizes of the
    /// files: the 8-bit model once (it is hashed and read for its interface in memory,
    /// then dropped), the table twice (its bytes and the parsed table), `encoder.json`
    /// three times, the 1 MiB buffer the other files are hashed through, and 256 KiB for
    /// what does not depend on the file sizes: the paths, the parsed description and what
    /// the model reader keeps, which is bounded whatever the model holds (at most 256
    /// graph inputs and outputs each, see [`crate::onnx`]; a model file of very many
    /// nodes costs no more). For architecture v1 and the science gate's model that is
    /// about 2.3 MiB. What stays after the open is [`EncoderPackage::held_bytes`].
    pub fn open_bytes(dir: &Path) -> Result<u64, L2dError> {
        let size = |file: &str| file_metadata(dir, file).map(|found| found.len());
        let (json, model, table) = (
            size(ENCODER_JSON)?,
            size(MODEL_INT8_FILE)?,
            size(TABLE_FILE)?,
        );
        Ok(model
            .saturating_add(table.saturating_mul(2))
            .saturating_add(json.saturating_mul(3))
            .saturating_add(HASH_BUFFER_BYTES + OPEN_FIXED_BYTES))
    }

    pub(super) fn open_checked(
        paths: &ProjectPaths,
        dir: &Path,
        budget: Budget<'_>,
    ) -> Result<Self, L2dError> {
        require_location(paths, dir)?;
        if !dir.is_dir() {
            return Err(L2dError::Missing {
                item: "encoder package".into(),
                expected_at: dir.to_path_buf(),
            });
        }
        require_resolved(paths, dir)?;
        match budget {
            Budget::Observe => MemoryBudget::observe(&MemorySettings::default())?
                .require_whole(Self::open_bytes(dir)?, OPERATION)?,
            Budget::Given(budget) => budget.require_whole(Self::open_bytes(dir)?, OPERATION)?,
            Budget::Unchecked => {}
        }
        let refused = |why: String| not_a_package(dir, why);

        // The description: a plain file of a size worth reading.
        let json_file = file_metadata(dir, ENCODER_JSON)?;
        if !json_file.file_type().is_file() {
            return Err(refused(format!("{ENCODER_JSON} is not a plain file")));
        }
        let json_size = json_file.len();
        if json_size > MAX_ENCODER_JSON_BYTES {
            return Err(refused(format!(
                "{ENCODER_JSON} has {json_size} bytes, more than the {MAX_ENCODER_JSON_BYTES} \
                 that are read"
            )));
        }
        let manifest_bytes = read_file(dir, ENCODER_JSON)?;
        let head: ManifestHead = serde_json::from_slice(&manifest_bytes)
            .map_err(|error| refused(format!("{ENCODER_JSON} is not readable: {error}")))?;
        let stated = |value: &Option<serde_json::Value>| match value {
            Some(serde_json::Value::String(text)) => format!("'{text}'"),
            Some(other) => other.to_string(),
            None => "none".into(),
        };
        if head.format != Some(FORMAT.into()) || head.kind != Some(KIND.into()) {
            return Err(refused(format!(
                "{ENCODER_JSON} has format {} and kind {}, this tool reads format {FORMAT} and \
                 kind '{KIND}'",
                stated(&head.format),
                stated(&head.kind)
            )));
        }
        let manifest: Manifest = serde_json::from_slice(&manifest_bytes)
            .map_err(|error| refused(format!("{ENCODER_JSON} is not readable: {error}")))?;

        // The identity and the directory name.
        let Identity {
            name,
            revision,
            dimension,
        } = &manifest.identity;
        if !usable_name(name) {
            return Err(refused(format!(
                "{ENCODER_JSON} names the encoder {name:?}, which is not a usable name"
            )));
        }
        if !is_revision(revision) {
            return Err(refused(format!(
                "{ENCODER_JSON} records the revision {revision:?}, which is not \
                 {REVISION_CHARS} lower-case hexadecimal characters"
            )));
        }
        let expected_name = format!("{name}-{}", short_revision(revision));
        let found_name = dir
            .file_name()
            .map(|found| found.to_string_lossy().into_owned())
            .unwrap_or_default();
        if found_name != expected_name {
            return Err(refused(format!(
                "the directory name `{found_name}` is not `{expected_name}`, the name and the \
                 first twelve characters of the revision that {ENCODER_JSON} records"
            )));
        }
        if *dimension != manifest.arch.dimension {
            return Err(refused(format!(
                "{ENCODER_JSON}: the identity has the dimension {dimension}, the architecture \
                 has the dimension {}",
                manifest.arch.dimension
            )));
        }

        // Exactly the files of the description, each a plain file of the recorded size.
        let files = manifest.files.list();
        let entries = fs::read_dir(dir).map_err(|error| io_failure("listing", dir, &error))?;
        for entry in entries {
            let entry = entry.map_err(|error| io_failure("listing", dir, &error))?;
            let entry_name = entry.file_name();
            let known =
                entry_name == ENCODER_JSON || files.iter().any(|file| entry_name == file.name);
            if !known {
                return Err(refused(format!(
                    "it holds `{}`, which {ENCODER_JSON} does not list; a package holds its \
                     own files only",
                    entry_name.to_string_lossy()
                )));
            }
        }
        for file in &files {
            let found = file_metadata(dir, file.name)?;
            if !found.file_type().is_file() {
                return Err(refused(format!("{} is not a plain file", file.name)));
            }
            if found.len() != file.bytes {
                return Err(refused(format!(
                    "{} has {} bytes, {ENCODER_JSON} records {}",
                    file.name,
                    found.len(),
                    file.bytes
                )));
            }
        }
        if !file_metadata(dir, ENCODER_JSON)?.file_type().is_file() {
            return Err(refused(format!("{ENCODER_JSON} is not a plain file")));
        }

        // The content of every file against its recorded hash. The table and the model
        // are read once and used from the bytes that were hashed.
        let altered = |file: &PackageFile, found: &str| {
            refused(format!(
                "{}: its SHA-256 is {found}, {ENCODER_JSON} records {}; the file was altered",
                file.name, file.sha256
            ))
        };
        let mut table_bytes = Vec::new();
        let mut model_bytes = Vec::new();
        for file in &files {
            let found = match file.name {
                TABLE_FILE => {
                    table_bytes = read_file(dir, file.name)?;
                    hex(&Sha256::digest(&table_bytes))
                }
                MODEL_INT8_FILE => {
                    model_bytes = read_file(dir, file.name)?;
                    hex(&Sha256::digest(&model_bytes))
                }
                _ => sha256_of(&dir.join(file.name))?,
            };
            if found != file.sha256 {
                return Err(altered(file, &found));
            }
        }

        // The revision, from the files and the description.
        let recomputed = Self::revision_of(
            &manifest.arch,
            manifest.input_mode,
            &table_bytes,
            &model_bytes,
        );
        if recomputed != *revision {
            return Err(refused(format!(
                "{ENCODER_JSON} records the revision {revision}, but the model, the table, the \
                 architecture and the input mode `{}` give {recomputed}; the description was \
                 altered or does not belong to these files",
                manifest.input_mode.as_str()
            )));
        }

        // What the description says about the model, against the model.
        let model = interface_of(&model_bytes, &manifest.arch).map_err(refused)?;
        drop(model_bytes);
        let expected = manifest.clone().with_model(&model);
        if expected.to_bytes()? != manifest_bytes {
            // The first statement about the model that is not the model's own.
            let stated_and_read = [
                (
                    "the input",
                    manifest.model.input.to_string(),
                    expected.model.input.to_string(),
                ),
                (
                    "the output",
                    manifest.model.output.to_string(),
                    expected.model.output.to_string(),
                ),
                (
                    "the quantized input",
                    manifest.quantization.input.to_string(),
                    expected.quantization.input.to_string(),
                ),
                (
                    "the quantized output",
                    manifest.quantization.output.to_string(),
                    expected.quantization.output.to_string(),
                ),
            ];
            if expected != manifest {
                let (what, stated, read) = stated_and_read
                    .iter()
                    .find(|(_, stated, read)| stated != read)
                    .unwrap_or(&stated_and_read[0]);
                return Err(refused(format!(
                    "{ENCODER_JSON} states {what} as {stated}, but in {MODEL_INT8_FILE} it is \
                     {read}; the description was altered or does not belong to this model"
                )));
            }
            return Err(refused(format!(
                "{ENCODER_JSON} is not byte for byte the file this tool writes for its \
                 content; it was edited or written by something else"
            )));
        }

        let table = table_of(&table_bytes, &manifest.arch).map_err(|error| match error {
            L2dError::Refused { reason } => refused(reason),
            other => other,
        })?;
        drop(table_bytes);
        let codec = ByteCodec::new(manifest.arch.input, table, manifest.input_mode)?;
        Ok(Self {
            dir: dir.to_path_buf(),
            identity: EncoderIdentity {
                name: manifest.identity.name,
                revision: manifest.identity.revision,
                dimension: manifest.identity.dimension,
            },
            arch: manifest.arch,
            model,
            codec,
            files,
        })
    }
}
