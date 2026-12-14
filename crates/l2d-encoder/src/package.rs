//! The encoder as it lies on disk: the package directory, its revision and its
//! verification (task 2.4; requirements 3.3, 3.7, 10.3, 10.5).
//!
//! # Layout
//!
//! A package is one directory directly below `models/encoders/` of the project, named
//! `<name>-<first 12 characters of the revision>`, and it holds exactly these files:
//!
//! | File | Content | In the revision |
//! |------|---------|-----------------|
//! | `encoder.json` | identity, architecture, input mode, the model's interface, file sizes and hashes | describes it |
//! | `model.int8.onnx` | the 8-bit model that runs on the NPU | yes |
//! | `table.bin` | the byte table ([`ByteTable`]) | yes |
//! | `training-record.json` | how the encoder was made; any JSON | no |
//! | `model.f32.onnx` | the float model the 8-bit one was quantized from; optional | no |
//!
//! The float model is kept when the maker has one, as the source of the 8-bit model. The
//! tool never runs it (the encoder runs on the NPU only), so it is optional, it is not
//! part of the revision, and nothing reads it but the hash check.
//!
//! # The revision
//!
//! The first 40 characters of the lower-case hexadecimal SHA-256 over these bytes, in
//! this order ([`EncoderPackage::revision_of`]):
//!
//! 1. the 22 bytes of [`REVISION_DOMAIN`], `l2d-encoder-package/1` and a line feed;
//! 2. `input_bytes`, `channels` and `batch` of the input architecture and the output
//!    dimension, each as a 32-bit unsigned integer, little-endian (16 bytes);
//! 3. the name of the input mode (`whole` or `payload`): its length in bytes as a 64-bit
//!    unsigned integer, little-endian, then its ASCII bytes;
//! 4. `table.bin`: its length in bytes as a 64-bit unsigned integer, little-endian, then
//!    its bytes;
//! 5. `model.int8.onnx`: its length the same way, then its bytes.
//!
//! So two packages share a revision only when the same model reads the same table over
//! the same part of a text in the same shape: they give the same vector for every text.
//! The name, the training record, the float model and the times of the files are not
//! hashed. What `encoder.json` says about the model (tensor names, shapes, element
//! types, quantization) is not hashed either: it is read from the model file, which is.
//!
//! The `/1` in the first line stands for everything in the tool's code that shapes a
//! vector and is not among the hashed bytes: the padding byte (0), the truncation rule
//! (the first `input_bytes` bytes of the part the mode selects), how a NUL byte in a text
//! is read (as padding), the layout of the input tensor
//! (`x[n, c, 0, t] = table[byte[n, t]][c]`), and the L2 normalisation of the output after
//! the graph (task 2.6). A change to any of them gives other vectors from the same
//! files, so it must raise that number, which changes every revision. If the tool ever
//! feeds quantized 8-bit input to the model itself (task 2.12), its rounding rule joins
//! this list.
//!
//! # Verification
//!
//! [`EncoderPackage::open`] checks, before it hands anything out and without writing:
//! the place (directly below the project's `models/encoders/`, no `..` step, not through
//! a link), that every file is there and nothing else is, each file's size and SHA-256
//! against `encoder.json`, the revision recomputed from the files against the stored one
//! and against the directory name, what `encoder.json` says about the model against the
//! model file, and that `encoder.json` is byte for byte what this tool writes for its
//! content. One altered byte anywhere is a refusal that names the file.
//!
//! # Writing
//!
//! [`EncoderPackage::write`] writes the files into a temporary sibling directory
//! (`.<name>-<rev12>.writing-<process>-<count>`), each file synced, `encoder.json` last,
//! and renames the directory into place. A package directory therefore appears complete
//! or not at all, and an existing package is never written into: the same package again
//! is found and returned, the same encoder with another training record is found,
//! returned and reported as such ([`WriteOutcome`]), and anything else in the place is a
//! refusal. A process that dies on the way leaves its temporary directory behind; it
//! does not open as a package, it is not removed by a later write (it could belong to a
//! process that is still writing), and a later write whose temporary name is taken by
//! such a leftover takes the next count.

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use l2d_core::{EncoderIdentity, L2dError, MemoryBudget};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::codec::{ByteCodec, InputMode};
use crate::onnx::{ModelInterface, QuantSpec, TensorSpec};

// Named by intra-doc links only.
#[cfg(doc)]
use crate::codec::ByteTable;
#[cfg(doc)]
use crate::runtime::sha256_of;

mod architecture;
mod writing;

// The modules that implement EncoderPackage are declared in its original method order.
mod opening;

mod contents;

mod package_files;
#[cfg(test)]
mod tests;

pub use architecture::EncoderArch;
pub use writing::{WriteOutcome, WrittenPackage};

#[cfg(test)]
use l2d_core::ProjectPaths;
#[cfg(test)]
use writing::Progress;

/// The description of a package.
pub const ENCODER_JSON: &str = "encoder.json";
/// The 8-bit model.
pub const MODEL_INT8_FILE: &str = "model.int8.onnx";
/// The byte table.
pub const TABLE_FILE: &str = "table.bin";
/// The record of how the encoder was made.
pub const TRAINING_RECORD_FILE: &str = "training-record.json";
/// The float model, when the package has one.
pub const MODEL_F32_FILE: &str = "model.f32.onnx";

/// The format number of `encoder.json` this tool writes and reads.
pub const FORMAT: u32 = 1;
/// The kind `encoder.json` states.
pub const KIND: &str = "l2d-encoder";
/// The first bytes the revision is hashed over (see the module documentation).
pub const REVISION_DOMAIN: &[u8] = b"l2d-encoder-package/1\n";
/// The length of a revision in characters.
pub const REVISION_CHARS: usize = 40;
/// The longest encoder name in bytes.
pub const MAX_NAME_BYTES: usize = 64;
/// The largest output dimension an architecture may state.
pub const MAX_DIMENSION: u16 = 4_096;
/// The largest `encoder.json` that is read (the tool writes about 1.5 KiB).
pub const MAX_ENCODER_JSON_BYTES: u64 = 1024 * 1024;

/// The buffer a file is hashed through when it is not kept ([`sha256_of`]).
const HASH_BUFFER_BYTES: u64 = 1024 * 1024;
/// Memory of an open besides the files: paths, the parsed description, and what the
/// model reader keeps, which has a ceiling of its own (under 200 KiB: at most 256 graph
/// inputs and outputs each with at most 8 dimensions; nodes and initializers are not
/// kept, see [`crate::onnx`]).
const OPEN_FIXED_BYTES: u64 = 256 * 1024;
/// How many temporary names a write tries before it gives up.
const TEMPORARY_TRIES: u32 = 64;
const OPERATION: &str = "opening the encoder package";

/// What a package is written from. The bytes are the caller's; nothing is read from disk.
#[derive(Debug, Clone, Copy)]
pub struct PackageParts<'a> {
    /// 1 to [`MAX_NAME_BYTES`] letters, digits, `.`, `_` or `-`, not starting with a dot.
    pub name: &'a str,
    pub arch: EncoderArch,
    /// The part of a text the model was fitted on. There is no default.
    pub input_mode: InputMode,
    /// The 8-bit model (see [`crate::onnx`] for the form it must have).
    pub model_int8: &'a [u8],
    /// The byte table file ([`ByteTable`]).
    pub table: &'a [u8],
    /// The training record; any JSON.
    pub training_record: &'a [u8],
    /// The float model, when there is one.
    pub model_f32: Option<&'a [u8]>,
}

/// A file of a package as `encoder.json` records it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PackageFile {
    pub name: &'static str,
    pub bytes: u64,
    /// Lower-case hexadecimal SHA-256.
    pub sha256: String,
}

/// An encoder package that was verified when it was opened.
///
/// It holds the small things (identity, architecture, the model's interface, the list of
/// files with their hashes, the directory path) and the codec with the byte table. It
/// does not hold the model: [`EncoderPackage::model_path`] names the file and
/// [`EncoderPackage::read_model`] reads it again, verified.
#[derive(Debug, Clone)]
pub struct EncoderPackage {
    dir: PathBuf,
    identity: EncoderIdentity,
    arch: EncoderArch,
    model: ModelInterface,
    codec: ByteCodec,
    files: Vec<PackageFile>,
}

// ---------------------------------------------------------------------------------------
// encoder.json

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Manifest {
    format: u32,
    kind: String,
    identity: Identity,
    arch: EncoderArch,
    input_mode: InputMode,
    model: ModelTensors,
    quantization: Quantization,
    files: Files,
}

/// [`EncoderIdentity`] with unknown fields refused.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Identity {
    name: String,
    revision: String,
    dimension: u16,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct ModelTensors {
    input: TensorSpec,
    output: TensorSpec,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Quantization {
    input: QuantSpec,
    output: QuantSpec,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Files {
    #[serde(rename = "model.int8.onnx")]
    model_int8: FileEntry,
    #[serde(rename = "table.bin")]
    table: FileEntry,
    #[serde(rename = "training-record.json")]
    training_record: FileEntry,
    #[serde(
        rename = "model.f32.onnx",
        default,
        skip_serializing_if = "Option::is_none"
    )]
    model_f32: Option<FileEntry>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct FileEntry {
    bytes: u64,
    sha256: String,
}

/// The first look at `encoder.json`: only what tells whether the rest can be read.
#[derive(Deserialize)]
struct ManifestHead {
    format: Option<serde_json::Value>,
    kind: Option<serde_json::Value>,
}

impl FileEntry {
    fn of(bytes: &[u8]) -> Self {
        Self {
            bytes: bytes.len() as u64,
            sha256: hex(&Sha256::digest(bytes)),
        }
    }
}

impl Files {
    /// The files in the order they are listed and written.
    fn list(&self) -> Vec<PackageFile> {
        let entry = |name: &'static str, entry: &FileEntry| PackageFile {
            name,
            bytes: entry.bytes,
            sha256: entry.sha256.clone(),
        };
        let mut list = vec![
            entry(MODEL_INT8_FILE, &self.model_int8),
            entry(TABLE_FILE, &self.table),
            entry(TRAINING_RECORD_FILE, &self.training_record),
        ];
        if let Some(float) = &self.model_f32 {
            list.push(entry(MODEL_F32_FILE, float));
        }
        list
    }
}

impl Manifest {
    /// The bytes of `encoder.json`: indented JSON in the order of the fields, one line
    /// feed at the end.
    fn to_bytes(&self) -> Result<Vec<u8>, L2dError> {
        let mut bytes = serde_json::to_vec_pretty(self).map_err(|error| L2dError::Runtime {
            detail: format!("writing {ENCODER_JSON}: {error}"),
        })?;
        bytes.push(b'\n');
        Ok(bytes)
    }

    fn with_model(mut self, model: &ModelInterface) -> Self {
        self.model = ModelTensors {
            input: model.input.clone(),
            output: model.output.clone(),
        };
        self.quantization = Quantization {
            input: model.input_quantization.clone(),
            output: model.output_quantization.clone(),
        };
        self
    }
}

// ---------------------------------------------------------------------------------------
// Helpers

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|byte| format!("{byte:02x}")).collect()
}

fn io_failure(doing: &str, path: &Path, error: &std::io::Error) -> L2dError {
    L2dError::Runtime {
        detail: format!("{doing} {} failed: {error}", path.display()),
    }
}

fn not_a_package(dir: &Path, why: impl std::fmt::Display) -> L2dError {
    L2dError::Refused {
        reason: format!(
            "{} does not hold a usable encoder package: {why}",
            dir.display()
        ),
    }
}

/// The rule of the baseline scorer and the calibration for names.
fn usable_name(name: &str) -> bool {
    !name.is_empty()
        && name.len() <= MAX_NAME_BYTES
        && !name.starts_with('.')
        && name
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'.' | b'_' | b'-'))
}

fn is_revision(revision: &str) -> bool {
    revision.len() == REVISION_CHARS
        && revision
            .bytes()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
}

/// Makes the temporary sibling directory of a write,
/// `.<stem>.writing-<process id>-<count>`. A name that is taken (the leftover of an
/// interrupted write of a process that had this process id) is passed over for the next
/// count, [`TEMPORARY_TRIES`] times at most. The baseline scorer and the calibration
/// name their temporary directories by the same scheme, without the retry.
fn create_temporary(encoders: &Path, stem: &str, counter: &AtomicU64) -> Result<PathBuf, L2dError> {
    let mut taken = Vec::new();
    for _ in 0..TEMPORARY_TRIES {
        let temporary = encoders.join(format!(
            ".{stem}.writing-{}-{}",
            std::process::id(),
            counter.fetch_add(1, Ordering::Relaxed)
        ));
        match fs::create_dir(&temporary) {
            Ok(()) => return Ok(temporary),
            Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => {
                taken.push(temporary);
            }
            Err(error) => return Err(io_failure("creating", &temporary, &error)),
        }
    }
    Err(L2dError::Runtime {
        detail: format!(
            "no temporary directory could be made in {}: the {TEMPORARY_TRIES} names from {} \
             to {} are taken, by what interrupted writes left behind; remove the \
             `.{stem}.writing-*` directories there when no other write is running",
            encoders.display(),
            taken
                .first()
                .map(|path| path.display().to_string())
                .unwrap_or_default(),
            taken
                .last()
                .map(|path| path.display().to_string())
                .unwrap_or_default(),
        ),
    })
}

/// Which memory check an open runs.
enum Budget<'b> {
    /// The budget is observed now, with the default settings.
    Observe,
    Given(&'b MemoryBudget),
    /// No check: the caller holds the same bytes already (a write).
    Unchecked,
}
