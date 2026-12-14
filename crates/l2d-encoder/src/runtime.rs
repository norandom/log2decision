//! The AMD runtime files: what must be in the runtime directory, and the check that it is.
//!
//! The check runs before anything of the runtime is loaded. That order is not a courtesy:
//! with `dyn_dispatch_core.dll` missing the process ends with an access violation while
//! the provider is registered, and no error comes back (task 2.2).
//!
//! # What is expected
//!
//! A manifest is a tracked file, `runtime/ryzenai-<release>.<source>.manifest.json`,
//! compiled into the tool: the release, where its files come from, and for each file its
//! name, size, SHA-256 and file version. The release is AMD Ryzen AI 1.9.0: the feature
//! `ryzenai-1-9` of this crate, on by default, which also sets the API level `ort` asks
//! the runtime for (`api-30` for the ONNX Runtime 1.30 of that release). The manifests of
//! no other release are compiled in. The manifest is compiled in because the tool is built for one
//! release, and because the runtime directory may lie outside the project
//! ([`l2d_core::paths::RUNTIME_DIR_VARIABLE`]), where no tracked file is at hand.
//!
//! A release can have a manifest per source: AMD ships the builds of release 1.9.0 in its
//! wheel and in its NuGet package, signed separately, so the two hold files of the same
//! names and sizes and other hashes. A directory must match one manifest of the built
//! release with all its files ([`RuntimeFiles::source`] says which); a directory with
//! files of both is refused as a mix.
//!
//! # The record in the directory
//!
//! [`RECEIPT_FILE`] in the runtime directory records what was verified there: the release
//! and for each file its size, SHA-256 and modification time. It is written by the
//! provisioning step (`tools/runtime/provision.py`), which also records where the files
//! came from, or by this check after it hashed every file of a directory that had no
//! record (marked `"written_by": "check"`, with no source). The check treats the two
//! alike: it reads the release and the modification times and trusts none of the hashes.
//!
//! # What is checked when
//!
//! The rule: a file is trusted without hashing only when a record says it was hashed
//! with this modification time.
//!
//! Always ([`CheckDepth::Fast`]; measured 0.3 to 2.2 ms on the reference host when a record
//! is there, 0.84 s for the one start that hashes and writes it):
//! - the directory exists;
//! - the record, if there is one, has a known format and names the expected release (a
//!   record that cannot be read at all is treated as no record and replaced);
//! - every file of the manifest is present, is a file and has the expected size;
//! - no other DLL is in the directory;
//! - a file whose modification time differs from the record, that the record does not
//!   name, or that the record has with another size or SHA-256 than the manifest (a
//!   directory verified against another source of the release), is hashed; when it is right the record is brought up to date (the file's new
//!   time, and a note `reverified` saying that this check did it and when), so that the
//!   start after it is fast again. Who wrote the record and where the files came from
//!   stay as they were;
//! - without a record every file is hashed, and when all are right the record is written,
//!   so that the next start is fast. If it cannot be written (a directory that is not
//!   writable), every start hashes, and [`RuntimeFiles::record`] says so.
//!
//! On request ([`CheckDepth::Full`]): the SHA-256 of every file, record or not. Hashing
//! the 714 MB of release 1.9.0 takes 0.7 to 0.9 s (about 1 GB/s with the files in the file
//! cache; 24 s when `sha2` is compiled without optimization, which is why the workspace
//! optimizes it in debug builds too).
//!
//! So a directory filled by hand, for example from a package that has files of the same
//! names and sizes but other content, is refused at its first use. Not found by the fast
//! check: a replacement of the same size whose modification time was set back to the
//! recorded one, and a record written by hand; the full check finds both.
use std::path::{Path, PathBuf};
use std::sync::LazyLock;

use l2d_core::L2dError;
use serde::{Deserialize, Serialize};

mod file_checks;
mod receipt;
mod verification;

pub use file_checks::{file_version, sha256_of};
pub use receipt::{RecordRefresh, RecordState};

/// The record of what was verified in the runtime directory, written by the provisioning
/// step or by the check.
pub const RECEIPT_FILE: &str = "provisioned.json";

/// The manifest format this build reads.
pub const MANIFEST_FORMAT: u32 = 1;

/// The format of the record this build reads and writes.
pub const RECEIPT_FORMAT: u32 = 1;

/// How to fill the runtime directory, for messages.
const PROVISION_HINT: &str = "see runtime/README.md (uv run --project tools/runtime python \
                              tools/runtime/provision.py)";

/// One required file of a release.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ManifestFile {
    /// File name inside the runtime directory.
    pub name: String,
    pub bytes: u64,
    /// Lower-case hexadecimal SHA-256 of the file.
    pub sha256: String,
    /// The file version the DLL reports in its version resource.
    pub version: String,
}

/// Where the files of a release come from. Which package that is depends on the kind:
/// AMD's wheel on its release-specific package index (`wheel`), or AMD's NuGet package
/// inside the ZIP AMD publishes (`nuget`). The two hold different builds of the same
/// files, so a manifest is for one of them.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ManifestSource {
    /// `wheel` or `nuget`.
    pub kind: String,
    /// The package that carries the files, and its version.
    pub package: String,
    pub version: String,
    /// Directory inside the package that holds the files.
    pub directory: String,
    /// What else names the source. For `wheel`: `index` (AMD's index) and `wheel` (the
    /// file name there). For `nuget`: `archive` (the ZIP as AMD names it), `nupkg` (the
    /// package inside it) and `nupkg_sha256`.
    #[serde(flatten)]
    pub detail: std::collections::BTreeMap<String, String>,
}
/// The required runtime files of one AMD Ryzen AI release.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RuntimeManifest {
    pub format: u32,
    /// The Ryzen AI release, for example `1.9.0`.
    pub release: String,
    /// The ONNX Runtime version of that release, for example `1.30.0`.
    pub onnxruntime: String,
    pub source: ManifestSource,
    /// The files, the library `ort` loads first.
    pub files: Vec<ManifestFile>,
}

// The release the tool is built for is AMD Ryzen AI 1.9.0: the feature `ryzenai-1-9` of
// this crate, on by default (`crates/l2d-encoder/Cargo.toml`), which also sets the API
// level `ort` asks the runtime for. A build without it has no release.
#[cfg(not(feature = "ryzenai-1-9"))]
compile_error!(
    "the feature `ryzenai-1-9` of l2d-encoder is not enabled: it is the release of the AMD \
     runtime the tool is built for (do not switch the default features of l2d-encoder off)"
);

/// The tracked manifests, compiled in. A manifest is for one release from one source:
/// AMD ships the same builds in its wheel and in its NuGet package, signed separately, so
/// the files of the two have the same sizes and other hashes. A runtime directory must
/// match one of them.
const WHEEL_1_9_0: &str = include_str!("../../../runtime/ryzenai-1.9.0.wheel.manifest.json");
const NUGET_1_9_0: &str = include_str!("../../../runtime/ryzenai-1.9.0.nuget.manifest.json");

const BUILT_MANIFESTS: &[&str] = &[WHEEL_1_9_0, NUGET_1_9_0];

fn compiled_in(texts: &[&str]) -> Vec<RuntimeManifest> {
    texts
        .iter()
        .map(|text| {
            RuntimeManifest::parse(text).unwrap_or_else(|error| {
                panic!("a compiled-in runtime manifest is unusable: {error}")
            })
        })
        .collect()
}

static BUILT: LazyLock<Vec<RuntimeManifest>> = LazyLock::new(|| compiled_in(BUILT_MANIFESTS));

/// Whether `name` is a plain file name that can only mean a file of that name in the
/// runtime directory: no directory part, none of the characters Windows gives a meaning
/// in a path (a colon would address a stream of another file), no trailing dot or space
/// (Windows drops them), and not a device name such as `CON` or `NUL`, with or without an
/// extension.
pub fn is_plain_file_name(name: &str) -> bool {
    const RESERVED: &[&str] = &[
        "CON", "PRN", "AUX", "NUL", "COM1", "COM2", "COM3", "COM4", "COM5", "COM6", "COM7", "COM8",
        "COM9", "LPT1", "LPT2", "LPT3", "LPT4", "LPT5", "LPT6", "LPT7", "LPT8", "LPT9",
    ];
    let stem = name.split('.').next().unwrap_or_default().trim_end();
    !name.is_empty()
        && name != "."
        && name != ".."
        && !name.ends_with(['.', ' '])
        && !name
            .chars()
            .any(|c| c.is_control() || r#"<>:"/\|?*"#.contains(c))
        && !RESERVED
            .iter()
            .any(|reserved| stem.eq_ignore_ascii_case(reserved))
}

impl RuntimeManifest {
    /// The manifests of the release this build of the tool is for, one per source. A
    /// runtime directory must match one of them, with all its files.
    pub fn built() -> &'static [RuntimeManifest] {
        &BUILT
    }

    /// The first manifest of the built release (for 1.9.0 the wheel's): its release, its
    /// ONNX Runtime version and its file names and sizes are those of every source of
    /// the release; its hashes are that source's only.
    pub fn expected() -> &'static RuntimeManifest {
        &BUILT[0]
    }
    /// Reads a manifest and refuses one this build cannot rely on.
    pub fn parse(text: &str) -> Result<Self, L2dError> {
        let invalid = |detail: String| L2dError::InvalidInput {
            detail: format!("runtime manifest: {detail}"),
        };
        let manifest: RuntimeManifest =
            serde_json::from_str(text).map_err(|error| invalid(error.to_string()))?;
        if manifest.format != MANIFEST_FORMAT {
            return Err(invalid(format!(
                "format {} is not the format {MANIFEST_FORMAT} this build reads",
                manifest.format
            )));
        }
        if manifest.files.is_empty() {
            return Err(invalid("it names no file".into()));
        }
        for (index, file) in manifest.files.iter().enumerate() {
            if !is_plain_file_name(&file.name) {
                return Err(invalid(format!("{:?} is not a plain file name", file.name)));
            }
            let is_digest = file.sha256.len() == 64
                && file
                    .sha256
                    .bytes()
                    .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte));
            if !is_digest {
                return Err(invalid(format!(
                    "the SHA-256 of {} is not 64 lower-case hexadecimal digits",
                    file.name
                )));
            }
            if manifest.files[..index]
                .iter()
                .any(|earlier| earlier.name.eq_ignore_ascii_case(&file.name))
            {
                return Err(invalid(format!("{} is named twice", file.name)));
            }
        }
        Ok(manifest)
    }

    /// Sum of the file sizes.
    pub fn total_bytes(&self) -> u64 {
        self.files.iter().map(|file| file.bytes).sum()
    }

    fn release_text(&self) -> String {
        format!(
            "AMD Ryzen AI {} (ONNX Runtime {})",
            self.release, self.onnxruntime
        )
    }
}

/// How much of the runtime directory is verified.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CheckDepth {
    /// Presence, sizes, no stray DLL, the release of the record; a hash only for files
    /// that changed since the record was written, and for all files when there is no
    /// record (which is then written). For every start of the tool.
    Fast,
    /// As `Fast`, and the SHA-256 of every file. For `l2d runtime check` and after the
    /// files were placed.
    Full,
}

/// A runtime directory that passed the check.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RuntimeFiles {
    /// The directory, as it was given.
    pub dir: PathBuf,
    /// The Ryzen AI release of the files.
    pub release: String,
    /// The ONNX Runtime version of the files.
    pub onnxruntime: String,
    /// File name of the library `ort` is initialised from: the manifest's first file.
    pub library: String,
    /// The source whose manifest the directory matched: `wheel` or `nuget`.
    pub source: String,
    /// The record of the directory ([`RECEIPT_FILE`]): found, written now, or not writable.
    pub record: RecordState,
    /// Whether this check brought a record it found up to date.
    pub refresh: RecordRefresh,
    /// The files whose SHA-256 was computed and found right, in manifest order.
    pub hashed: Vec<String>,
}

/// The record in the directory; only what the check uses is read.
#[derive(Debug, Deserialize)]
struct Receipt {
    release: String,
    onnxruntime: String,
    /// `provisioning` or `check`; a record without it is the provisioning step's.
    #[serde(default)]
    written_by: Option<String>,
    files: Vec<ReceiptFile>,
    /// The whole record as it was read, so that a refresh keeps what it does not change:
    /// who wrote it and where the files came from.
    #[serde(skip)]
    whole: serde_json::Value,
}

#[derive(Debug, Deserialize)]
struct ReceiptFile {
    name: String,
    modified_unix_ns: u64,
    /// What was verified under that modification time. A record without them (or with
    /// those of another source of the release) does not make a file trusted.
    #[serde(default)]
    bytes: Option<u64>,
    #[serde(default)]
    sha256: Option<String>,
}

/// What `provisioned.json` of a directory gave.
enum ReceiptRead {
    None,
    Found(Box<Receipt>),
    /// It is there but is not a record (not JSON, not the shape of one): the reason.
    /// Treated as no record, and replaced.
    Unreadable(String),
    /// It is there but could not be opened just now (in use, access denied, a folder):
    /// the reason. Nothing is trusted, and it is left as it is.
    Unavailable(String),
}

/// The record of `dir`, whoever wrote it. A record of another release is a refusal that
/// names both, and so is a record of another format: both can be read and say that the
/// directory is not for this build. A record that cannot be read at all (not JSON, not
/// the shape of a record, not a readable file) is reported as such and treated as no
/// record by the caller.
fn read_receipt(manifest: &RuntimeManifest, dir: &Path) -> Result<ReceiptRead, L2dError> {
    let path = dir.join(RECEIPT_FILE);
    let unreadable = |error: &dyn std::fmt::Display| {
        ReceiptRead::Unreadable(format!("{} cannot be read: {error}", path.display()))
    };
    let text = match std::fs::read_to_string(&path) {
        Ok(text) => text,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
            return Ok(ReceiptRead::None);
        }
        // Not valid UTF-8 is content that is not a record; any other failure is about
        // opening the file, not about what it holds.
        Err(error) if error.kind() == std::io::ErrorKind::InvalidData => {
            return Ok(unreadable(&error));
        }
        Err(error) => {
            return Ok(ReceiptRead::Unavailable(format!(
                "{} cannot be opened: {error}",
                path.display()
            )));
        }
    };
    let whole: serde_json::Value = match serde_json::from_str(&text) {
        Ok(whole) => whole,
        Err(error) => return Ok(unreadable(&error)),
    };
    // The format is looked at before the shape: a record of a later format need not have
    // the shape this build knows, and must not be replaced by this build.
    match whole.get("format").and_then(|format| format.as_u64()) {
        Some(format) if format == u64::from(RECEIPT_FORMAT) => {}
        Some(format) => {
            return Err(L2dError::Refused {
                reason: format!(
                    "the record {} has format {format}, this build of l2d reads format \
                     {RECEIPT_FORMAT}; remove it to have the files verified again, or \
                     provision again ({PROVISION_HINT})",
                    path.display()
                ),
            });
        }
        None => return Ok(unreadable(&"it states no format")),
    }
    let mut receipt: Receipt = match serde_json::from_value(whole.clone()) {
        Ok(receipt) => receipt,
        Err(error) => return Ok(unreadable(&error)),
    };
    receipt.whole = whole;
    if receipt.release != manifest.release || receipt.onnxruntime != manifest.onnxruntime {
        return Err(L2dError::Refused {
            reason: format!(
                "the runtime directory {} was verified as AMD Ryzen AI {} (ONNX Runtime {}) \
                 according to its record, this build of l2d expects {}; the two are not \
                 mixed ({PROVISION_HINT})",
                dir.display(),
                receipt.release,
                receipt.onnxruntime,
                manifest.release_text()
            ),
        });
    }
    Ok(ReceiptRead::Found(Box::new(receipt)))
}
