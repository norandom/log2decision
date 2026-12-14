//! `RuntimeFiles::check` against temporary directories (task 2.3, requirements 4.3 and
//! 10.5), and on request against the real runtime directory with timings.

use std::path::{Path, PathBuf};
use std::time::{Duration, Instant, UNIX_EPOCH};

use l2d_core::{L2dError, ProjectPaths};
use l2d_encoder::runtime::{
    CheckDepth, ManifestFile, ManifestSource, RECEIPT_FILE, RecordRefresh, RecordState,
    RuntimeFiles, RuntimeManifest,
};
use sha2::{Digest, Sha256};

mod create_record;
mod file_refusals;
mod manifests;
mod read_record;
mod record_manifest;
mod refresh_record;
mod release_sources;
mod runtime_directory;

fn scratch(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "l2d-encoder-test-{}-runtime-{name}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn sha256_hex(bytes: &[u8]) -> String {
    Sha256::digest(bytes)
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect()
}

/// The three files of the test release, with their content.
const FILES: &[(&str, &[u8], &str)] = &[
    ("onnxruntime.dll", b"runtime of release two", "1.30.0"),
    ("provider.dll", b"the provider, a longer file", "2.0.0"),
    ("dispatch.dll", b"dispatch core", "2.0.0"),
];
const ALL: [&str; 3] = ["onnxruntime.dll", "provider.dll", "dispatch.dll"];
/// `provider.dll` with other content of the same length.
const ALTERED: &[u8] = b"the provider, a LONGER file";

fn manifest() -> RuntimeManifest {
    RuntimeManifest {
        format: 1,
        release: "2.0.0".into(),
        onnxruntime: "1.30.0".into(),
        source: ManifestSource {
            kind: "wheel".into(),
            package: "runtime-package".into(),
            version: "1.30.0".into(),
            directory: "onnxruntime/capi".into(),
            detail: [
                ("index", "https://example.invalid/2.0.0/simple/"),
                ("wheel", "runtime_package-1.30.0-py3-none-win_amd64.whl"),
            ]
            .into_iter()
            .map(|(key, value)| (key.to_string(), value.to_string()))
            .collect(),
        },
        files: FILES
            .iter()
            .map(|(name, content, version)| ManifestFile {
                name: (*name).into(),
                bytes: content.len() as u64,
                sha256: sha256_hex(content),
                version: (*version).into(),
            })
            .collect(),
    }
}

/// A directory that holds exactly the files of the test release, and no record.
fn complete(name: &str) -> PathBuf {
    let dir = scratch(name);
    for (file, content, _) in FILES {
        std::fs::write(dir.join(file), content).unwrap();
    }
    dir
}

fn modified_ns(path: &Path) -> u64 {
    let modified = std::fs::metadata(path).unwrap().modified().unwrap();
    modified.duration_since(UNIX_EPOCH).unwrap().as_nanos() as u64
}

fn set_modified(path: &Path, to: std::time::SystemTime) {
    let file = std::fs::OpenOptions::new().write(true).open(path).unwrap();
    file.set_modified(to).unwrap();
}

/// The record the provisioning step leaves in the directory, for the files as they are
/// on disk now.
fn write_provisioning_record(dir: &Path, release: &str, onnxruntime: &str) {
    let files: Vec<serde_json::Value> = FILES
        .iter()
        .map(|(name, content, _)| {
            serde_json::json!({
                "name": name,
                "bytes": content.len(),
                "sha256": sha256_hex(content),
                "modified_unix_ns": modified_ns(&dir.join(name)),
            })
        })
        .collect();
    let record = serde_json::json!({
        "format": 1,
        "release": release,
        "onnxruntime": onnxruntime,
        "written_by": "provisioning",
        "provisioned_utc": "2026-11-12T12:00:00Z",
        "source": { "package": "runtime-package", "version": "1.30.0",
                    "installed_from": "https://example.invalid/wheel.whl" },
        "files": files,
    });
    std::fs::write(
        dir.join(RECEIPT_FILE),
        serde_json::to_string_pretty(&record).unwrap(),
    )
    .unwrap();
}

fn read_record(dir: &Path) -> serde_json::Value {
    serde_json::from_str(&std::fs::read_to_string(dir.join(RECEIPT_FILE)).unwrap()).unwrap()
}

fn fast(dir: &Path) -> Result<RuntimeFiles, L2dError> {
    RuntimeFiles::check_against(&manifest(), dir, CheckDepth::Fast)
}

fn refusal(result: Result<RuntimeFiles, L2dError>) -> String {
    match result {
        Err(L2dError::Refused { reason }) => reason,
        other => panic!("expected a refusal, got {other:?}"),
    }
}

// Workspace paths and tracked manifests used by the manifest and runtime checks.
fn workspace_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("..").join("..")
}

/// The tracked manifest of a release from a source: `runtime/ryzenai-<release>.<kind>.manifest.json`.
fn tracked_manifest(release: &str, kind: &str) -> RuntimeManifest {
    let path = workspace_root()
        .join("runtime")
        .join(format!("ryzenai-{release}.{kind}.manifest.json"));
    let text = std::fs::read_to_string(&path)
        .unwrap_or_else(|error| panic!("reading {}: {error}", path.display()));
    RuntimeManifest::parse(&text).unwrap_or_else(|error| panic!("{}: {error}", path.display()))
}
