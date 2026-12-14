//! Task 2.4: the encoder package, its revision and its verification.
//!
//! Every test works in a project of its own in the temporary directory. No model is run:
//! a model file is only hashed and read for its interface.
//!
//! On request (reads the science gate's published files, which are not tracked):
//! `cargo test -p l2d-encoder --test encoder_package -- --ignored --nocapture`.

#[path = "../common/mod.rs"]
mod common;

use std::path::{Path, PathBuf};

use common::{Model, Parts, Project, fixture, link_dir, snapshot, table_bytes, tiny_arch};
use l2d_core::{L2dError, MemoryBudget, MemorySettings, ProjectPaths};
use l2d_encoder::package::{
    ENCODER_JSON, MODEL_F32_FILE, MODEL_INT8_FILE, REVISION_DOMAIN, TABLE_FILE,
    TRAINING_RECORD_FILE,
};
use l2d_encoder::{
    ByteCodec, ByteTable, EncoderArch, EncoderPackage, InputArch, InputMode, PackageParts,
    WriteOutcome,
};
use sha2::{Digest, Sha256};

mod existing_packages;
mod metadata_refusals;
mod model_directory;
mod model_reads;
mod review_file_format;
mod review_package_checks;
mod revision;
mod round_trip;
mod tampering;
mod write_refusals;

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|byte| format!("{byte:02x}")).collect()
}

/// Writes a package and returns it, whatever the outcome was.
fn write(paths: &ProjectPaths, parts: &PackageParts<'_>) -> Result<EncoderPackage, L2dError> {
    EncoderPackage::write(paths, parts).map(|written| written.package)
}

fn refusal(result: Result<EncoderPackage, L2dError>) -> String {
    match result {
        Err(L2dError::Refused { reason }) => reason,
        Err(other) => panic!("expected a refusal, got {other:?}"),
        Ok(package) => panic!("expected a refusal, got {}", package.identity()),
    }
}

fn missing(result: Result<EncoderPackage, L2dError>) -> (String, PathBuf) {
    match result {
        Err(L2dError::Missing { item, expected_at }) => (item, expected_at),
        Err(other) => panic!("expected a missing item, got {other:?}"),
        Ok(package) => panic!("expected a missing item, got {}", package.identity()),
    }
}

/// A project with the tiny package written into it.
fn written(tag: &str) -> (Project, ProjectPaths, Parts, EncoderPackage) {
    let project = Project::new(tag);
    let paths = project.paths();
    let parts = Parts::tiny();
    let package = write(&paths, &parts.parts()).unwrap();
    (project, paths, parts, package)
}

fn flip_bit(path: &Path, at: usize) {
    let mut bytes = std::fs::read(path).unwrap();
    bytes[at] ^= 0x01;
    std::fs::write(path, bytes).unwrap();
}

/// Rewrites `encoder.json` with one piece of text replaced by another.
fn edit_json(dir: &Path, from: &str, to: &str) {
    let path = dir.join(ENCODER_JSON);
    let text = std::fs::read_to_string(&path).unwrap();
    assert_eq!(
        text.matches(from).count(),
        1,
        "`{from}` must occur exactly once in:\n{text}"
    );
    std::fs::write(&path, text.replacen(from, to, 1)).unwrap();
}

// Shared with the first review round from the write refusals section.
fn write_error(parts: &Parts) -> L2dError {
    let project = Project::new("write-refused");
    let paths = project.paths();
    let error = write(&paths, &parts.parts()).unwrap_err();
    assert!(
        snapshot(&project.root)
            .iter()
            .all(|(_, is_dir, _, _)| *is_dir),
        "a refused write left a file behind"
    );
    assert!(
        !paths.encoders_dir().exists()
            || std::fs::read_dir(paths.encoders_dir()).unwrap().count() == 0,
        "a refused write left a directory behind"
    );
    error
}
