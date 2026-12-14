//! Shared by the tests of the encoder package (task 2.4): temporary projects and model
//! files small enough to write by hand.
//!
//! The model files are ONNX files in the shape the package asks for (one input that is
//! quantized first, one output that is dequantized last), written field by field in the
//! protobuf wire format. Nothing here runs a model.
#![allow(dead_code)]

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU32, Ordering};
use std::time::SystemTime;

use l2d_core::ProjectPaths;
use l2d_encoder::{EncoderArch, InputArch, InputMode, PackageParts};

mod model;

// Each test binary uses a different subset of the shared model fixtures.
#[allow(unused_imports)]
pub use model::{
    DOUBLE, FLOAT, INT8, Model, Storage, UINT8, byte_scalar, bytes_field, float_scalar,
    float_weights, node, value_info, varint, varint_field,
};

static PROJECTS: AtomicU32 = AtomicU32::new(0);

/// A project root in the temporary directory, removed when dropped.
pub struct Project {
    pub root: PathBuf,
}

impl Project {
    pub fn new(tag: &str) -> Self {
        let root = std::env::temp_dir().join(format!(
            "l2d-encoder-package-{tag}-{}-{}",
            std::process::id(),
            PROJECTS.fetch_add(1, Ordering::Relaxed)
        ));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).unwrap();
        Self { root }
    }

    pub fn paths(&self) -> ProjectPaths {
        ProjectPaths::new(&self.root)
    }
}

impl Drop for Project {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.root);
    }
}

/// Every entry below `dir` with its kind, size and modification time, sorted.
pub fn snapshot(dir: &Path) -> Vec<(PathBuf, bool, u64, SystemTime)> {
    fn walk(dir: &Path, base: &Path, found: &mut Vec<(PathBuf, bool, u64, SystemTime)>) {
        for entry in std::fs::read_dir(dir).unwrap() {
            let entry = entry.unwrap();
            let metadata = std::fs::symlink_metadata(entry.path()).unwrap();
            found.push((
                entry.path().strip_prefix(base).unwrap().to_path_buf(),
                metadata.is_dir(),
                if metadata.is_dir() { 0 } else { metadata.len() },
                metadata.modified().unwrap(),
            ));
            if metadata.is_dir() {
                walk(&entry.path(), base, found);
            }
        }
    }
    let mut found = Vec::new();
    if dir.is_dir() {
        walk(dir, dir, &mut found);
    }
    found.sort();
    found
}

/// Makes `link` a directory link to `target`: a symbolic link, or on Windows, where that
/// needs a privilege, a junction.
pub fn link_dir(link: &Path, target: &Path) {
    #[cfg(windows)]
    {
        if std::os::windows::fs::symlink_dir(target, link).is_ok() {
            return;
        }
        let made = std::process::Command::new("cmd")
            .args(["/C", "mklink", "/J"])
            .arg(link)
            .arg(target)
            .output()
            .unwrap();
        assert!(
            made.status.success(),
            "no directory link could be made: {}",
            String::from_utf8_lossy(&made.stderr)
        );
    }
    #[cfg(unix)]
    std::os::unix::fs::symlink(target, link).unwrap();
}

/// The architecture of [`Model::tiny`].
pub fn tiny_arch() -> EncoderArch {
    EncoderArch {
        input: InputArch {
            input_bytes: 8,
            channels: 3,
            batch: 2,
        },
        dimension: 4,
    }
}

/// A byte table for `channels` values per byte: row 0 zeros, the rest distinct.
pub fn table_bytes(channels: u32) -> Vec<u8> {
    let mut bytes = Vec::new();
    for byte in 0..256u32 {
        for channel in 0..channels {
            let value = if byte == 0 {
                0.0f32
            } else {
                (byte * channels + channel) as f32 / 1024.0 - 0.25
            };
            bytes.extend_from_slice(&value.to_le_bytes());
        }
    }
    bytes
}

/// Everything a package is written from, owned.
#[derive(Debug, Clone)]
pub struct Parts {
    pub name: String,
    pub arch: EncoderArch,
    pub input_mode: InputMode,
    pub model_int8: Vec<u8>,
    pub table: Vec<u8>,
    pub training_record: Vec<u8>,
    pub model_f32: Option<Vec<u8>>,
}

impl Parts {
    /// The tiny encoder in `payload` mode, with a float model next to it.
    pub fn tiny() -> Self {
        Self {
            name: "tiny".into(),
            arch: tiny_arch(),
            input_mode: InputMode::Payload,
            model_int8: Model::tiny().bytes(),
            table: table_bytes(3),
            training_record: br#"{"kind":"train","seed":7}"#.to_vec(),
            model_f32: Some(
                Model {
                    quantized: false,
                    ..Model::tiny()
                }
                .bytes(),
            ),
        }
    }

    /// The spike's 8-bit model (random weights, node for node the trained model's graph)
    /// with the science gate's byte table, as an encoder of architecture v1 in `payload`
    /// mode: the fixture of the session (task 2.6).
    pub fn spike() -> Self {
        Self {
            name: "spike".into(),
            arch: EncoderArch::V1,
            input_mode: InputMode::Payload,
            model_int8: std::fs::read(fixture("spike-enc-b32-int8.onnx")).unwrap(),
            table: std::fs::read(fixture("science-2.1.table.bin")).unwrap(),
            training_record: br#"{"kind":"spike"}"#.to_vec(),
            model_f32: None,
        }
    }

    pub fn parts(&self) -> PackageParts<'_> {
        PackageParts {
            name: &self.name,
            arch: self.arch,
            input_mode: self.input_mode,
            model_int8: &self.model_int8,
            table: &self.table,
            training_record: &self.training_record,
            model_f32: self.model_f32.as_deref(),
        }
    }
}

/// A file of the crate's test fixtures.
pub fn fixture(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures")
        .join(name)
}
