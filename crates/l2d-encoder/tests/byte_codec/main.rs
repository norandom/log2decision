//! `ByteCodec` (task 2.5): a text becomes the model's input, with its flags.
//!
//! The decisive test holds the Rust mapping to the Python mapping the model was trained
//! with (`tools/science/l2dsci.py`: `byte_ids`, `table_input`, and the padding of the
//! last batch in `onnx_vectors`), bit for bit. The expected values are in
//! `tests/fixtures/byte-codec-expected.json`, written by `tools/science/codec_fixture.py`
//! with that code and the published byte table of the science gate; a copy of the table
//! (65,536 bytes, the same SHA-256) is `tests/fixtures/science-2.1.table.bin`. To
//! regenerate, from `tools\science`:
//!
//! ```text
//! uv run python codec_fixture.py D:\Source\log2decision\models\science-2.1 ..\..\crates\l2d-encoder\tests\fixtures
//! ```
//!
//! The fixture holds, per text and input mode, the byte ids, the truncation flag and the
//! SHA-256 of the float input; the tests compare the ids, the flag and the hash of the
//! codec's output, and also compute the input from the table file by the formula of the
//! 2.1 note, independently of the codec.

use std::path::{Path, PathBuf};

use l2d_core::L2dError;
use l2d_encoder::codec::{BYTE_VALUES, PAD_BYTE};
use l2d_encoder::{ByteCodec, ByteTable, InputArch, InputBatch, InputMode, TextInput};
use serde::Deserialize;
use sha2::{Digest, Sha256};

mod batches;
mod input_modes;
mod python_mapping;
mod table_architecture;
mod truncation;

/// SHA-256 of the published table `split17-f0-s0-strip-bce-norm-unit.table.bin` (2.1 notes).
const TABLE_SHA256: &str = "f90c5f6812989e6bd087a67ea72bf6d5f3600ed37a7899e623fce30ac65af58e";

#[derive(Deserialize)]
struct Expected {
    table_sha256: String,
    input_bytes: u32,
    channels: u32,
    batch: u32,
    pad_byte: u8,
    texts: Vec<NamedText>,
    modes: std::collections::BTreeMap<String, ExpectedMode>,
}

#[derive(Deserialize)]
struct NamedText {
    name: String,
    text: String,
}

#[derive(Deserialize)]
struct ExpectedMode {
    l2dsci_routing: String,
    rows: Vec<ExpectedRow>,
    batches: Vec<ExpectedBatch>,
}

#[derive(Deserialize)]
struct ExpectedRow {
    ids: String,
    truncated: bool,
    input_sha256: String,
}

#[derive(Deserialize)]
struct ExpectedBatch {
    rows: usize,
    sha256: String,
}

fn fixture(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures")
        .join(name)
}

fn expected() -> Expected {
    let text = std::fs::read_to_string(fixture("byte-codec-expected.json")).unwrap();
    serde_json::from_str(&text).unwrap()
}

fn table_bytes() -> Vec<u8> {
    std::fs::read(fixture("science-2.1.table.bin")).unwrap()
}

fn science_table() -> ByteTable {
    ByteTable::from_le_bytes(&table_bytes(), &InputArch::V1).unwrap()
}

fn codec(mode: InputMode) -> ByteCodec {
    ByteCodec::new(InputArch::V1, science_table(), mode).unwrap()
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|byte| format!("{byte:02x}")).collect()
}

fn unhex(text: &str) -> Vec<u8> {
    (0..text.len() / 2)
        .map(|at| u8::from_str_radix(&text[2 * at..2 * at + 2], 16).unwrap())
        .collect()
}

/// SHA-256 of the values as little-endian 32-bit floats, in order.
fn sha256_of_values(values: &[f32]) -> String {
    let mut digest = Sha256::new();
    for value in values {
        digest.update(value.to_le_bytes());
    }
    hex(&digest.finalize())
}

fn bits(values: &[f32]) -> Vec<u32> {
    values.iter().map(|value| value.to_bits()).collect()
}

/// The input of one text by the formula of the 2.1 note, straight from the table file:
/// `x[c, 0, t] = table[ids[t]][c]`, the table being 256 rows of `channels` little-endian
/// float32 in byte order. Nothing of the codec is used.
fn input_by_formula(table_file: &[u8], ids: &[u8], channels: usize) -> Vec<f32> {
    let length = ids.len();
    let mut out = vec![0.0f32; channels * length];
    for (t, &id) in ids.iter().enumerate() {
        for c in 0..channels {
            let at = (id as usize * channels + c) * 4;
            out[c * length + t] = f32::from_le_bytes(table_file[at..at + 4].try_into().unwrap());
        }
    }
    out
}

fn refusal(result: Result<impl std::fmt::Debug, L2dError>) -> String {
    match result {
        Err(L2dError::Refused { reason }) => reason,
        other => panic!("expected a refusal, got {other:?}"),
    }
}
