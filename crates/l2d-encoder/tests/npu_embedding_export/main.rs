//! Writes the vectors the NPU gives for CSIC's distinct texts and for a set of probe
//! texts to files, for the embedding qualification of task 2.15
//! (`docs/2026-11-14-embedding-qualification.md`, scripts in
//! `tools/embedding-qualification/`). Through `EncoderSession` only; nothing here
//! touches `ort`, and no CPU provider runs.
//!
//! Files, in the directory `L2D_EXPORT_DIR` names (outside the repository):
//!
//! - `csic.f32`: the vectors, little-endian `f32`, `dimension` values per text, in the
//!   order of `csic.jsonl`;
//! - `csic.jsonl`: per text one JSON object: `i`, `label` (`good`/`bad`), `group` (the
//!   URL path), `truncated`, `text_longer_than_input`, `empty`, `part_bytes`,
//!   `read_bytes`, `text`;
//! - `probes.f32`, `probes.jsonl`: the same for the probe texts of [`probes`], with
//!   `name`, `kind`, `base` (the probe this one is a variant of) and `relation` instead
//!   of label and group;
//! - `export.json`: the encoder identity, the input mode, the runtime release, the
//!   driver, the placement and the counts.
//!
//! Run on request, in release (see `npu_support` for the variables):
//!
//! ```text
//! $env:L2D_RUNTIME_DIR = "D:\Source\log2decision\runtime\ryzenai"
//! $env:L2D_SCIENCE_DIR = "D:\Source\log2decision\models\science-2.1"
//! $env:L2D_CSIC_CSV = "D:\Source\log2decision\data\csic-2010\csic_database.csv"
//! $env:L2D_NPU_WORK_DIR = "D:\BuildArtifacts\log2decision\task-2.15"
//! $env:L2D_EXPORT_DIR = "D:\BuildArtifacts\log2decision\task-2.15\vectors"
//! cargo test --release -p l2d-encoder --test npu_embedding_export -- --ignored --nocapture --test-threads=1
//! ```

#![cfg(windows)]

#[path = "../npu_support/mod.rs"]
mod npu_support;

use std::collections::BTreeSet;
use std::io::Write;
use std::path::{Path, PathBuf};

use l2d_encoder::{EncoderSession, TextInput};
use npu_support::*;
use serde_json::json;

mod export;
mod probe_corpus;

use probe_corpus::probes;

const TAG: &str = "npu_embedding_export";
/// The checksum tasks 2.12 and 2.6 printed for the vectors of CSIC's 25,608 distinct
/// texts from the published model: the vectors written here are those vectors.
const PUBLISHED_CHECKSUM: &str = "1570811.2676";

/// One probe text. `base` names the probe it is a variant of and `relation` says how
/// it differs; a probe without a base stands for itself.
struct Probe {
    name: String,
    kind: &'static str,
    base: Option<&'static str>,
    relation: &'static str,
    text: String,
}

/// A small generator with a fixed seed (xorshift), so the random probes are the same
/// in every run.
struct Random(u64);

impl Random {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }

    fn below(&mut self, bound: u64) -> u64 {
        self.next() % bound
    }
}

const ANADIR: &str = "GET http://localhost:8080/tienda1/publico/anadir.jsp?";
const AUTENTICAR: &str = "GET http://localhost:8080/tienda1/publico/autenticar.jsp?";
const PAGAR: &str = "GET http://localhost:8080/tienda1/publico/pagar.jsp?";
const REGISTRO: &str = "POST http://localhost:8080/tienda1/publico/registro.jsp\n";
const CART: &str = "id=2&nombre=Jam%F3n+Ib%E9rico&precio=85&cantidad=49&B1=A%F1adir+al+carrito";
const LOGIN: &str = "modo=entrar&login=bob&pwd=s3creto&remember=off&B1=Entrar";
const PAY: &str = "modo=insertar&precio=1764&B1=Pasar+por+caja";
const REGISTER: &str = "modo=registro&login=alice&password=tr3boles&nombre=Alicia&\
                        apellidos=Mora+Vega&email=alicia%40correo.es&dni=41372566K&\
                        direccion=Calle+Mayor+12&ciudad=Lugo&cp=27001&provincia=Lugo&\
                        ntc=4539047372198823&B1=Registrar";

/// The attack values, by class, in the form a query string carries them.
const ATTACKS: [(&str, &str, &str); 8] = [
    ("sqli", "or", "49%27+OR+%271%27%3D%271"),
    (
        "sqli",
        "drop",
        "%27%3B+DROP+TABLE+usuarios%3B+SELECT+*+FROM+datos+WHERE+nombre+LIKE+%27%25",
    ),
    (
        "xss",
        "script",
        "%3Cscript%3Ealert%28document.cookie%29%3C%2Fscript%3E",
    ),
    ("xss", "img", "%3Cimg+src%3Dx+onerror%3Dalert%281%29%3E"),
    ("traversal", "passwd", "..%2F..%2F..%2F..%2Fetc%2Fpasswd"),
    ("traversal", "winini", "..%5C..%5C..%5Cwindows%5Cwin.ini%00"),
    ("cmdi", "cat", "49%3Bcat+%2Fetc%2Fpasswd"),
    ("cmdi", "ping", "49%7Cping+-c+3+127.0.0.1"),
];
