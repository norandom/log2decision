//! Encoding logs into a store (task 2.7; requirements 4.1, 5.1, 5.6 and 12), everything
//! that needs no NPU.
//!
//! No model is run here, on any provider. The encoder behind the seam
//! ([`l2d_decide::LogEncoder`]) is the encoder crate's own `ImageEncoder` around a formula
//! of this file (as in `l2d-encoder/tests/encoder_session/image_encoding.rs`), with an identity and a
//! runtime release the test makes up. The dimensions are 4 and 6, the inputs 8 and 12
//! bytes, in both input modes: nothing here or in the code under test knows the published
//! encoder. The run on the device is in `npu_encode_store/on_the_npu.rs`, on request.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU32, Ordering};

use l2d_core::polars::prelude::DataFrame;
use l2d_core::{
    EncoderIdentity, InputAdapter, L2dError, Label, LabelledAdapter, LabelledFormat, LogRecord,
    LogsFrame, MemoryBudget, MemorySettings, ProjectPaths, RunKind, RunRecord,
};
use l2d_decide::{FillCause, FillReport, LogEncoder, encode_into_store, fill_row_bytes};
use l2d_encoder::encode::RowImage;
use l2d_encoder::{
    ByteCodec, ByteTable, EncoderError, EncoderSession, ImageEncoder, ImageModel, InputArch,
    InputMode, TextInput,
};
use l2d_store::{
    ADD_FIXED_BYTES, ADD_TEXT_FACTOR, Filter, MAX_TEXT_BYTES, Store, StoreError, VectorOrigin,
};

// Sections The stand-in encoder and Helpers stay here: every helper in them is reached from
// more than one child (`Formula` and `Expected` through `stand_in` and `alone`). The tests
// stand in a module per section, named for what they are about.
// Section Rows that cannot be stored, failures, the record does not fit one file and has
// three children: `stored_rows` with its banner, and `plan_and_record` and `rollback`, which
// left it by size and have none. `one_transaction` also holds the last item of the file
// before the split, the type check `the_session_on_the_npu_is_the_tools_encoder`, under that
// banner, as before the split.
// libtest starts tests in the order of their full paths. The first of them is still
// `a_batch_is_planned_with_what_the_fill_holds_and_what_the_add_asks_per_row`, now in
// `memory`, as before the split; no test that runs prints a figure.
mod memory;
mod one_transaction;
mod plan_and_record;
mod rollback;
mod store_origins;
mod stored_rows;

const GIB: u64 = 1024 * 1024 * 1024;
const MIB: u64 = 1024 * 1024;
const SOURCE: &str = "tests/fixtures/mini-labelled.csv";
const RELEASE: &str = "1.9.0";
const OTHER_RELEASE: &str = "1.10.0";
/// Texts per image of the stand-in encoder.
const ROWS: usize = 4;

// ---------------------------------------------------------------------------------------
// The stand-in encoder
// ---------------------------------------------------------------------------------------

/// Row `n` of the output is a fixed formula of row `n` of the image.
struct Formula {
    dimension: usize,
}

impl ImageModel for Formula {
    fn run(&mut self, image: &RowImage, output: &mut [f32]) -> Result<(), EncoderError> {
        let [_, channels, rows, width] = image.dims().map(|dim| dim as usize);
        let values = image.values();
        for n in 0..rows {
            for d in 0..self.dimension {
                let mut value = (d + 1) as f32 * 0.25;
                for c in 0..channels {
                    for t in 0..width {
                        let weight = ((d * 31 + c * 7 + t * 3) % 11) as f32 - 5.0;
                        value += values[c * rows * width + n * width + t] * weight;
                    }
                }
                output[d * rows + n] = value;
            }
        }
        Ok(())
    }
}

/// An encoder for the seam: the encoder crate's image encoder around the formula.
struct StandIn {
    encoder: ImageEncoder<Formula>,
    identity: EncoderIdentity,
    release: String,
    /// The number of texts of every call.
    calls: Vec<usize>,
    /// Fail the call with this number (from 0).
    fail_at: Option<usize>,
    /// Return a value that is not a number in the last vector of the call with this
    /// number (from 0): rows the store refuses.
    spoil_at: Option<usize>,
}

fn stand_in(dimension: u16, input_bytes: u32, mode: InputMode, release: &str) -> StandIn {
    let arch = InputArch {
        input_bytes,
        channels: 3,
        batch: 2,
    };
    let mut table = Vec::new();
    for byte in 0..256u32 {
        for channel in 0..arch.channels {
            let value = if byte == 0 {
                0.0f32
            } else {
                (byte * arch.channels + channel) as f32 / 1024.0 - 0.25
            };
            table.extend_from_slice(&value.to_le_bytes());
        }
    }
    let table = ByteTable::from_le_bytes(&table, &arch).unwrap();
    let codec = ByteCodec::new(arch, table, mode).unwrap();
    StandIn {
        encoder: ImageEncoder::new(
            codec,
            usize::from(dimension),
            ROWS,
            Formula {
                dimension: usize::from(dimension),
            },
        ),
        identity: EncoderIdentity {
            name: format!("stand-in-{dimension}-{input_bytes}-{}", mode.as_str()),
            revision: format!(
                "{dimension:02}{input_bytes:02}abcdef0123456789abcdef0123456789abcdef"
            ),
            dimension,
        },
        release: release.to_string(),
        calls: Vec::new(),
        fail_at: None,
        spoil_at: None,
    }
}

/// The encoder most tests use: dimension 4, 8 input bytes, the payload part.
fn small() -> StandIn {
    stand_in(4, 8, InputMode::Payload, RELEASE)
}

impl LogEncoder for StandIn {
    fn identity(&self) -> &EncoderIdentity {
        &self.identity
    }

    fn runtime_release(&self) -> &str {
        &self.release
    }

    fn encode_into(
        &mut self,
        texts: &[&str],
        vectors: &mut Vec<f32>,
        flags: &mut Vec<TextInput>,
    ) -> Result<(), EncoderError> {
        let call = self.calls.len();
        self.calls.push(texts.len());
        if self.fail_at == Some(call) {
            return Err(EncoderError::Failed {
                detail: format!("call {call} failed"),
            });
        }
        self.encoder.encode_into(texts, vectors, flags)?;
        if self.spoil_at == Some(call)
            && let Some(last) = vectors.last_mut()
        {
            *last = f32::NAN;
        }
        Ok(())
    }
}

impl StandIn {
    fn origin(&self) -> VectorOrigin<'_> {
        VectorOrigin::made_under(&self.identity, &self.release)
    }

    fn texts_encoded(&self) -> u64 {
        self.encoder.stats().texts
    }
}

/// What a fresh encoder of the same kind gives for each text on its own.
fn alone(dimension: u16, input_bytes: u32, mode: InputMode, texts: &[String]) -> Vec<Expected> {
    let mut encoder = stand_in(dimension, input_bytes, mode, RELEASE);
    texts
        .iter()
        .map(|text| {
            let encoded = encoder.encoder.encode(&[text.as_str()]).unwrap().remove(0);
            Expected {
                vector: encoded.vector.iter().map(|value| value.to_bits()).collect(),
                input: encoded.input,
            }
        })
        .collect()
}

struct Expected {
    vector: Vec<u32>,
    input: TextInput,
}

// ---------------------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------------------

struct Scratch {
    root: PathBuf,
}

impl Scratch {
    fn new(name: &str) -> Self {
        static NEXT: AtomicU32 = AtomicU32::new(0);
        let root = std::env::temp_dir().join(format!(
            "l2d-encode-store-{}-{}-{name}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).expect("the scratch root can be created");
        Self { root }
    }

    fn paths(&self) -> ProjectPaths {
        ProjectPaths::new(&self.root)
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.root);
    }
}

/// A budget with a fixed free-memory reading, so the tests do not depend on the host.
fn budget_with(limit: Option<u64>, batch_rows: Option<u64>) -> MemoryBudget {
    let settings = MemorySettings {
        memory_limit_bytes: limit,
        max_batch_rows: batch_rows,
        ..MemorySettings::default()
    };
    MemoryBudget::observe_with(&settings, || Ok(8 * GIB)).expect("the budget is usable")
}

/// The 169 distinct logs of the mini fixture.
fn fixture_logs() -> LogsFrame {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("..")
        .join("tests")
        .join("fixtures")
        .join("mini-labelled.csv");
    let (logs, summary) = LabelledAdapter::new(LabelledFormat::Csv)
        .with_group_column("group")
        .read(&path)
        .expect("the fixture is readable");
    assert_eq!(summary.distinct_texts, 169);
    logs
}

fn record(text: &str, position: u64) -> LogRecord {
    LogRecord {
        text: text.to_string(),
        label: Label::Unknown,
        group: None,
        first_position: position,
        occurrences: 1,
    }
}

fn texts_of(logs: &LogsFrame) -> Vec<String> {
    logs.records().map(|record| record.text).collect()
}

/// One stored row, as the store gives it back.
#[derive(Debug, Clone, PartialEq)]
struct Row {
    text: String,
    source: String,
    occurrences: u32,
    label: String,
    group: Option<String>,
    truncated: bool,
    text_longer_than_input: bool,
    empty: bool,
    vector: Vec<u32>,
}

/// Every stored row in order, read as vectors of the store's own encoder and release.
fn stored(store: &Store) -> Vec<Row> {
    let release = store
        .runtime_release()
        .expect("the stores of these tests record a release");
    let origin = VectorOrigin::made_under(store.identity(), release);
    let frame: DataFrame = store.vectors(origin, &Filter::default()).unwrap();
    let text = frame.column(l2d_store::TEXT).unwrap().str().unwrap();
    let source = frame.column(l2d_store::SOURCE).unwrap().str().unwrap();
    let occurrences = frame.column(l2d_store::OCCURRENCES).unwrap().u32().unwrap();
    let label = frame.column(l2d_store::LABEL).unwrap().str().unwrap();
    let group = frame.column(l2d_store::GROUP).unwrap().str().unwrap();
    let truncated = frame.column(l2d_store::TRUNCATED).unwrap().bool().unwrap();
    let longer = frame
        .column(l2d_store::TEXT_LONGER_THAN_INPUT)
        .unwrap()
        .bool()
        .unwrap();
    let empty = frame.column(l2d_store::EMPTY).unwrap().bool().unwrap();
    let vector = frame.column(l2d_store::VECTOR).unwrap().list().unwrap();
    (0..frame.height())
        .map(|row| Row {
            text: text.get(row).unwrap().to_string(),
            source: source.get(row).unwrap().to_string(),
            occurrences: occurrences.get(row).unwrap(),
            label: label.get(row).unwrap().to_string(),
            group: group.get(row).map(str::to_string),
            truncated: truncated.get(row).unwrap(),
            text_longer_than_input: longer.get(row).expect("a format-2 store knows the flag"),
            empty: empty.get(row).expect("a format-2 store knows the flag"),
            vector: vector
                .get_as_series(row)
                .unwrap()
                .f32()
                .unwrap()
                .into_no_null_iter()
                .map(f32::to_bits)
                .collect(),
        })
        .collect()
}

fn file(store: &Store) -> Vec<u8> {
    std::fs::read(store.path()).expect("the store file is readable")
}

fn fill(
    encoder: &mut StandIn,
    store: &mut Store,
    logs: &LogsFrame,
    budget: &mut MemoryBudget,
) -> FillReport {
    encode_into_store(encoder, store, logs, SOURCE, budget)
        .unwrap_or_else(|error| panic!("{error}"))
}

// Helper of section Rows that cannot be stored, failures, the record (banner: `stored_rows.rs`).
/// `count` logs of `logs` from row `from`.
fn part(logs: &LogsFrame, from: i64, count: usize) -> LogsFrame {
    LogsFrame::new(logs.frame().slice(from, count)).unwrap()
}
