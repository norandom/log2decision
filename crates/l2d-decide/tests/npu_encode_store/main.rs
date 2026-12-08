//! Hardware test of task 2.7: the fixture logs are encoded by `EncoderSession` on the NPU
//! and stored, with the session's runtime release beside the encoder identity.
//!
//! - `the_fixture_is_encoded_on_the_npu_and_stored`: the task's done-when on the device.
//!   The 169 distinct logs of `tests/fixtures/mini-labelled.csv` are encoded and added to
//!   a new store; the stored vectors are unit vectors of the identity's dimension and are
//!   bit for bit, and in order, what the session gives the same texts in one call; the
//!   three flags of every stored log are what the session reports for its text (also for
//!   three texts that are not the fixture's: two of 60,000 bytes and a short one); adding
//!   the same logs again only adds their occurrences; a store of another runtime release
//!   refuses the session's vectors before a text is encoded; the run record is printed;
//!   the store opened again records the session's runtime release.
//!
//! What is asserted about the encoder is read from the session (identity, dimension,
//! release): the test packages the published model of task 2.1 because that is the model
//! there is, and holds no figure of it.
//!
//! No CPU provider is registered here or anywhere in the workspace. Everything that needs
//! no device is in `encode_store/`, in the default run.
//!
//! Run on request, in release, with no Python interpreter on `PATH` (as the hardware
//! tests of `l2d-encoder`; this file does not check `PATH` itself):
//!
//! ```text
//! $env:L2D_RUNTIME_DIR = "D:\Source\log2decision\runtime\ryzenai"
//! $env:L2D_SCIENCE_DIR = "D:\Source\log2decision\models\science-2.1"
//! $env:L2D_NPU_WORK_DIR = "D:\BuildArtifacts\log2decision\task-2.7"
//! cargo test --release -p l2d-decide --test npu_encode_store -- --ignored --nocapture --test-threads=1
//! ```
//!
//! Without the runtime files, the NPU or `L2D_SCIENCE_DIR` the test fails; with
//! `L2D_GATE_ALLOW_SKIP=1` it prints `SKIPPED` with the reason and passes.

#![cfg(windows)]

use std::path::{Path, PathBuf};

use l2d_core::polars::prelude::DataFrame;
use l2d_core::{
    InputAdapter, Label, LabelledAdapter, LabelledFormat, LogRecord, LogsFrame, MemoryBudget,
    MemorySettings, ProjectPaths,
};
use l2d_decide::{FillCause, encode_into_store};
use l2d_encoder::{
    EncoderArch, EncoderError, EncoderPackage, EncoderSession, InputMode, PackageParts,
};
use l2d_store::{Filter, Store, StoreError, VectorOrigin};

// The one test of this binary is in `on_the_npu`. The inner attribute above configures
// the root out where Windows is not the target, and with it every child of the root.
mod on_the_npu;

const TAG: &str = "npu_encode_store";
const ALLOW_SKIP_VARIABLE: &str = "L2D_GATE_ALLOW_SKIP";
/// The published model of task 2.1, as the hardware tests of `l2d-encoder` package it.
const PUBLISHED_STEM: &str = "split17-f0-s0-strip-bce-norm-unit";
const SOURCE: &str = "tests/fixtures/mini-labelled.csv";

/// The test cannot run on this host: a failure, unless a skip was asked for.
fn skip(reason: &str) {
    let allowed = std::env::var_os(ALLOW_SKIP_VARIABLE)
        .is_some_and(|value| value != "0" && !value.is_empty());
    assert!(
        allowed,
        "the hardware test could not run: {reason} (set {ALLOW_SKIP_VARIABLE}=1 to skip \
         instead of failing)"
    );
    println!("{TAG}: SKIPPED ({ALLOW_SKIP_VARIABLE} is set): {reason}");
}

/// A path in the plain drive form the provider was proven with (no `\\?\` prefix).
fn plain(path: &Path) -> PathBuf {
    let resolved = path
        .canonicalize()
        .unwrap_or_else(|error| panic!("resolving {}: {error}", path.display()));
    PathBuf::from(resolved.to_string_lossy().trim_start_matches(r"\\?\"))
}

fn read(path: &Path) -> Vec<u8> {
    std::fs::read(path).unwrap_or_else(|error| panic!("reading {}: {error}", path.display()))
}

fn fixture_logs() -> LogsFrame {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("..")
        .join("tests")
        .join("fixtures")
        .join("mini-labelled.csv");
    let (logs, _) = LabelledAdapter::new(LabelledFormat::Csv)
        .with_group_column("group")
        .read(&path)
        .expect("the fixture is readable");
    logs
}

fn long_record(text: &str, position: u64) -> LogRecord {
    LogRecord {
        text: text.to_string(),
        label: Label::Unknown,
        group: None,
        first_position: position,
        occurrences: 1,
    }
}

/// The three flags of a stored log: `truncated`, `text_longer_than_input`, `empty`.
type Flags = (bool, bool, bool);

/// Text, occurrences, the three flags and vector bits of every stored log, in order,
/// read as vectors of `origin`.
fn stored(store: &Store, origin: VectorOrigin<'_>) -> Vec<(String, u32, Flags, Vec<u32>)> {
    let frame: DataFrame = store.vectors(origin, &Filter::default()).unwrap();
    let text = frame.column(l2d_store::TEXT).unwrap().str().unwrap();
    let occurrences = frame.column(l2d_store::OCCURRENCES).unwrap().u32().unwrap();
    let flag = |name: &str| frame.column(name).unwrap().bool().unwrap().clone();
    let truncated = flag(l2d_store::TRUNCATED);
    let longer = flag(l2d_store::TEXT_LONGER_THAN_INPUT);
    let empty = flag(l2d_store::EMPTY);
    let vector = frame.column(l2d_store::VECTOR).unwrap().list().unwrap();
    (0..frame.height())
        .map(|row| {
            (
                text.get(row).unwrap().to_string(),
                occurrences.get(row).unwrap(),
                (
                    truncated.get(row).unwrap(),
                    longer.get(row).expect("the store records the flag"),
                    empty.get(row).expect("the store records the flag"),
                ),
                vector
                    .get_as_series(row)
                    .unwrap()
                    .f32()
                    .unwrap()
                    .into_no_null_iter()
                    .map(f32::to_bits)
                    .collect(),
            )
        })
        .collect()
}
