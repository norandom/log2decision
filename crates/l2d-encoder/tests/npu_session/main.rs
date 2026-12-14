//! Hardware tests of `EncoderSession` (task 2.6), through its public interface only: the
//! session opens the package on the NPU itself (runtime check, device, rewrite, provider
//! cache, placement), so nothing here touches `ort`.
//!
//! - `the_fixture_is_encoded_on_the_npu`: the task's done-when. The spike model with the
//!   science gate's byte table, 128-dimensional unit vectors, the placement logged, the
//!   run record.
//! - `a_text_gets_the_same_vector_whatever_its_row_and_its_neighbours`: requirement 4.6
//!   on the trained model, tolerance zero, with images that are not full.
//! - `start_up_cold_and_warm`: requirement 4.7.
//! - `throughput_from_text_to_vector_on_csic`: logs per second end to end over CSIC's
//!   distinct texts, where the time goes, and the memory of the process.
//!
//! No CPU provider is registered here or anywhere else in the workspace, not even for
//! comparison (the comparison the hardware gate of task 2.2 had, in `tests/npu_gate/`,
//! was removed with task 2.7).
//!
//! Run on request, in release, one test at a time (see `npu_support` for the variables):
//!
//! ```text
//! $env:L2D_RUNTIME_DIR = "D:\Source\log2decision\runtime\ryzenai"
//! $env:L2D_SCIENCE_DIR = "D:\Source\log2decision\models\science-2.1"
//! $env:L2D_CSIC_CSV = "D:\Source\log2decision\data\csic-2010\csic_database.csv"
//! $env:L2D_NPU_WORK_DIR = "D:\BuildArtifacts\log2decision\task-2.6"
//! cargo test --release -p l2d-encoder --test npu_session -- --ignored --nocapture --test-threads=1
//! ```

#![cfg(windows)]

#[path = "../common/mod.rs"]
mod common;
#[path = "../npu_support/mod.rs"]
mod npu_support;

use std::time::Instant;

use l2d_core::{Device, PlacementSource, ProjectPaths, RunKind};
use l2d_encoder::session::provider_model;
use l2d_encoder::{
    EncoderPackage, EncoderSession, InputMode, PackageParts, RuntimeManifest, TextInput,
};
use npu_support::*;

mod cache;
mod row_invariance;
mod start_up;
mod test_fixture;
mod throughput;

// These module names preserve the original order of the ignored NPU tests.

const TAG: &str = "npu_session";
/// The revision of the published model of task 2.1 as a package in `payload` mode, and
/// the checksum task 2.12 printed for the vectors of CSIC's 25,608 distinct texts at 64
/// rows with float input (`final-throughput.log` of that task, every setting).
const PUBLISHED_CHECKSUM: &str = "1570811.2676";

fn open(package: &EncoderPackage, paths: &ProjectPaths) -> EncoderSession {
    let session = EncoderSession::open(package, paths).unwrap_or_else(|error| panic!("{error}"));
    let info = session.info();
    println!(
        "{TAG}: encoder {} ({} mode) open on the NPU after {:.2} s (runtime load {:.2} s, session \
         {:.2} s; provider compiled now: {}); AMD Ryzen AI {} (ONNX Runtime {}, source `{}`); \
         device `{}` matched by {:?}, driver {}; cache key {}",
        info.identity,
        info.input_mode.as_str(),
        info.open_seconds,
        info.load_seconds,
        info.session_seconds,
        info.compiled,
        info.runtime_release,
        info.onnxruntime,
        info.runtime_source,
        info.npu.description,
        info.npu_match,
        info.driver_version.as_deref().unwrap_or("unknown"),
        info.cache_key
    );
    println!(
        "{TAG}: placement: {} of {} nodes on the NPU, {} on the CPU: {:?}; subgraphs: {:?}; \
         first run by ONNX Runtime's profile: through the Vitis AI provider {:?}, \
         elsewhere {:?}; session buffers {} bytes",
        info.placement.npu_nodes,
        info.placement.all_nodes,
        info.placement.cpu_nodes,
        info.placement.cpu_operators(),
        info.placement.subgraphs,
        info.executed.on_provider,
        info.executed.elsewhere,
        info.held_bytes
    );
    session
}

fn bits(values: &[f32]) -> Vec<u32> {
    values.iter().map(|value| value.to_bits()).collect()
}

fn length(vector: &[f32]) -> f64 {
    vector
        .iter()
        .map(|value| f64::from(*value).powi(2))
        .sum::<f64>()
        .sqrt()
}

fn checksum(vectors: &[f32]) -> f64 {
    vectors
        .iter()
        .enumerate()
        .map(|(at, value)| f64::from(*value) * (1.0 + (at % 97) as f64))
        .sum()
}

fn published(paths: &ProjectPaths) -> Option<EncoderPackage> {
    let science = directory_from(TAG, "L2D_SCIENCE_DIR", "the published model of task 2.1")?;
    Some(published_package_in(paths, &science))
}
