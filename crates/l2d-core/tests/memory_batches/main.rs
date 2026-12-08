//! Batches sized to the free memory (requirements 12.1 to 12.9) and batched reading of
//! the input adapters.
//!
//! Free memory is injected wherever a test needs a fixed or changing figure; the real
//! reader is exercised on its own and by the reads that use the default budget.

use std::path::{Path, PathBuf};

use l2d_core::adapters::csic2010::Csic2010Adapter;
use l2d_core::input::{PARSE_BATCH_BYTES, PARSE_EXPANSION, content_sha256};
use l2d_core::memory::BatchCause;
use l2d_core::memory::{
    DEFAULT_MAX_BATCH_ROWS, MIN_BATCH_ROWS, RowEstimate, estimate_rows, free_physical_memory,
    parse_memory_size,
};
use l2d_core::{
    BatchChange, BatchPlan, EXIT_REFUSED, InputAdapter, InputSummary, L2dError, LabelledAdapter,
    LabelledFormat, LinesAdapter, LogsFrame, MemoryBudget, MemorySettings, ProjectPaths, RunKind,
    RunRecord, Source,
};

mod batched;
mod boundaries;
mod estimate;
mod first_batch;
mod real_limit;
mod scaling;

const KIB: u64 = 1024;
const MIB: u64 = 1024 * KIB;
const GIB: u64 = 1024 * MIB;

/// The share of every limit the tool keeps for the process itself.
const BASELINE: u64 = l2d_core::memory::PROCESS_BASELINE_BYTES;

/// Free memory whose half, the default limit, leaves exactly 4 GiB beside the baseline.
const ROOMY: u64 = 8 * GIB + 2 * BASELINE;

/// A budget whose free memory is always `free`.
fn fixed(settings: &MemorySettings, free: u64) -> MemoryBudget {
    MemoryBudget::observe_with(settings, move || Ok(free)).unwrap()
}

/// A budget whose free memory follows `readings`: the first is the reading at the start,
/// then one per batch; the last one repeats.
fn scripted(settings: &MemorySettings, readings: &[u64]) -> MemoryBudget {
    let readings: Vec<u64> = readings.into();
    let mut readings = readings.into_iter();
    let mut last = 0;
    MemoryBudget::observe_with(settings, move || {
        if let Some(next) = readings.next() {
            last = next;
        }
        Ok(last)
    })
    .unwrap()
}

fn settings(memory_limit_bytes: Option<u64>, max_batch_rows: Option<u64>) -> MemorySettings {
    MemorySettings {
        memory_limit_bytes,
        max_batch_rows,
        ..MemorySettings::default()
    }
}

fn refusal(result: Result<impl std::fmt::Debug, L2dError>) -> String {
    match result {
        Err(error @ L2dError::Refused { .. }) => {
            assert_eq!(error.exit_code(), EXIT_REFUSED);
            error.to_string()
        }
        other => panic!("expected a refusal, got {other:?}"),
    }
}

/// A file in a scratch directory of its own in the system temp folder; the directory is
/// removed when the value is dropped.
struct ScratchFile {
    path: PathBuf,
}

impl std::ops::Deref for ScratchFile {
    type Target = Path;

    fn deref(&self) -> &Path {
        &self.path
    }
}

impl Drop for ScratchFile {
    fn drop(&mut self) {
        if let Some(dir) = self.path.parent() {
            let _ = std::fs::remove_dir_all(dir);
        }
    }
}

fn scratch_file(name: &str, content: &[u8]) -> ScratchFile {
    let dir = std::env::temp_dir().join(format!(
        "l2d-core-memory-test-{}-{name}",
        std::process::id()
    ));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join(name);
    std::fs::write(&path, content).unwrap();
    ScratchFile { path }
}

fn fixture_path() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("..")
        .join("tests")
        .join("fixtures")
        .join("mini-labelled.csv")
}

type Read = (LogsFrame, InputSummary);

fn split(read: (LogsFrame, InputSummary, BatchPlan)) -> (Read, BatchPlan) {
    ((read.0, read.1), read.2)
}
