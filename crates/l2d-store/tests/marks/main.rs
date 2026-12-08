//! Marking against a store (requirement 16.1, 16.3; task 1.21, owner decision of
//! 2026-11-16): a stored log is named in a mark set by its `log_id`; the store's content
//! hash is the SHA-256 over its ids in sorted order; a phrase goes through the store's
//! text index, a regular expression over the store read in batches of `(seq, id, text)`.
//!
//! The fixture `tests/fixtures/mini-labelled.csv` (169 logs) is loaded into a store
//! with synthetic vectors (no encoder is needed to mark). The expected logs are those
//! the same query marks on the fixture read as an input, named by their ids.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU32, Ordering};

use l2d_core::marks::{MarkQuery, MarkSet, MarkStore};
use l2d_core::polars::prelude::DataFrame;
use l2d_core::{
    EncoderIdentity, InputAdapter, InputSummary, L2dError, Label, LabelledAdapter, LabelledFormat,
    LogsFrame, MemoryBudget, MemorySettings, ProjectPaths,
};
use l2d_store::{
    CONTENT_HASH_SQL, LogFlags, SEARCH_FIXED_BYTES, Store, VectorOrigin, log_id, rows_frame,
};
use sha2::{Digest, Sha256};

// The tests `concurrent_mark_writer_child` and `direct_fill_accounting_child` stay in
// this file: the tests of `second_process` start this binary again with `--exact` and
// their names, which a path with a module segment would not match.
mod marking;
mod patterns;
mod second_process;
mod selections;

const GIB: u64 = 1024 * 1024 * 1024;
const MIB: u64 = 1024 * 1024;
const DIM: u16 = 4;
const SOURCE: &str = "mini";
const DROP_TABLE_PATTERN: &str = r"(?i)drop(\s|\+)+table";

fn identity() -> EncoderIdentity {
    EncoderIdentity {
        name: "bytecnn".to_string(),
        revision: "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef".to_string(),
        dimension: DIM,
    }
}

struct Scratch {
    root: PathBuf,
}

impl Scratch {
    fn new(name: &str) -> Self {
        static NEXT: AtomicU32 = AtomicU32::new(0);
        let root = std::env::temp_dir().join(format!(
            "l2d-store-marks-{}-{}-{name}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).unwrap();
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

fn budget_with(limit: Option<u64>, batch_rows: Option<u64>) -> MemoryBudget {
    let settings = MemorySettings {
        memory_limit_bytes: limit,
        max_batch_rows: batch_rows,
        ..MemorySettings::default()
    };
    MemoryBudget::observe_with(&settings, || Ok(8 * GIB)).unwrap()
}

fn budget() -> MemoryBudget {
    budget_with(None, None)
}

fn fixture_path() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("..")
        .join("tests")
        .join("fixtures")
        .join("mini-labelled.csv")
}

fn fixture() -> (LogsFrame, InputSummary) {
    let (logs, summary, _) = LabelledAdapter::new(LabelledFormat::Csv)
        .read_with(&fixture_path(), &mut budget())
        .unwrap();
    assert_eq!(logs.len(), 169);
    (logs, summary)
}

/// The store rows of `logs` from [`SOURCE`], with a fixed made-up vector each.
fn rows(logs: &LogsFrame) -> DataFrame {
    let vectors: Vec<f32> = (0..logs.len())
        .flat_map(|index| [index as f32, 1.0, 0.0, 0.0])
        .collect();
    let flags = vec![LogFlags::default(); logs.len()];
    rows_frame(logs, SOURCE, &vectors, DIM, &flags).unwrap()
}

fn store_named(scratch: &Scratch, name: &str, logs: &LogsFrame) -> Store {
    let identity = identity();
    let origin = VectorOrigin::without_release(&identity);
    let mut store = Store::create(&scratch.paths(), name, origin).unwrap();
    store.add_with(&rows(logs), origin, &mut budget()).unwrap();
    store
}

/// The ids, sorted, of the logs the query marks on the fixture read as an input.
fn expected_ids(query: MarkQuery) -> Vec<String> {
    let (logs, summary) = fixture();
    let set = MarkSet::mark("input", Label::Bad, query, &logs, &summary, &budget()).unwrap();
    let mut ids: Vec<String> = set
        .marked_in(&logs)
        .unwrap()
        .records()
        .map(|record| log_id(SOURCE, &record.text))
        .collect();
    ids.sort();
    ids
}

/// The content hash as the owner's decision defines it, computed here independently.
fn hash_of_ids(mut ids: Vec<String>) -> String {
    ids.sort();
    let mut hasher = Sha256::new();
    for id in &ids {
        hasher.update(id.as_bytes());
    }
    hasher
        .finalize()
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect()
}

fn all_ids(logs: &LogsFrame) -> Vec<String> {
    logs.records()
        .map(|record| log_id(SOURCE, &record.text))
        .collect()
}

#[test]
fn concurrent_mark_writer_child() {
    let Ok(root) = std::env::var("L2D_MARK_WRITER_PROJECT") else {
        return;
    };
    let mut store = Store::open(&ProjectPaths::new(root), "s").unwrap();
    let (logs, _) = fixture();
    let vectors: Vec<f32> = (0..logs.len()).flat_map(|_| [1.0, 0.0, 0.0, 0.0]).collect();
    let data = rows_frame(
        &logs,
        "second-process",
        &vectors,
        DIM,
        &vec![LogFlags::default(); logs.len()],
    )
    .unwrap();
    store
        .add_with(
            &data,
            VectorOrigin::without_release(&identity()),
            &mut budget(),
        )
        .unwrap();
}

#[test]
fn direct_fill_accounting_child() {
    let Some(root) = std::env::var_os("L2D_DIRECT_FILL_ACCOUNTING") else {
        return;
    };
    let root = PathBuf::from(root);
    let identity = identity();
    let origin = VectorOrigin::without_release(&identity);
    let mut store = Store::create(&ProjectPaths::new(root.join("project")), "s", origin).unwrap();
    let (logs, _) = fixture();
    let rows = rows(&logs);
    std::fs::write(root.join("ready"), "").unwrap();
    let mut fill = store.begin_fill(origin).unwrap();
    fill.add_with(&rows, &mut budget()).unwrap();
    let mut tiny = budget_with(Some(l2d_core::memory::PROCESS_BASELINE_BYTES + 1), None);
    assert!(fill.add_with(&rows, &mut tiny).is_err());
    drop(fill);
    let records =
        std::fs::read_dir(std::env::temp_dir().join("log2decision-resource-records")).unwrap();
    let mut seen = 0;
    for record in records {
        let report: l2d_core::resource::ResourceReport =
            serde_json::from_slice(&std::fs::read(record.unwrap().path()).unwrap()).unwrap();
        assert_eq!(report.operation, "store fill add");
        assert!(
            report.waited_for_host,
            "a direct fill waited before its adds: {report:?}"
        );
        assert_eq!(
            report.observation.host_holder.as_ref().unwrap().operation,
            "direct store fill holder"
        );
        assert!(report.memory.counted_peak_bytes <= report.memory.memory_limit_bytes);
        assert!(!report.memory.spilled);
        seen += 1;
    }
    assert_eq!(
        seen, 2,
        "both successful and refused adds retain admission accounting"
    );
}
