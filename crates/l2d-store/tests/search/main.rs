//! Contract tests of searching a store and reading its rows back (task 1.9;
//! requirements 5.2 to 5.6, 6.7 and 12).
//!
//! Synthetic logs with synthetic vectors (no encoder exists yet) and the mini fixture;
//! everything is written below the system temporary directory. Every result is compared
//! with a plain scan or a brute-force distance computation done here. The measurements
//! (heap against what was asked, HTTP CSIC 2010) are in `store_csic.rs`.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU32, Ordering};

use l2d_core::polars::prelude::DataFrame;
use l2d_core::{
    EncoderIdentity, InputAdapter, L2dError, Label, LabelledAdapter, LabelledFormat, LogRecord,
    LogsFrame, MemoryBudget, MemorySettings, ProjectPaths,
};
use l2d_store::{
    DISTANCE, Filter, GROUP, ID, INDEX_TEXT_FACTOR, LABEL, LogFlags, OCCURRENCES,
    PHRASE_BYTE_BYTES, QUERY, SEARCH_FIXED_BYTES, SOURCE, Store, StoreError, TEXT,
    TEXT_READ_FACTOR, TRUNCATED, VECTOR, VectorOrigin, hits_schema, log_id, rows_frame,
    rows_schema, stored_schema,
};
use rusqlite::{Connection, OpenFlags};

mod label_source;
mod memory;
mod nearest;
mod nearest_refusals;
mod phrases;
mod text;
mod text_index;

// ---------------------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------------------

const GIB: u64 = 1024 * 1024 * 1024;
const MIB: u64 = 1024 * 1024;
const REVISION: &str = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";
const OTHER_REVISION: &str = "fedcba9876543210fedcba9876543210fedcba9876543210fedcba9876543210";
const DIM: u16 = 8;
const FILE: &str = "a.log";

fn identity() -> EncoderIdentity {
    EncoderIdentity {
        name: "bytecnn".to_string(),
        revision: REVISION.to_string(),
        dimension: DIM,
    }
}

/// A project root in the system temporary directory, removed when dropped.
struct Scratch {
    root: PathBuf,
}

impl Scratch {
    fn new(name: &str) -> Self {
        static NEXT: AtomicU32 = AtomicU32::new(0);
        let root = std::env::temp_dir().join(format!(
            "l2d-search-{}-{}-{name}",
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

fn budget() -> MemoryBudget {
    budget_with(None, None)
}

fn record(text: &str, label: Label, group: Option<&str>, occurrences: u32) -> LogRecord {
    LogRecord {
        text: text.to_string(),
        label,
        group: group.map(str::to_string),
        first_position: 1,
        occurrences,
    }
}

fn logs_of(records: &[LogRecord]) -> LogsFrame {
    LogsFrame::from_records(records).expect("the records make a logs frame")
}

/// Good logs without a group, one per text.
fn plain(texts: &[&str]) -> LogsFrame {
    let records: Vec<LogRecord> = texts
        .iter()
        .map(|text| record(text, Label::Good, None, 1))
        .collect();
    logs_of(&records)
}

/// `rows` synthetic logs, every third one bad, over five groups.
fn synthetic_logs(rows: u32) -> LogsFrame {
    let records: Vec<LogRecord> = (0..rows)
        .map(|index| LogRecord {
            text: format!(
                "GET http://localhost:8080/shop/item.jsp?id={index}&q=value{}",
                index * 7
            ),
            label: if index % 3 == 0 {
                Label::Bad
            } else {
                Label::Good
            },
            group: Some(format!("/shop/{}", index % 5)),
            first_position: u64::from(index) + 1,
            occurrences: 1 + index % 4,
        })
        .collect();
    logs_of(&records)
}

/// The 169 distinct logs of the mini fixture.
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
    assert_eq!(logs.len(), 169);
    logs
}

/// FNV-1a over the bytes of `text`: a fixed pseudo-random number per text.
fn fnv(text: &str) -> u64 {
    text.bytes().fold(0xcbf2_9ce4_8422_2325, |hash, byte| {
        (hash ^ u64::from(byte)).wrapping_mul(0x0000_0100_0000_01b3)
    })
}

/// A fixed unit vector for `text`.
fn unit_vector(text: &str) -> Vec<f32> {
    let mut state = fnv(text) | 1;
    let mut values: Vec<f32> = (0..DIM)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            ((state >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
        })
        .collect();
    let norm = values.iter().map(|v| v * v).sum::<f32>().sqrt();
    for value in &mut values {
        *value /= norm;
    }
    values
}

/// A log longer than this many bytes counts as truncated in these tests.
const INPUT_BYTES: usize = 60;

/// The three flags of a text in these tests: made up from its length, so that the
/// three columns differ from each other.
fn flags_for(text: &str) -> LogFlags {
    LogFlags {
        truncated: text.len() > INPUT_BYTES,
        text_longer_than_input: text.len() > INPUT_BYTES / 2,
        empty: text.len().is_multiple_of(3),
    }
}

/// The rows frame for `logs` from `source`; `vector` gives the vector of a text.
fn rows_by(logs: &LogsFrame, source: &str, vector: impl Fn(&str) -> Vec<f32>) -> DataFrame {
    let vectors: Vec<f32> = logs.records().flat_map(|r| vector(&r.text)).collect();
    let flags: Vec<LogFlags> = logs.records().map(|r| flags_for(&r.text)).collect();
    rows_frame(logs, source, &vectors, DIM, &flags).expect("the logs make a rows frame")
}

fn rows(logs: &LogsFrame, source: &str) -> DataFrame {
    rows_by(logs, source, unit_vector)
}

/// A store named `s` that holds `logs` from `source`.
fn store_of(scratch: &Scratch, logs: &LogsFrame, source: &str) -> Store {
    let mut store = Store::create(
        &scratch.paths(),
        "s",
        VectorOrigin::without_release(&identity()),
    )
    .unwrap();
    store
        .add_with(
            &rows(logs, source),
            VectorOrigin::without_release(&identity()),
            &mut budget(),
        )
        .expect("the logs are added");
    store
}

fn contains(phrases: &[&str]) -> Filter {
    Filter {
        contains: phrases.iter().map(|phrase| phrase.to_string()).collect(),
        ..Filter::default()
    }
}

fn strings(frame: &DataFrame, column: &str) -> Vec<Option<String>> {
    frame
        .column(column)
        .unwrap_or_else(|error| panic!("column {column}: {error}"))
        .str()
        .unwrap()
        .iter()
        .map(|value| value.map(str::to_string))
        .collect()
}

fn texts(frame: &DataFrame) -> Vec<String> {
    strings(frame, TEXT).into_iter().flatten().collect()
}

fn ids(frame: &DataFrame) -> Vec<String> {
    strings(frame, ID).into_iter().flatten().collect()
}

fn vectors(frame: &DataFrame) -> Vec<Vec<f32>> {
    frame
        .column(VECTOR)
        .unwrap()
        .list()
        .unwrap()
        .amortized_iter()
        .map(|vector| {
            let vector = vector.expect("no vector is absent");
            vector.as_ref().f32().unwrap().iter().flatten().collect()
        })
        .collect()
}

fn distances(frame: &DataFrame) -> Vec<f32> {
    let column = frame.column(DISTANCE).unwrap().f32().unwrap();
    column.iter().flatten().collect()
}

fn queries(frame: &DataFrame) -> Vec<u32> {
    let column = frame.column(QUERY).unwrap().u32().unwrap();
    column.iter().flatten().collect()
}

/// The texts of `logs` that satisfy `keep`, in the order of the frame.
fn scan(logs: &LogsFrame, keep: impl Fn(&str) -> bool) -> Vec<String> {
    logs.records()
        .map(|record| record.text)
        .filter(|text| keep(text))
        .collect()
}

/// The texts a search for `filter` returns, without a limit.
fn found(store: &Store, filter: &Filter) -> Vec<String> {
    texts(
        &store
            .text_search(filter, usize::MAX)
            .unwrap_or_else(|error| panic!("{filter:?}: {error}")),
    )
}

fn read_only(path: &Path) -> Connection {
    Connection::open_with_flags(path, OpenFlags::SQLITE_OPEN_READ_ONLY)
        .expect("the store file opens read-only")
}

fn assert_fts_consistent(path: &Path) {
    Connection::open_with_flags(path, OpenFlags::SQLITE_OPEN_READ_WRITE)
        .unwrap()
        .execute(
            "INSERT INTO logs_fts(logs_fts, rank) VALUES ('integrity-check', 1)",
            [],
        )
        .expect("the FTS5 index agrees with the logs table");
}

fn invalid_query(error: StoreError) -> String {
    match error {
        StoreError::InvalidQuery { detail } => detail,
        other => panic!("expected an invalid query, got {other:?}"),
    }
}

fn refusal(error: StoreError) -> String {
    match error {
        StoreError::Memory(L2dError::Refused { reason }) => reason,
        other => panic!("expected a memory refusal, got {other:?}"),
    }
}

fn two_sources(scratch: &Scratch) -> (Store, LogsFrame) {
    let logs = synthetic_logs(60);
    let mut store = store_of(scratch, &logs, "first.log");
    store
        .add_with(
            &rows(&logs, "second.log"),
            VectorOrigin::without_release(&identity()),
            &mut budget(),
        )
        .unwrap();
    (store, logs)
}
