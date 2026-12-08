//! Contract tests of the store (task 1.8; requirements 5.1, 5.6, 5.7, 6.7 and 12).
//!
//! Everything here runs on the mini fixture or on synthetic logs with synthetic vectors
//! (no encoder exists yet), and writes only below the system temporary directory.
//!
//! The tests read the database file themselves, through their own SQLite connection,
//! which also pins the schema as built. The search operations of task 1.9 are tested in
//! the `search` test binary (`search/main.rs` and its modules).
//! The measurements on HTTP CSIC 2010 are in `store_csic.rs` and run on request.

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};

use l2d_core::memory::BatchCause;
use l2d_core::polars::prelude::{
    Column, DataFrame, DataType, Float32Type, IntoColumn, ListBuilderTrait,
    ListPrimitiveChunkedBuilder, NamedFrom, Series,
};
use l2d_core::{
    EncoderIdentity, InputAdapter, L2dError, Label, LabelledAdapter, LabelledFormat, LogRecord,
    LogsFrame, MemoryBudget, MemorySettings, ProjectPaths,
};
use l2d_store::{
    ADD_FIXED_BYTES, ADD_TEXT_FACTOR, AddReport, Filter, IDLE_BYTES, LogFlags, MAX_NAME_BYTES,
    MAX_TEXT_BYTES, RELEASE_TEXT_BYTES, SCHEMA_VERSION, Store, StoreError, VECTOR, VectorOrigin,
    log_id, rows_frame, rows_schema,
};
use rusqlite::{Connection, OpenFlags};
use sha2::{Digest, Sha256};

mod add;
mod create;
mod create_open_refusals;
mod long_texts;
mod memory;
mod rejected_rows;
mod store_file;
mod text_index;

// ---------------------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------------------

const GIB: u64 = 1024 * 1024 * 1024;
const MIB: u64 = 1024 * 1024;
const REVISION: &str = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";
const OTHER_REVISION: &str = "fedcba9876543210fedcba9876543210fedcba9876543210fedcba9876543210";
const DIM: u16 = 8;
const SOURCE: &str = "tests/fixtures/mini-labelled.csv";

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
            "l2d-store-{}-{}-{name}",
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

    /// The file names in `stores/`, sorted.
    fn store_files(&self) -> Vec<String> {
        let mut names: Vec<String> = std::fs::read_dir(self.paths().stores_dir())
            .map(|entries| {
                entries
                    .map(|entry| entry.unwrap().file_name().to_string_lossy().into_owned())
                    .collect()
            })
            .unwrap_or_default();
        names.sort();
        names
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
    assert_eq!(logs.len(), 169);
    logs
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

/// FNV-1a over the bytes of `text`: a fixed pseudo-random number per text.
fn fnv(text: &str) -> u64 {
    text.bytes().fold(0xcbf2_9ce4_8422_2325, |hash, byte| {
        (hash ^ u64::from(byte)).wrapping_mul(0x0000_0100_0000_01b3)
    })
}

/// A fixed unit vector for `text`; another `salt` gives another vector.
fn unit_vector(text: &str, salt: u64, dimension: u16) -> Vec<f32> {
    let mut state = fnv(text) ^ salt.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1;
    let mut values: Vec<f32> = (0..dimension)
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

fn vectors_of(logs: &LogsFrame, salt: u64, dimension: u16) -> Vec<f32> {
    logs.records()
        .flat_map(|record| unit_vector(&record.text, salt, dimension))
        .collect()
}

/// A log longer than this many bytes counts as truncated in these tests.
const INPUT_BYTES: usize = 120;

/// The three flags of a text in these tests: made up from its length, so that the
/// three columns differ from each other.
fn flags_for(text: &str) -> LogFlags {
    LogFlags {
        truncated: text.len() > INPUT_BYTES,
        text_longer_than_input: text.len() > INPUT_BYTES / 2,
        empty: text.len().is_multiple_of(3),
    }
}

fn flags_of(logs: &LogsFrame) -> Vec<LogFlags> {
    logs.records()
        .map(|record| flags_for(&record.text))
        .collect()
}

/// The rows frame for `logs` from `source` with the vectors of `salt`.
fn rows(logs: &LogsFrame, source: &str, salt: u64) -> DataFrame {
    rows_frame(
        logs,
        source,
        &vectors_of(logs, salt, DIM),
        DIM,
        &flags_of(logs),
    )
    .expect("the logs make a rows frame")
}

fn le_bytes(vector: &[f32]) -> Vec<u8> {
    vector
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect()
}

/// One row of the `logs` table, as the database file holds it.
#[derive(Debug, Clone, PartialEq)]
struct Raw {
    seq: i64,
    id: String,
    text: String,
    source: String,
    occurrences: i64,
    label: String,
    group_key: Option<String>,
    truncated: i64,
    text_longer_than_input: i64,
    empty: i64,
    vector: Vec<u8>,
    encoder_revision: String,
}

fn read_only(path: &Path) -> Connection {
    Connection::open_with_flags(path, OpenFlags::SQLITE_OPEN_READ_ONLY)
        .expect("the store file opens read-only")
}

/// Every row of the `logs` table in insertion order.
fn dump(path: &Path) -> Vec<Raw> {
    let connection = read_only(path);
    let mut statement = connection
        .prepare(
            "SELECT seq, id, text, source, occurrences, label, group_key, truncated, vector, \
             encoder_revision, text_longer_than_input, empty FROM logs ORDER BY seq",
        )
        .expect("the logs table has the documented columns");
    statement
        .query_map([], |row| {
            Ok(Raw {
                seq: row.get(0)?,
                id: row.get(1)?,
                text: row.get(2)?,
                source: row.get(3)?,
                occurrences: row.get(4)?,
                label: row.get(5)?,
                group_key: row.get(6)?,
                truncated: row.get(7)?,
                vector: row.get(8)?,
                encoder_revision: row.get(9)?,
                text_longer_than_input: row.get(10)?,
                empty: row.get(11)?,
            })
        })
        .unwrap()
        .collect::<Result<_, _>>()
        .expect("the rows are readable")
}

/// What `dump` must show after `logs` from `source` with the vectors of `salt` were
/// added to an empty store.
fn expected(logs: &LogsFrame, source: &str, salt: u64) -> Vec<Raw> {
    logs.records()
        .enumerate()
        .map(|(index, record)| Raw {
            seq: index as i64 + 1,
            id: log_id(source, &record.text),
            vector: le_bytes(&unit_vector(&record.text, salt, DIM)),
            truncated: i64::from(flags_for(&record.text).truncated),
            text_longer_than_input: i64::from(flags_for(&record.text).text_longer_than_input),
            empty: i64::from(flags_for(&record.text).empty),
            text: record.text,
            source: source.to_string(),
            occurrences: i64::from(record.occurrences),
            label: record.label.as_str().to_string(),
            group_key: record.group,
            encoder_revision: REVISION.to_string(),
        })
        .collect()
}

/// The ids of the rows whose text contains `phrase`, found through the FTS5 index, in
/// insertion order.
fn fts_ids(path: &Path, phrase: &str) -> Vec<String> {
    let connection = read_only(path);
    let mut statement = connection
        .prepare(
            "SELECT logs.id FROM logs_fts JOIN logs ON logs.seq = logs_fts.rowid \
             WHERE logs_fts MATCH ?1 ORDER BY logs.seq",
        )
        .expect("the FTS5 table can be queried");
    let quoted = format!("\"{}\"", phrase.replace('"', "\"\""));
    statement
        .query_map([quoted], |row| row.get(0))
        .unwrap()
        .collect::<Result<_, _>>()
        .expect("the matches are readable")
}

/// The ids of the logs whose text contains `phrase`, by a plain scan of the frame.
///
/// The scan ignores ASCII case only. The index folds Unicode case (`ÄÖ` matches `äö`),
/// so the two agree only for phrases whose letters outside ASCII have one case in the
/// texts; the tests keep to such phrases.
fn scan_ids(logs: &LogsFrame, source: &str, phrase: &str) -> Vec<String> {
    let phrase = phrase.to_ascii_lowercase();
    logs.records()
        .filter(|record| record.text.to_ascii_lowercase().contains(&phrase))
        .map(|record| log_id(source, &record.text))
        .collect()
}

/// Asks FTS5 to compare its index with the `logs` table; fails when they disagree.
fn assert_fts_consistent(path: &Path) {
    let connection = Connection::open_with_flags(path, OpenFlags::SQLITE_OPEN_READ_WRITE)
        .expect("the store file opens");
    connection
        .execute(
            "INSERT INTO logs_fts(logs_fts, rank) VALUES ('integrity-check', 1)",
            [],
        )
        .expect("the FTS5 index agrees with the logs table");
}

/// Three hand-made logs.
fn three_logs() -> LogsFrame {
    logs_of(&[
        record("GET /a?x=1", Label::Good, Some("/a"), 2),
        record("GET /b?x=<script>", Label::Bad, None, 1),
        record("POST /c\nname=o'neil", Label::Unknown, Some("/c"), 5),
    ])
}

fn invalid_rows(error: StoreError) -> String {
    match error {
        StoreError::InvalidRows { detail } => detail,
        other => panic!("expected InvalidRows, got {other:?}"),
    }
}

fn longest_text(logs: &LogsFrame) -> u64 {
    logs.records()
        .map(|record| record.text.len() as u64)
        .max()
        .unwrap_or(0)
}
