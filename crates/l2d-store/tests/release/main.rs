//! The AMD runtime release of a store's vectors (task 2.7; owner decision of 2026-11-13).
//!
//! The provider compiles the model per release of the AMD runtime and the vectors differ
//! between releases, so a store records the release beside the encoder identity when it
//! is created and refuses vectors made under another one, to store and to compare, naming
//! both. Vectors that were not made by the AMD runtime through this tool (the synthetic
//! vectors of the other test files) have no release; they and released vectors are kept
//! apart in both directions.
//!
//! The vectors here are synthetic and of dimension 3: nothing depends on an encoder.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU32, Ordering};

use l2d_core::polars::prelude::DataFrame;
use l2d_core::{
    EncoderIdentity, L2dError, Label, LogRecord, LogsFrame, MemoryBudget, MemorySettings,
    ProjectPaths,
};
use l2d_store::{
    EMPTY, Filter, LogFlags, SCHEMA_VERSION, Store, StoreError, TEXT_LONGER_THAN_INPUT, TRUNCATED,
    VectorOrigin, rows_frame,
};
use rusqlite::{Connection, OpenFlags};

mod fill;
mod flags;
mod origin;
mod recorded;

const DIM: u16 = 3;
const SOURCE: &str = "release-test";
const RELEASE: &str = "1.9.0";
const OTHER_RELEASE: &str = "1.10.0";

fn identity() -> EncoderIdentity {
    EncoderIdentity {
        name: "any-encoder".to_string(),
        revision: "00112233445566778899aabbccddeeff00112233".to_string(),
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
            "l2d-store-release-{}-{}-{name}",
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

/// `count` logs with a vector each, the first text numbered `from`.
fn rows(from: u32, count: u32) -> DataFrame {
    let records: Vec<LogRecord> = (from..from + count)
        .map(|index| LogRecord {
            text: format!("GET /item?id={index}"),
            label: Label::Good,
            group: None,
            first_position: u64::from(index) + 1,
            occurrences: 1,
        })
        .collect();
    let logs = LogsFrame::from_records(&records).unwrap();
    let vectors: Vec<f32> = (from..from + count)
        .flat_map(|index| [index as f32, 1.0, -0.5])
        .collect();
    rows_frame(&logs, SOURCE, &vectors, DIM, &flags(count)).unwrap()
}

/// The flags of the logs of `rows`: every log has another combination of the three.
fn flags(count: u32) -> Vec<LogFlags> {
    (0..count)
        .map(|index| LogFlags {
            truncated: index % 2 == 1,
            text_longer_than_input: index % 4 >= 2,
            empty: index % 3 == 0,
        })
        .collect()
}

fn released<'a>(identity: &'a EncoderIdentity, release: &'a str) -> VectorOrigin<'a> {
    VectorOrigin::made_under(identity, release)
}

fn file(path: &Path) -> Vec<u8> {
    std::fs::read(path).expect("the store file is readable")
}

fn read_only(path: &Path) -> Connection {
    Connection::open_with_flags(path, OpenFlags::SQLITE_OPEN_READ_ONLY).unwrap()
}

fn mismatch(error: StoreError) -> (Option<String>, Option<String>) {
    match error {
        StoreError::ReleaseMismatch { store, given, .. } => (store, given),
        other => panic!("expected a release mismatch, got: {other}"),
    }
}

/// The statements task 1.8 and 1.9 created a store with (format 1), as they were before
/// the release was recorded.
fn create_format_1(path: &Path, identity: &EncoderIdentity) {
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
    let connection = Connection::open(path).unwrap();
    connection
        .execute_batch(&format!(
            "CREATE TABLE meta (
                id INTEGER PRIMARY KEY CHECK (id = 1),
                encoder_name TEXT NOT NULL,
                encoder_revision TEXT NOT NULL,
                encoder_dimension INTEGER NOT NULL CHECK (encoder_dimension BETWEEN 1 AND 65535),
                created_at TEXT NOT NULL,
                tool_version TEXT NOT NULL
            ) STRICT;
            CREATE TABLE logs (
                seq INTEGER PRIMARY KEY,
                id TEXT NOT NULL UNIQUE,
                text TEXT NOT NULL,
                source TEXT NOT NULL,
                occurrences INTEGER NOT NULL CHECK (occurrences BETWEEN 1 AND 4294967295),
                label TEXT NOT NULL CHECK (label IN ('good', 'bad', 'unknown')),
                group_key TEXT,
                truncated INTEGER NOT NULL CHECK (truncated IN (0, 1)),
                vector BLOB NOT NULL CHECK (length(vector) = {}),
                encoder_revision TEXT NOT NULL
            ) STRICT;
            CREATE INDEX logs_label ON logs (label);
            CREATE INDEX logs_source ON logs (source);
            CREATE INDEX IF NOT EXISTS logs_text_bytes ON logs (octet_length(text));
            CREATE VIRTUAL TABLE logs_fts USING fts5(
                text, content = 'logs', content_rowid = 'seq', tokenize = 'trigram'
            );
            CREATE TRIGGER logs_fts_insert AFTER INSERT ON logs BEGIN
                INSERT INTO logs_fts (rowid, text) VALUES (new.seq, new.text);
            END;
            CREATE TRIGGER logs_fts_delete AFTER DELETE ON logs BEGIN
                INSERT INTO logs_fts (logs_fts, rowid, text) VALUES ('delete', old.seq, old.text);
            END;
            CREATE TRIGGER logs_fts_update AFTER UPDATE OF seq, text ON logs BEGIN
                INSERT INTO logs_fts (logs_fts, rowid, text) VALUES ('delete', old.seq, old.text);
                INSERT INTO logs_fts (rowid, text) VALUES (new.seq, new.text);
            END;
            PRAGMA application_id = {};
            PRAGMA user_version = 1;",
            4 * u32::from(identity.dimension),
            l2d_store::APPLICATION_ID
        ))
        .unwrap();
    connection
        .execute(
            "INSERT INTO meta (id, encoder_name, encoder_revision, encoder_dimension, \
             created_at, tool_version) VALUES (1, ?1, ?2, ?3, '2026-11-12T09:30:00Z', '0.1.0')",
            rusqlite::params![identity.name, identity.revision, identity.dimension],
        )
        .unwrap();
}
