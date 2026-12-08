//! What marking needs of a store (requirement 16.1 and 16.12; task 1.21, owner decision
//! of 2026-11-16): the store's content hash, the ids of the logs a phrase finds through
//! the text index, and the logs read in batches of `(seq, id, text)`. [`Store`]
//! implements [`MarkStore`] of `l2d-core` with them.
//!
//! # The content hash
//!
//! The SHA-256 over the ids of all stored logs (64 lower-case hexadecimal characters
//! each, nothing between them) in ascending order of the id. The same set of logs gives
//! the same hash whatever order they were stored in, and adding a log changes it. The
//! ids are read in the order of the unique index on `id` ([`CONTENT_HASH_SQL`]), so
//! nothing is sorted and nothing grows with the number of logs: the read holds the
//! search's fixed share only.
//!
//! # Phrases
//!
//! A phrase is searched byte for byte (`case_exact`) by the store's text search
//! ([`crate::query`]): the text index narrows the logs and every one left is compared.
//! Before the first id is handed out, the matches are counted and the caller's cost for
//! their ids is asked of the budget beside the search's share.
//!
//! # Batches
//!
//! [`Store::text_batches_with`] reads every stored log in the order stored
//! ([`TEXT_BATCH_SQL`]), within one read transaction, into frames of `seq` (Int64),
//! `id` and `text` (String). Beside the search's fixed share it holds
//! [`TEXT_READ_FACTOR`] times the longest stored text for SQLite's copy of the text
//! being read. A batch is cut before a further row of the longest text would no longer
//! fit what is left beside what the caller holds ([`READ_FIXED_BYTES`] for the frame,
//! [`READ_ROW_BYTES`], twice the text and the caller's `per_row` bytes for every row),
//! or at the budget's largest batch. When not even one row fits, the read is refused
//! with the figures.

mod read;

use l2d_core::marks::MarkStore;
use l2d_core::polars::prelude::{Column, DataFrame, IntoColumn, StringChunkedBuilder};
use l2d_core::{L2dError, MemoryBudget};
use sha2::{Digest, Sha256};

use crate::query::{Compiled, Filter, ID};
use crate::{Store, StoreError, TEXT};

// Named by intra-doc links only.
#[cfg(doc)]
use crate::query::{READ_FIXED_BYTES, READ_ROW_BYTES, TEXT_READ_FACTOR};

/// The statement that reads the ids for the content hash, in the order of the unique
/// index on `id`.
pub const CONTENT_HASH_SQL: &str = "SELECT id FROM logs ORDER BY id";

/// The statement that reads the logs in batches, in the order stored.
pub const TEXT_BATCH_SQL: &str = "SELECT seq, id, text FROM logs ORDER BY seq";

/// The column of a batch of texts with the row id of a log, its order of storing.
pub const SEQ: &str = "seq";

fn hex(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut text = String::with_capacity(2 * bytes.len());
    for byte in bytes {
        text.push(char::from(HEX[usize::from(byte >> 4)]));
        text.push(char::from(HEX[usize::from(byte & 0x0f)]));
    }
    text
}

/// The columns of one batch of texts while it is read.
struct TextBatch {
    seq: Vec<i64>,
    occurrences: Vec<u32>,
    id: StringChunkedBuilder,
    text: StringChunkedBuilder,
}

impl TextBatch {
    fn new() -> Self {
        Self {
            seq: Vec::new(),
            occurrences: Vec::new(),
            id: StringChunkedBuilder::new(ID.into(), 0),
            text: StringChunkedBuilder::new(TEXT.into(), 0),
        }
    }

    fn finish(self, counts: bool) -> Result<DataFrame, l2d_core::polars::prelude::PolarsError> {
        let mut columns = vec![
            Column::new(SEQ.into(), self.seq),
            self.id.finish().into_column(),
            self.text.finish().into_column(),
        ];
        if counts {
            columns.push(Column::new("occurrences".into(), self.occurrences));
        }
        DataFrame::new(columns)
    }
}

impl MarkStore for Store {
    fn store_name(&self) -> &str {
        self.name()
    }

    fn content_sha256(&self, budget: &mut MemoryBudget) -> Result<String, L2dError> {
        Ok(self.content_sha256_with(budget)?)
    }

    fn phrase_ids(
        &self,
        phrase: &str,
        id_bytes: u64,
        budget: &mut MemoryBudget,
        each: &mut dyn FnMut(&str),
    ) -> Result<(), L2dError> {
        self.phrase_ids_with(phrase, id_bytes, budget, each)?;
        Ok(())
    }

    fn text_batches(
        &self,
        beside: u64,
        per_row: u64,
        budget: &mut MemoryBudget,
        each: &mut dyn FnMut(&DataFrame) -> Result<u64, L2dError>,
    ) -> Result<(), L2dError> {
        self.text_batches_with(beside, per_row, budget, each)?;
        Ok(())
    }
}

impl l2d_core::selections::SelectionStore for Store {
    fn fts5_trigram_ids(
        &self,
        expression: &str,
        budget: &mut MemoryBudget,
        each: &mut dyn FnMut(&str) -> Result<(), L2dError>,
    ) -> Result<u64, L2dError> {
        if expression.is_empty() || expression.len() > 4096 {
            return Err(L2dError::InvalidInput {
                detail: "FTS5 expression requires 1 to 4096 bytes".into(),
            });
        }
        {
            // A prefix can expand to arbitrarily many vocabulary entries. Its
            // native readers cannot be bounded by the supplied expression length.
            // FTS5 quotes literal stars; doubled quotes leave this state unchanged.
            let mut quoted = false;
            for byte in expression.bytes() {
                if byte == b'"' {
                    quoted = !quoted;
                }
                if byte == b'*' && !quoted {
                    return Err(L2dError::Refused { reason: "FTS5 prefix expansion (*) outside quoted text is not supported within the bounded native-memory contract; use complete terms or quoted literal text".into() });
                }
            }
        }
        let filter = Filter::default();
        let compiled = Compiled::new(&filter)?;
        Ok(self.search(&compiled, 0, "", budget, |budget, _| {
            // self.search reserves the existing database/page-cache share and
            // opens the read transaction first. Determine the longest text in
            // that SAME snapshot, then reserve native MATCH readers before
            // preparing MATCH, counting rows, or invoking any callback.
            let longest = self.longest_text_bytes()?;
            let bytes = expression.len() as u64;
            let characters = expression.chars().count() as u64;
            // Charge every expression byte/character, including syntax, rather
            // than attempting to undercount parsed phrase/compound operands.
            let native = crate::query::PHRASE_BYTE_BYTES.saturating_mul(bytes)
                .saturating_add(crate::query::INDEX_TEXT_FACTOR.saturating_mul(characters).saturating_mul(longest));
            budget.require_whole(native, "FTS5 native trigram readers and longest-text position lists before MATCH execution").map_err(StoreError::Memory)?;
            budget.hold(budget.held_bytes().saturating_add(native));
            let fail = |e| self.failure(e);
            let total: u64 = self.connection.query_row("SELECT count(*) FROM logs", [], |r| r.get(0)).map_err(fail)?;
            let mut statement = self.connection.prepare("SELECT logs.id FROM logs_fts JOIN logs ON logs.seq = logs_fts.rowid WHERE logs_fts MATCH ?1").map_err(fail)?;
            let mut rows = statement.query([expression]).map_err(fail)?;
            while let Some(row) = rows.next().map_err(fail)? {
                each(row.get_ref(0).map_err(fail)?.as_str().map_err(|e| self.failure(e.into()))?).map_err(StoreError::Memory)?;
            }
            Ok(total)
        })?)
    }
}

impl l2d_core::patterns::PatternStore for Store {
    fn pattern_snapshot(&self, budget: &mut MemoryBudget) -> Result<String, L2dError> {
        let filter = Filter::default();
        let compiled = Compiled::new(&filter)?;
        Ok(self.search(&compiled, 0, "", budget, |_, _| {
            let mut query = self
                .connection
                .prepare("SELECT id,occurrences FROM logs ORDER BY id")
                .map_err(|e| self.failure(e))?;
            let mut rows = query.query([]).map_err(|e| self.failure(e))?;
            let mut hash = Sha256::new();
            while let Some(row) = rows.next().map_err(|e| self.failure(e))? {
                hash.update(
                    row.get_ref(0)
                        .map_err(|e| self.failure(e))?
                        .as_str()
                        .map_err(|e| self.failure(e.into()))?
                        .as_bytes(),
                );
                hash.update(
                    row.get::<_, u32>(1)
                        .map_err(|e| self.failure(e))?
                        .to_le_bytes(),
                );
            }
            Ok(hex(&hash.finalize()))
        })?)
    }
    fn pattern_batches(
        &self,
        beside: u64,
        per_row: u64,
        budget: &mut MemoryBudget,
        each: &mut dyn FnMut(&DataFrame) -> Result<u64, L2dError>,
    ) -> Result<(), L2dError> {
        self.pattern_text_batches(true, beside, per_row, budget, each)?;
        Ok(())
    }
}

#[cfg(test)]
mod snapshot_tests {
    use super::*;
    use crate::{LogFlags, VectorOrigin, rows_frame};
    use l2d_core::patterns::PatternStore;
    use l2d_core::{EncoderIdentity, Label, LogRecord, LogsFrame, MemorySettings, ProjectPaths};
    use std::path::PathBuf;
    fn identity() -> EncoderIdentity {
        EncoderIdentity {
            name: "pattern-snapshot".into(),
            revision: "a".repeat(64),
            dimension: 4,
        }
    }
    fn budget(usable: u64) -> MemoryBudget {
        MemoryBudget::observe_with(
            &MemorySettings {
                memory_limit_bytes: Some(l2d_core::memory::PROCESS_BASELINE_BYTES + usable),
                ..Default::default()
            },
            || Ok(8 * 1024 * 1024 * 1024),
        )
        .unwrap()
    }
    fn add(store: &mut Store, text: String) {
        let logs = LogsFrame::from_records(&[LogRecord {
            text,
            label: Label::Unknown,
            group: None,
            first_position: 1,
            occurrences: 1,
        }])
        .unwrap();
        let rows = rows_frame(&logs, "test", &[1., 0., 0., 0.], 4, &[LogFlags::default()]).unwrap();
        store
            .add_with(
                &rows,
                VectorOrigin::without_release(&identity()),
                &mut budget(512 * 1024 * 1024),
            )
            .unwrap();
    }
    #[test]
    fn longer_writer_child() {
        let Some(root) = std::env::var_os("L2D_PATTERN_LONGER_WRITER") else {
            return;
        };
        let mut store = Store::open(&ProjectPaths::new(root), "s").unwrap();
        add(&mut store, "x".repeat(1024 * 1024));
    }
    struct Trace {
        root: PathBuf,
        fired: bool,
        error: Option<String>,
    }
    // SAFETY: registered only for SQLITE_TRACE_STMT; SQLite supplies a valid SQL
    // C string and our live exclusive Trace pointer. No panic crosses this callback.
    unsafe extern "C" fn before_begin(
        _: u32,
        context: *mut std::ffi::c_void,
        _: *mut std::ffi::c_void,
        sql: *mut std::ffi::c_void,
    ) -> i32 {
        let trace = unsafe { &mut *context.cast::<Trace>() };
        let sql = unsafe { std::ffi::CStr::from_ptr(sql.cast()) }.to_bytes();
        if !trace.fired && sql.starts_with(b"BEGIN") {
            trace.fired = true;
            let result = std::env::current_exe().and_then(|exe| {
                std::process::Command::new(exe)
                    .args([
                        "--exact",
                        "marks::snapshot_tests::longer_writer_child",
                        "--nocapture",
                    ])
                    .env("L2D_PATTERN_LONGER_WRITER", &trace.root)
                    .output()
            });
            match result {
                Ok(output) if output.status.success() => {}
                Ok(output) => {
                    trace.error = Some(String::from_utf8_lossy(&output.stderr).into_owned())
                }
                Err(e) => trace.error = Some(e.to_string()),
            }
        }
        0
    }
    #[test]
    fn concurrent_longer_text_is_measured_inside_read_snapshot() {
        let root = std::env::temp_dir().join(format!("l2d-pattern-longer-{}", std::process::id()));
        std::fs::create_dir_all(&root).unwrap();
        let paths = ProjectPaths::new(&root);
        let id = identity();
        let mut store = Store::create(&paths, "s", VectorOrigin::without_release(&id)).unwrap();
        add(&mut store, "short".into());
        let mut trace = Trace {
            root: root.clone(),
            fired: false,
            error: None,
        };
        // SAFETY: connection remains live, callback userdata is pinned on this stack
        // until the callback is unregistered immediately after the synchronous read.
        let native_before = unsafe {
            let rc = rusqlite::ffi::sqlite3_trace_v2(
                store.connection.handle(),
                rusqlite::ffi::SQLITE_TRACE_STMT as u32,
                Some(before_begin),
                (&mut trace as *mut Trace).cast(),
            );
            assert_eq!(rc, rusqlite::ffi::SQLITE_OK);
            rusqlite::ffi::sqlite3_memory_highwater(1);
            rusqlite::ffi::sqlite3_memory_used()
        };
        let mut seen = 0;
        let mut b = budget(17 * 1024 * 1024);
        let held = b.held_bytes();
        let result = store.pattern_batches(0, 0, &mut b, &mut |rows| {
            seen += rows.height();
            Ok(0)
        });
        // SAFETY: connection is still live; unregister before dropping Trace.
        let native_peak = unsafe {
            rusqlite::ffi::sqlite3_trace_v2(
                store.connection.handle(),
                0,
                None,
                std::ptr::null_mut(),
            );
            rusqlite::ffi::sqlite3_memory_highwater(0) - native_before
        };
        assert!(trace.fired, "writer must run exactly at BEGIN");
        assert!(trace.error.is_none(), "writer error: {:?}", trace.error);
        assert_eq!(store.longest_text_bytes().unwrap(), 1024 * 1024);
        println!(
            "concurrent longest-text read: native peak growth={native_peak}, callback rows={seen}, result={result:?}"
        );
        assert!(
            result.is_err(),
            "must refuse before reading an unadmitted long row"
        );
        assert_eq!(seen, 0);
        assert!(native_peak < 1024 * 1024);
        assert_eq!(b.held_bytes(), held);
        drop(store);
        std::fs::remove_dir_all(root).unwrap();
    }
}
