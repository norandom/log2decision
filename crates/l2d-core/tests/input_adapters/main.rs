//! Input adapters, exact-text deduplication and the input summary
//! (requirements 1.1, 1.2, 1.3, 1.4, 1.6).
//!
//! "Position" is the 1-based index of a record in its source: the line number for
//! line-based and JSONL input, the data-row index (header not counted) for CSV input.

use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};

use l2d_core::input::{content_sha256, row_digest, standard_record_end};
use l2d_core::polars::prelude::{Column, DataFrame, DataType};
use l2d_core::{
    Accepted, Dedup, InputAdapter, InputSummary, L2dError, Label, LabelledAdapter, LabelledFormat,
    LinesAdapter, LogRecord, LogsFrame,
};

mod agreement;
mod boundaries;
mod formats;
mod frame;
mod validation;

/// A file in a scratch directory of its own in the system temp folder; the directory
/// is removed when the value is dropped.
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

/// Writes `content` to a file called `name`. Every test uses its own file names, so the
/// directory, named after the process and the file, is not shared between tests.
fn scratch_file(name: &str, content: &[u8]) -> ScratchFile {
    let dir =
        std::env::temp_dir().join(format!("l2d-core-input-test-{}-{name}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join(name);
    std::fs::write(&path, content).unwrap();
    ScratchFile { path }
}

/// The documented logs frame: column names, types and order; nulls only in `group`;
/// rows in order of first occurrence.
fn assert_logs_frame(logs: &LogsFrame) {
    let frame = logs.frame();
    let columns: Vec<(String, DataType)> = frame
        .get_columns()
        .iter()
        .map(|column| (column.name().to_string(), column.dtype().clone()))
        .collect();
    assert_eq!(
        columns,
        [
            ("text".to_string(), DataType::String),
            ("label".to_string(), DataType::String),
            ("group".to_string(), DataType::String),
            ("first_position".to_string(), DataType::UInt64),
            ("occurrences".to_string(), DataType::UInt32),
        ]
    );
    assert_eq!(*frame.schema().as_ref(), LogsFrame::schema());
    for name in ["text", "label", "first_position", "occurrences"] {
        assert_eq!(frame.column(name).unwrap().null_count(), 0, "{name}");
    }
    let positions: Vec<u64> = frame
        .column("first_position")
        .unwrap()
        .u64()
        .unwrap()
        .into_no_null_iter()
        .collect();
    assert!(
        positions.windows(2).all(|pair| pair[0] < pair[1]),
        "rows are in order of first occurrence"
    );
    let labels = frame.column("label").unwrap().str().unwrap();
    assert!(
        labels
            .into_no_null_iter()
            .all(|label| matches!(label, "good" | "bad" | "unknown"))
    );
    assert_eq!(logs.len(), frame.height());
}

/// Reads through the frame interface and returns the row views, after checking that
/// the frame is a documented logs frame and that the row views carry the same data.
trait ReadRecords {
    fn read_records(&self, path: &Path) -> (Vec<LogRecord>, InputSummary);
}

impl<A: InputAdapter> ReadRecords for A {
    fn read_records(&self, path: &Path) -> (Vec<LogRecord>, InputSummary) {
        let (logs, summary) = self.read(path).unwrap();
        assert_logs_frame(&logs);
        let records = logs.to_records();
        assert_eq!(records.len(), logs.len());
        assert_eq!(LogsFrame::from_records(&records).unwrap(), logs);
        (records, summary)
    }
}

fn fixture_path() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("..")
        .join("tests")
        .join("fixtures")
        .join("mini-labelled.csv")
}

fn csv() -> LabelledAdapter {
    LabelledAdapter::new(LabelledFormat::Csv)
}

fn jsonl() -> LabelledAdapter {
    LabelledAdapter::new(LabelledFormat::Jsonl)
}

fn record<'a>(records: &'a [LogRecord], text: &str) -> &'a LogRecord {
    records
        .iter()
        .find(|r| r.text == text)
        .unwrap_or_else(|| panic!("no record with text {text:?}"))
}

/// Design postconditions: every text is unique; `records` = occurrences + skipped.
fn assert_postconditions(records: &[LogRecord], summary: &InputSummary) {
    let texts: HashSet<&str> = records.iter().map(|r| r.text.as_str()).collect();
    assert_eq!(texts.len(), records.len(), "every returned text is unique");
    assert_eq!(summary.distinct_texts, records.len() as u64);
    let occurrences: u64 = records.iter().map(|r| u64::from(r.occurrences)).sum();
    assert_eq!(
        summary.records,
        occurrences + summary.skipped.len() as u64,
        "records = sum of occurrences + skipped"
    );
}

/// What a plain row-by-row pass over a labelled CSV gives: the `csv` crate for the
/// fields and a hash map for the deduplication, with the rules of the adapter
/// (labels without case, empty label or group = none, wrong field count or empty text
/// skipped). Independent of Polars and of the adapter code. Returns the records in
/// order of first occurrence and the skipped positions.
fn reference_csv(bytes: &[u8], text: &str, label: &str, group: &str) -> (Vec<LogRecord>, Vec<u64>) {
    let content = bytes.strip_prefix(b"\xef\xbb\xbf").unwrap_or(bytes);
    let mut reader = csv::ReaderBuilder::new()
        .flexible(true)
        .from_reader(content);
    let headers = reader.headers().unwrap().clone();
    let at = |name: &str| headers.iter().position(|header| header == name).unwrap();
    let (text_at, label_at, group_at) = (at(text), at(label), at(group));

    let mut index: HashMap<String, usize> = HashMap::new();
    let mut seen: Vec<(bool, bool)> = Vec::new();
    let mut records: Vec<LogRecord> = Vec::new();
    let mut skipped = Vec::new();
    for (row_index, row) in reader.records().enumerate() {
        let position = row_index as u64 + 1;
        let row = row.unwrap();
        let label = row.get(label_at).map(|raw| raw.trim().to_ascii_lowercase());
        let label = match label.as_deref() {
            Some("good") => Some(Label::Good),
            Some("bad") => Some(Label::Bad),
            Some("" | "unknown") => Some(Label::Unknown),
            _ => None,
        };
        let (true, Some(label)) = (
            row.len() == headers.len() && !row[text_at].is_empty(),
            label,
        ) else {
            skipped.push(position);
            continue;
        };
        let at = *index.entry(row[text_at].to_string()).or_insert_with(|| {
            records.push(LogRecord {
                text: row[text_at].to_string(),
                label: Label::Unknown,
                group: Some(row[group_at].to_string()).filter(|group| !group.is_empty()),
                first_position: position,
                occurrences: 0,
            });
            seen.push((false, false));
            records.len() - 1
        });
        records[at].occurrences += 1;
        seen[at].0 |= label == Label::Good;
        seen[at].1 |= label == Label::Bad;
    }
    for (record, seen) in records.iter_mut().zip(seen) {
        record.label = match seen {
            (true, false) => Label::Good,
            (false, true) => Label::Bad,
            _ => Label::Unknown,
        };
    }
    (records, skipped)
}
