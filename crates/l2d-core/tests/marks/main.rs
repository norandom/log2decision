//! Mark sets: the analyst's marked logs (requirements 16.1, 16.3, 16.12; task 1.21).
//!
//! The fixture is `tests/fixtures/mini-labelled.csv`: 200 data rows. A log is a
//! distinct text, named by the position of its first occurrence (the data-row index
//! for CSV, the packed entry and line for an archive). Row 121 has two
//! fields and is skipped by the CSV adapter, so the adapter gives 169 logs. The expected
//! positions below were read off the fixture by hand: the four rows with
//! `UNION SELECT` are the first occurrences at 7, 57, 83 and 188 (rows 64, 146 and 192
//! repeat three of them), and the eight rows that drop a table are at 8, 27, 46, 52,
//! 65, 84, 170 and 189.

use std::io::Write;
use std::path::{Path, PathBuf};

use std::cell::Cell;

use l2d_core::marks::{MarkQuery, MarkSet, MarkStore};
use l2d_core::polars::prelude::DataFrame;
use l2d_core::{
    ArchivePosition, InputAdapter, InputSummary, L2dError, Label, LabelledAdapter, LabelledFormat,
    LogsFrame, MemoryBudget, MemorySettings, ProjectPaths, ZipInputSettings,
};

mod limits;
mod marking;
mod saved;

const UNION_SELECT: [u64; 4] = [7, 57, 83, 188];
const DROP_TABLE: [u64; 8] = [8, 27, 46, 52, 65, 84, 170, 189];
const DROP_TABLE_PATTERN: &str = r"(?i)drop(\s|\+)+table";

/// A directory of its own in the system temp folder, removed when dropped.
struct Scratch {
    dir: PathBuf,
}

impl Scratch {
    fn new(name: &str) -> Self {
        let dir =
            std::env::temp_dir().join(format!("l2d-core-marks-{}-{name}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        Self { dir }
    }

    fn project(&self) -> ProjectPaths {
        ProjectPaths::new(self.dir.join("project"))
    }

    /// An archive called `name` whose entries are `(entry path, lines)`, deflated.
    fn archive(&self, name: &str, entries: &[(&str, &[String])]) -> PathBuf {
        let path = self.dir.join(name);
        let file = std::io::BufWriter::new(std::fs::File::create(&path).unwrap());
        let mut writer = zip::ZipWriter::new(file);
        for (entry, lines) in entries {
            writer
                .start_file(*entry, zip::write::SimpleFileOptions::default())
                .unwrap();
            for line in *lines {
                writer.write_all(line.as_bytes()).unwrap();
                writer.write_all(b"\n").unwrap();
            }
        }
        writer.finish().unwrap().flush().unwrap();
        path
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.dir);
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

fn budget() -> MemoryBudget {
    MemoryBudget::observe(&MemorySettings::default()).unwrap()
}

/// The fixture read as the tool reads it: the logs frame and the summary.
fn read(path: &Path) -> (LogsFrame, InputSummary, MemoryBudget) {
    let mut budget = budget();
    let (logs, summary, _) = LabelledAdapter::new(LabelledFormat::Csv)
        .read_with(path, &mut budget)
        .unwrap();
    (logs, summary, budget)
}

/// Every text of the fixture's 200 data rows, in order (repeats included, and the text
/// of row 121, which has a field too few for the adapter).
fn fixture_lines() -> Vec<String> {
    let mut reader = csv::ReaderBuilder::new()
        .flexible(true)
        .from_path(fixture_path())
        .unwrap();
    reader
        .records()
        .map(|record| record.unwrap()[0].to_string())
        .collect()
}

fn texts(logs: &LogsFrame) -> Vec<String> {
    logs.records().map(|record| record.text).collect()
}

fn mark(query: MarkQuery) -> MarkSet {
    let (logs, summary, budget) = read(&fixture_path());
    MarkSet::mark("attacks", Label::Bad, query, &logs, &summary, &budget).unwrap()
}
