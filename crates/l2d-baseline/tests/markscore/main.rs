//! A score fitted from a mark set (requirements 16.6, 16.7, 16.8, 16.3, 6.1, 6.6; task
//! 1.23).
//!
//! The fixture is `tests/fixtures/mini-labelled.csv` (169 logs read by the CSV adapter).
//! Its labels play no part: the analyst's marks are the labels. The marked logs are found
//! by a regular expression or named by position, as an analyst would mark them.

use std::io::Write;
use std::path::{Path, PathBuf};

use l2d_baseline::markscore::{GroupKeyRule, MarkFitSettings, OtherClass, fit_from_marks};
use l2d_baseline::redact::{RedactionInput, RedactionRules, RedactionSettings, propose_redactions};
use l2d_baseline::scorer::MARK_SET_SCORER_KIND;
use l2d_baseline::{BaselineScorer, BaselineSettings};
use l2d_core::marks::{MarkQuery, MarkSet, MarkStore};
use l2d_core::memory::PROCESS_BASELINE_BYTES;
use l2d_core::polars::prelude::{Column, DataFrame};
use l2d_core::{
    InputAdapter, InputSummary, L2dError, Label, LabelledAdapter, LabelledFormat, LinesAdapter,
    LogsFrame, MemoryBudget, MemorySettings, ProjectPaths, RedactionKind, RedactionRule,
    ZipInputSettings,
};
use sha2::{Digest, Sha256};

// No test stays in this file. The consts, `Scratch` and the helpers stay here because
// children reach them. Two children use `FixtureStore`, so its type, inherent impl and
// `MarkStore` impl stay here. The `SelectionStore` impl is in `memory.rs`.
// libtest starts tests in the order of their full paths: `counts` holds section De-selection
// (16.3) and the child of section An archive and a store is called `store_and_archive`, so
// that `a_de_selected_log_is_kept_out_of_fitting_and_out_of_the_proposals` still sorts first,
// as at HEAD. Nothing in this binary measures, and no test prints a figure.
mod counts;
mod memory;
mod other_class;
mod rules;
mod saved;
mod store_and_archive;

const GIB: u64 = 1024 * 1024 * 1024;
const MIB: u64 = 1024 * 1024;
const SQL_INJECTION: &str = r"(?i)union(\s|\+)+select";
const DROP_TABLE: &str = r"(?i)drop(\s|\+)+table";
const HOST: &str = "localhost:8080";
const ANADIR: &str = "/tienda1/publico/anadir.jsp";
const BUSCAR: &str = "/tienda1/publico/buscar.jsp";

/// A directory of its own in the system temp folder, removed when dropped.
struct Scratch {
    dir: PathBuf,
}

impl Scratch {
    fn new(name: &str) -> Self {
        let dir = std::env::temp_dir().join(format!(
            "l2d-baseline-markscore-{}-{name}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        Self { dir }
    }

    fn project(&self, name: &str) -> ProjectPaths {
        ProjectPaths::new(self.dir.join(name))
    }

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

    fn lines(&self, name: &str, lines: &[String]) -> PathBuf {
        let path = self.dir.join(name);
        std::fs::write(&path, lines.join("\n") + "\n").unwrap();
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
    MemoryBudget::observe_with(&MemorySettings::default(), || Ok(8 * GIB)).unwrap()
}

fn read_fixture() -> (LogsFrame, InputSummary, MemoryBudget) {
    let mut budget = budget();
    let (logs, summary, _) = LabelledAdapter::new(LabelledFormat::Csv)
        .read_with(&fixture_path(), &mut budget)
        .unwrap();
    (logs, summary, budget)
}

fn settings() -> MarkFitSettings {
    MarkFitSettings {
        baseline: BaselineSettings {
            buckets: 4096,
            ..BaselineSettings::default()
        },
        group_key: None,
    }
}

fn regex(pattern: &str) -> MarkQuery {
    MarkQuery::Regex {
        pattern: pattern.into(),
    }
}

fn mark(
    name: &str,
    label: Label,
    query: MarkQuery,
    logs: &LogsFrame,
    summary: &InputSummary,
) -> MarkSet {
    MarkSet::mark(name, label, query, logs, summary, &budget()).unwrap()
}

fn texts(logs: &LogsFrame) -> Vec<String> {
    logs.records().map(|record| record.text).collect()
}

fn positions(logs: &LogsFrame) -> Vec<u64> {
    logs.records().map(|record| record.first_position).collect()
}

fn literal(fragment: &str) -> RedactionRule {
    RedactionRule {
        kind: RedactionKind::Literal,
        fragment: fragment.into(),
        placeholder: "\u{1a}".into(),
    }
}

fn refusal(error: L2dError) -> String {
    match error {
        L2dError::Refused { reason } => reason,
        other => panic!("expected a refusal, got {other:?}"),
    }
}

// Helpers of section An archive and a store from here on (banner: `store_and_archive.rs`).
/// The fixture's logs as a store would hand them out: ids are the SHA-256 of the text.
struct FixtureStore {
    rows: Vec<(String, String)>,
    hash: String,
}

impl FixtureStore {
    fn new(texts: &[String]) -> Self {
        let rows: Vec<(String, String)> = texts
            .iter()
            .map(|text| {
                (
                    format!("{:x}", Sha256::digest(text.as_bytes())),
                    text.clone(),
                )
            })
            .collect();
        let mut ids: Vec<&str> = rows.iter().map(|(id, _)| id.as_str()).collect();
        ids.sort_unstable();
        let hash = format!("{:x}", Sha256::digest(ids.concat().as_bytes()));
        Self { rows, hash }
    }
}

impl MarkStore for FixtureStore {
    fn store_name(&self) -> &str {
        "fixture"
    }

    fn content_sha256(&self, _budget: &mut MemoryBudget) -> Result<String, L2dError> {
        Ok(self.hash.clone())
    }

    fn phrase_ids(
        &self,
        phrase: &str,
        _id_bytes: u64,
        _budget: &mut MemoryBudget,
        each: &mut dyn FnMut(&str),
    ) -> Result<(), L2dError> {
        for (id, text) in &self.rows {
            if text.contains(phrase) {
                each(id);
            }
        }
        Ok(())
    }

    fn text_batches(
        &self,
        _beside: u64,
        _per_row: u64,
        _budget: &mut MemoryBudget,
        each: &mut dyn FnMut(&DataFrame) -> Result<u64, L2dError>,
    ) -> Result<(), L2dError> {
        for (number, chunk) in self.rows.chunks(10).enumerate() {
            let seq: Vec<i64> = (0..chunk.len())
                .map(|row| (number * 10 + row) as i64)
                .collect();
            let ids: Vec<&str> = chunk.iter().map(|(id, _)| id.as_str()).collect();
            let texts: Vec<&str> = chunk.iter().map(|(_, text)| text.as_str()).collect();
            let frame = DataFrame::new(vec![
                Column::new("seq".into(), seq),
                Column::new("id".into(), ids),
                Column::new("text".into(), texts),
            ])
            .unwrap();
            each(&frame)?;
        }
        Ok(())
    }
}
