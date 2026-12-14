//! Redaction: proposed fragments and confirmed rules (requirements 16.4, 16.5, 16.12;
//! task 1.22).
//!
//! The fixture is `tests/fixtures/mini-labelled.csv` (169 logs read by the CSV adapter;
//! row 121 is skipped). Its requests all go to `localhost:8080`; the marked logs below
//! are the SQL injections found by a regular expression, as an analyst would mark them.
//! The expected counts are computed here from the texts, independently of the code
//! under test: the host and the endpoint paths of the fixture occur in a text only
//! where the code cuts them as fragments (each is followed by `?`, a space or the end),
//! so a plain substring test gives the number of logs they occur in.

use std::collections::BTreeMap;
use std::io::Write;
use std::path::{Path, PathBuf};

use l2d_baseline::redact::{
    DEFAULT_PLACEHOLDER, FragmentKind, MIN_LOGS, RedactionInput, RedactionProposals,
    RedactionRules, RedactionSettings, candidate_fragments, propose_redactions,
};
use l2d_baseline::{BaselineScorer, BaselineSettings, CharHasher, HashingSettings, RoutingMode};
use l2d_core::marks::{MarkQuery, MarkSet, MarkStore};
use l2d_core::polars::prelude::{Column, DataFrame};
use l2d_core::{
    InputAdapter, InputSummary, L2dError, Label, LabelledAdapter, LabelledFormat, LinesAdapter,
    LogsFrame, MemoryBudget, MemorySettings, ProjectPaths, RedactionKind, RedactionRule,
    ZipInputSettings,
};
use sha2::{Digest, Sha256};

// The test `unreadable_spilled_marks_fail_the_actual_matching_consumer` stays in this file:
// it starts this binary again with `--exact` and its own name (the string stands in the test),
// which a path with a module segment would not match. The banner of section A store stays
// above it, and so do `FixtureStore` and its `impl` blocks, which that test, `a_store.rs` and
// `refusals.rs` name; the section's other test is in `a_store.rs`. The consts, `Scratch` and the
// other helpers stay here because children reach them, except `split`, `count_containing` and
// `record_position` (through `split`), which only `proposals.rs` reaches and which went with it.
// libtest starts tests in the order of their full paths: `a_store` sorts first, so
// `a_store_mark_set_gives_the_proposals_of_the_same_logs` is still the first test started, as
// at HEAD. Nothing in this binary measures, and no test prints a figure.
mod a_store;
mod counters;
mod proposals;
mod refusals;
mod rules;

const GIB: u64 = 1024 * 1024 * 1024;
const SQL_INJECTION: &str = r"(?i)union(\s|\+)+select";
const DROP_TABLE: &str = r"(?i)drop(\s|\+)+table";
const HOST: &str = "localhost:8080";
const ANADIR: &str = "/tienda1/publico/anadir.jsp";

/// A directory of its own in the system temp folder, removed when dropped.
struct Scratch {
    dir: PathBuf,
}

impl Scratch {
    fn new(name: &str) -> Self {
        let dir =
            std::env::temp_dir().join(format!("l2d-baseline-redact-{}-{name}", std::process::id()));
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

    /// A text file of one log per line.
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

/// Every text of the fixture's 200 data rows, in order (repeats included, and the text
/// of row 121, which has a field too few for the CSV adapter).
fn fixture_lines() -> Vec<String> {
    let text = std::fs::read_to_string(fixture_path()).unwrap();
    let mut records = first_fields(&text);
    records.remove(0);
    records
}

/// The first field of every CSV record (a small reader for the fixture's quoting; every
/// record of the fixture ends with a line feed).
fn first_fields(text: &str) -> Vec<String> {
    let mut records = Vec::new();
    let mut field = String::new();
    let mut first = true;
    let mut quoted = false;
    let mut chars = text.chars().peekable();
    while let Some(ch) = chars.next() {
        match ch {
            '"' if quoted && chars.peek() == Some(&'"') => {
                chars.next();
                if first {
                    field.push('"');
                }
            }
            '"' => quoted = !quoted,
            ',' if !quoted => first = false,
            '\n' if !quoted => {
                records.push(std::mem::take(&mut field));
                first = true;
            }
            '\r' if !quoted => {}
            other => {
                if first {
                    field.push(other);
                }
            }
        }
    }
    records
}

fn texts(logs: &LogsFrame) -> Vec<String> {
    logs.records().map(|record| record.text).collect()
}

fn mark_fixture(pattern: &str) -> (MarkSet, LogsFrame, InputSummary, MemoryBudget) {
    let (logs, summary, budget) = read_fixture();
    let set = MarkSet::mark(
        "attacks",
        Label::Bad,
        MarkQuery::Regex {
            pattern: pattern.into(),
        },
        &logs,
        &summary,
        &budget,
    )
    .unwrap();
    (set, logs, summary, budget)
}

fn propose_file(
    set: &MarkSet,
    logs: &LogsFrame,
    summary: &InputSummary,
    budget: &mut MemoryBudget,
    settings: &RedactionSettings,
) -> RedactionProposals {
    propose_redactions(
        set,
        RedactionInput::File { logs, summary },
        settings,
        budget,
    )
    .unwrap()
}

/// The proposals as `fragment -> (marked, unmarked)`, in their order.
fn table(proposals: &RedactionProposals) -> Vec<(String, u64, u64)> {
    proposals
        .proposals
        .iter()
        .map(|p| (p.fragment.clone(), p.marked, p.unmarked))
        .collect()
}

// ---------------------------------------------------------------------------------------
// A store
// ---------------------------------------------------------------------------------------

/// The fixture's logs as a store would hand them out: ids are the SHA-256 of the text.
struct FixtureStore {
    rows: Vec<(String, String)>,
    hash: String,
}

#[test]
fn unreadable_spilled_marks_fail_the_actual_matching_consumer() {
    const CHILD: &str = "L2D_TEST_CORRUPT_MARK_IDS";
    if std::env::var_os(CHILD).is_none() {
        let root = std::env::temp_dir().join(format!("l2d-corrupt-ids-{}", std::process::id()));
        std::fs::create_dir_all(&root).unwrap();
        let output = std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "unreadable_spilled_marks_fail_the_actual_matching_consumer",
                "--nocapture",
            ])
            .env(CHILD, "1")
            .env("TEMP", &root)
            .env("TMP", &root)
            .env("TMPDIR", &root)
            .output()
            .unwrap();
        std::fs::remove_dir_all(root).unwrap();
        assert!(
            output.status.success(),
            "{}\n{}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
        return;
    }
    let root = std::env::temp_dir();
    let paths = ProjectPaths::new(root.join("project"));
    let texts: Vec<_> = (0..1000)
        .map(|index| format!("attack unique {index}"))
        .collect();
    let store = FixtureStore::new(&texts);
    let mut budget = MemoryBudget::observe(&MemorySettings::default()).unwrap();
    let memory = MarkSet::mark_store(
        "attacks",
        Label::Bad,
        MarkQuery::Phrase {
            phrase: "attack".into(),
        },
        &store,
        &mut budget,
    )
    .unwrap();
    memory.save(&paths, &budget).unwrap();
    let disk = MarkSet::load(&paths, "attacks", &budget).unwrap();
    assert!(disk.ids_spilled());
    // This child owns its entire temporary root. Corrupt only its spill run files,
    // after deserialization, to exercise a failure during matching rather than load.
    let mut corrupted = 0;
    for directory in std::fs::read_dir(&root).unwrap() {
        let directory = directory.unwrap();
        if directory
            .file_name()
            .to_string_lossy()
            .starts_with("l2d-mark-ids-")
        {
            for file in std::fs::read_dir(directory.path()).unwrap() {
                std::fs::OpenOptions::new()
                    .write(true)
                    .open(file.unwrap().path())
                    .unwrap()
                    .set_len(0)
                    .unwrap();
                corrupted += 1;
            }
        }
    }
    assert!(corrupted > 0);
    assert!(disk.try_eq(&memory).is_err());
    assert!(disk.to_file_bytes().is_err());
    assert!(disk.save(&paths, &budget).is_err());
    let error = propose_redactions(
        &disk,
        RedactionInput::Store(&store),
        &RedactionSettings::default(),
        &mut budget,
    )
    .unwrap_err();
    assert!(error.to_string().contains("ID file ended early"), "{error}");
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
