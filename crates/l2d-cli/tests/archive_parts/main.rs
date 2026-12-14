//! `l2d baseline score` on a zip archive (requirements 13.11 and 13.12; task 1.17), run
//! as the built binary: the ratios go to Parquet parts in a work directory, one row per
//! distinct log, and the deduplication goes on on disk when it outgrows the memory.

#[path = "../support/mod.rs"]
mod support;

use std::collections::{BTreeMap, BTreeSet};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::sync::atomic::{AtomicU32, Ordering};

use l2d_core::memory::PROCESS_BASELINE_BYTES;
use l2d_core::most_key_file_bytes;
use l2d_core::parts::read_part;
use l2d_core::polars::prelude::Column;
use serde_json::Value;

mod archive_scoring;
mod batching;
mod deduplication;
mod partitions;

const MIB: u64 = 1024 * 1024;

/// A temporary directory with a project in it that holds a fitted baseline `web`,
/// removed when dropped.
struct Scratch {
    root: PathBuf,
}

impl Scratch {
    fn new(name: &str) -> Self {
        static NEXT: AtomicU32 = AtomicU32::new(0);
        let root = std::env::temp_dir().join(format!(
            "l2d-cli-parts-{}-{}-{name}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(root.join("project")).unwrap();
        let scratch = Self { root };
        let mut labelled = String::from("text,label\n");
        for index in 0..40 {
            labelled.push_str(&format!("GET /page/{index} 200,good\n"));
            labelled.push_str(&format!("GET /page/{index}?id=1%27%20OR%201=1-- 500,bad\n"));
        }
        let labelled = scratch.write("labelled.csv", labelled.as_bytes());
        scratch.text(&["baseline", "fit", "--input", &labelled, "--name", "web"]);
        scratch
    }

    fn path(&self, name: &str) -> PathBuf {
        self.root.join(name)
    }

    fn arg(&self, name: &str) -> String {
        self.path(name).to_string_lossy().into_owned()
    }

    fn write(&self, name: &str, bytes: &[u8]) -> String {
        std::fs::write(self.path(name), bytes).unwrap();
        self.arg(name)
    }

    fn run(&self, args: &[&str]) -> Output {
        Command::new(env!("CARGO_BIN_EXE_l2d"))
            .arg("--project")
            .arg(self.root.join("project"))
            .args(args)
            .output()
            .expect("the l2d binary runs")
    }

    /// Runs a command that must succeed with `--json` and returns its document.
    fn json(&self, args: &[&str]) -> Value {
        let mut all = vec!["--json"];
        all.extend_from_slice(args);
        let output = self.run(&all);
        assert_eq!(output.status.code(), Some(0), "{}", stderr(&output));
        assert_eq!(stderr(&output), "");
        serde_json::from_str(&stdout(&output)).unwrap()
    }

    /// Runs a command that must succeed and returns its text output.
    fn text(&self, args: &[&str]) -> String {
        let output = self.run(args);
        assert_eq!(output.status.code(), Some(0), "{}", stderr(&output));
        assert_eq!(stderr(&output), "");
        stdout(&output)
    }

    /// Runs a command that must fail with `code` before it prints a result, and
    /// returns its one line of diagnostics.
    fn fails(&self, args: &[&str], code: i32) -> String {
        let output = self.run(args);
        assert_eq!(output.status.code(), Some(code), "{}", stderr(&output));
        assert_eq!(stdout(&output), "");
        let diagnostics = stderr(&output);
        assert_eq!(diagnostics.lines().count(), 1, "{diagnostics}");
        diagnostics.trim_end().to_string()
    }

    /// Scores the archive `archive` into the work directory `run` with further options.
    fn score(&self, archive: &str, run: &str, more: &[&str]) -> Value {
        let work = self.arg(run);
        let mut args = more.to_vec();
        args.extend_from_slice(&[
            "baseline",
            "score",
            "--input",
            archive,
            "--baseline",
            "web",
            "--work-dir",
            &work,
        ]);
        self.json(&args)
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.root);
    }
}

fn stdout(output: &Output) -> String {
    String::from_utf8(output.stdout.clone()).expect("stdout is UTF-8")
}

fn stderr(output: &Output) -> String {
    support::diagnostics(output)
}

fn gzip(content: &[u8]) -> Vec<u8> {
    let mut encoder = flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::default());
    encoder.write_all(content).unwrap();
    encoder.finish().unwrap()
}

/// An archive with the entries `(name, content)`; a name ending in `/` is a directory.
fn archive(entries: &[(&str, &[u8])]) -> Vec<u8> {
    let mut writer = zip::ZipWriter::new(std::io::Cursor::new(Vec::new()));
    let options = zip::write::SimpleFileOptions::default();
    for (name, content) in entries {
        if name.ends_with('/') {
            writer.add_directory(*name, options).unwrap();
        } else {
            writer.start_file(*name, options).unwrap();
            writer.write_all(content).unwrap();
        }
    }
    writer.finish().unwrap().into_inner()
}

/// The file names in `dir`, sorted.
fn names(dir: &Path) -> Vec<String> {
    let mut names: Vec<String> = std::fs::read_dir(dir)
        .unwrap()
        .map(|entry| entry.unwrap().file_name().to_string_lossy().into_owned())
        .collect();
    names.sort();
    names
}

fn manifest(dir: &Path) -> Value {
    serde_json::from_str(&std::fs::read_to_string(dir.join("manifest.json")).unwrap()).unwrap()
}

fn table<'a>(manifest: &'a Value, name: &str) -> &'a Value {
    manifest["tables"]
        .as_array()
        .unwrap()
        .iter()
        .find(|table| table["name"] == name)
        .unwrap_or_else(|| panic!("no table {name} in {manifest}"))
}

/// One row of the scores table of a run.
#[derive(Debug, Clone, PartialEq)]
struct Scored {
    row: u64,
    entry: u32,
    line: u64,
    text: String,
    ratio: f32,
    no_features: bool,
    occurrences: u32,
}

/// Reads the parts the manifest of `dir` names, checks them against it, and returns
/// the rows of the scores table with their occurrence counts.
fn scored(dir: &Path) -> Vec<Scored> {
    let manifest = manifest(dir);
    let mut rows = Vec::new();
    let mut listed = vec!["manifest.json".to_string()];
    let scores = table(&manifest, "scores");
    for part in scores["parts"].as_array().unwrap() {
        let file = part["file"].as_str().unwrap();
        listed.push(file.to_string());
        let path = dir.join(file);
        assert_eq!(part["bytes"], std::fs::metadata(&path).unwrap().len());
        let frame = read_part(&path).unwrap();
        assert_eq!(part["rows"], frame.height() as u64);
        let names: Vec<&str> = frame
            .get_column_names()
            .into_iter()
            .map(|name| name.as_str())
            .collect();
        assert_eq!(
            names,
            ["row", "entry", "line", "text", "ratio", "no_features"]
        );
        let row = frame.column("row").and_then(Column::u64).unwrap();
        let entry = frame.column("entry").and_then(Column::u32).unwrap();
        let line = frame.column("line").and_then(Column::u64).unwrap();
        let text = frame.column("text").and_then(Column::str).unwrap();
        let ratio = frame.column("ratio").and_then(Column::f32).unwrap();
        let flag = frame.column("no_features").and_then(Column::bool).unwrap();
        for index in 0..frame.height() {
            rows.push(Scored {
                row: row.get(index).unwrap(),
                entry: entry.get(index).unwrap(),
                line: line.get(index).unwrap(),
                text: text.get(index).unwrap().to_string(),
                ratio: ratio.get(index).unwrap(),
                no_features: flag.get(index).unwrap(),
                occurrences: 0,
            });
        }
    }
    assert_eq!(scores["rows"], rows.len() as u64);

    let occurrences = table(&manifest, "occurrences");
    let mut at = 0;
    for part in occurrences["parts"].as_array().unwrap() {
        let file = part["file"].as_str().unwrap();
        listed.push(file.to_string());
        let frame = read_part(&dir.join(file)).unwrap();
        let row = frame.column("row").and_then(Column::u64).unwrap();
        let count = frame.column("occurrences").and_then(Column::u32).unwrap();
        for index in 0..frame.height() {
            assert_eq!(row.get(index).unwrap(), at as u64);
            rows[at].occurrences = count.get(index).unwrap();
            at += 1;
        }
    }
    assert_eq!(at, rows.len(), "one count per row");
    assert_eq!(occurrences["rows"], rows.len() as u64);
    assert_eq!(manifest["rows"], rows.len() as u64);

    // The directory holds the manifest and the parts it names, nothing else.
    listed.sort();
    assert_eq!(names(dir), listed);
    for (index, row) in rows.iter().enumerate() {
        assert_eq!(row.row, index as u64, "rows are numbered in order");
    }
    rows
}

/// Two logs (one of them gzip), a packet capture and a directory.
fn sample() -> Vec<u8> {
    let rotated = gzip(b"GET /b 200\nGET /a 200\nGET /page/3?id=1%27%20OR%201=1-- 500\n");
    let mut capture = b"\xd4\xc3\xb2\xa1".to_vec();
    capture.extend_from_slice(&[0; 64]);
    archive(&[
        ("logs/", b""),
        ("logs/access.log", b"GET /a 200\n\nGET /a 200\nGET /c 404\n"),
        ("logs/access.log.1.gz", &rotated),
        ("capture/eth0.pcap", &capture),
    ])
}

fn rows_hashes(document: &Value) -> Vec<String> {
    document["parts"]["tables"]
        .as_array()
        .unwrap()
        .iter()
        .map(|table| table["rows_sha256"].as_str().unwrap().to_string())
        .collect()
}
