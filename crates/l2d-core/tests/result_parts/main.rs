//! Result parts on disk and deduplication on disk (requirements 13.11 and 13.12; task
//! 1.17), on work directories and archives written into a temporary directory.

use std::io::Write;
use std::path::{Path, PathBuf};

use l2d_core::parts::{
    MANIFEST_FILE, PartTable, PartWriter, WorkDir, free_disk_bytes, read_part, write_manifest,
};
use l2d_core::polars::prelude::{Column, DataFrame};
use l2d_core::{
    ArchiveSummary, FreezeDiskCheck, L2dError, LogsFrame, MemoryBudget, MemorySettings, ZipInput,
    ZipInputSettings,
};
use sha2::{Digest, Sha256};

mod dedup;
mod dedup_limits;
mod freeze;
mod parts;

const MIB: u64 = 1024 * 1024;
const GIB: u64 = 1024 * MIB;

// --- Helpers -------------------------------------------------------------------------------

/// A scratch directory in the system temp folder, removed when dropped.
struct Scratch {
    dir: PathBuf,
}

impl Scratch {
    fn new(name: &str) -> Self {
        let dir =
            std::env::temp_dir().join(format!("l2d-core-parts-{}-{name}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        Self { dir }
    }

    fn write(&self, name: &str, bytes: &[u8]) -> PathBuf {
        let path = self.dir.join(name);
        std::fs::write(&path, bytes).unwrap();
        path
    }

    fn path(&self, name: &str) -> PathBuf {
        self.dir.join(name)
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.dir);
    }
}

/// Every file and directory below `dir`, relative, sorted.
fn listing(dir: &Path) -> Vec<String> {
    fn walk(root: &Path, dir: &Path, found: &mut Vec<String>) {
        for entry in std::fs::read_dir(dir).unwrap() {
            let path = entry.unwrap().path();
            found.push(
                path.strip_prefix(root)
                    .unwrap()
                    .to_string_lossy()
                    .replace('\\', "/"),
            );
            if path.is_dir() {
                walk(root, &path, found);
            }
        }
    }
    let mut found = Vec::new();
    walk(dir, dir, &mut found);
    found.sort();
    found
}

fn budget(limit: Option<u64>, batch_rows: Option<u64>) -> MemoryBudget {
    let settings = MemorySettings {
        memory_limit_bytes: limit,
        max_batch_rows: batch_rows,
        ..MemorySettings::default()
    };
    MemoryBudget::observe_with(&settings, || Ok(64 * GIB)).unwrap()
}

fn archive(entries: &[(&str, &[u8])]) -> Vec<u8> {
    let mut writer = zip::ZipWriter::new(std::io::Cursor::new(Vec::new()));
    let options = zip::write::SimpleFileOptions::default();
    for (name, content) in entries {
        writer.start_file(*name, options).unwrap();
        writer.write_all(content).unwrap();
    }
    writer.finish().unwrap().into_inner()
}

/// Rows `from..to` of a table with every type a part takes.
fn rows(from: u64, to: u64) -> DataFrame {
    let range = || from..to;
    DataFrame::new(vec![
        Column::new("row".into(), range().collect::<Vec<u64>>()),
        Column::new(
            "text".into(),
            range()
                .map(|row| match row % 4 {
                    0 => None,
                    _ => Some(format!("GET /item/{row} 200 \u{e9}")),
                })
                .collect::<Vec<Option<String>>>(),
        ),
        Column::new(
            "count".into(),
            range().map(|row| row as u32 * 3).collect::<Vec<u32>>(),
        ),
        Column::new(
            "ratio".into(),
            range().map(|row| row as f32 / 7.0).collect::<Vec<f32>>(),
        ),
        Column::new(
            "flag".into(),
            range().map(|row| row % 3 == 0).collect::<Vec<bool>>(),
        ),
    ])
    .unwrap()
}

/// Writes rows `0..total` as the table `scores`, cut at `cuts`.
fn write_table(dir: &WorkDir, total: u64, cuts: &[u64]) -> PartTable {
    let mut writer = PartWriter::new(dir, "scores").unwrap();
    let mut from = 0;
    for to in cuts.iter().copied().chain([total]) {
        writer.write(&mut rows(from, to)).unwrap();
        from = to;
    }
    writer.finish()
}

fn file_sha256(path: &Path) -> String {
    Sha256::digest(std::fs::read(path).unwrap())
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect()
}

/// What reading an archive to its end gave: every row with its count over the archive.
#[derive(Debug, PartialEq)]
struct Read {
    /// Text, packed first position, occurrences over the archive.
    rows: Vec<(String, u64, u32)>,
    summary: ArchiveSummary,
    /// Whether the read went on on disk, and how many texts the set in memory held.
    on_disk: Option<u64>,
}

/// Reads the archive in memory alone: the reference.
fn read_in_memory(path: &Path, settings: &ZipInputSettings, batch_rows: Option<u64>) -> Read {
    let mut budget = budget(None, batch_rows);
    let mut input = ZipInput::open(path, settings, &budget).unwrap();
    let mut rows = Vec::new();
    for batch in input.batches(&mut budget) {
        for record in batch.unwrap().records() {
            rows.push((record.text, record.first_position, 0));
        }
    }
    for row in &mut rows {
        row.2 = u32::try_from(input.occurrences(&row.0)).unwrap();
    }
    assert!(input.disk_dedup().is_none());
    Read {
        rows,
        summary: input.finish(),
        on_disk: None,
    }
}

/// Three entries whose texts repeat inside an entry, across entries and across any
/// batch boundary, with blank lines, an over-long line and a line that is not UTF-8.
fn repeating() -> Vec<u8> {
    let mut first = String::new();
    let mut second = String::new();
    let mut third = Vec::new();
    for line in 0..400u32 {
        first.push_str(&format!("GET /page/{} 200\n", line % 37));
        if line % 50 == 7 {
            first.push('\n');
        }
        second.push_str(&format!("GET /page/{} 200\n", line % 61));
        second.push_str(&format!("POST /form/{} 302\r\n", line % 5));
        third.extend_from_slice(format!("GET /page/{} 200\n", 60 - line % 61).as_bytes());
        third.extend_from_slice(format!("unique line {line} \u{feff}x\n").as_bytes());
    }
    third.extend_from_slice(b"\xff\xfe broken\n");
    third.extend_from_slice(&vec![b'x'; 300]);
    third.extend_from_slice(b"\nlast line\n");
    archive(&[
        ("logs/first.log", first.as_bytes()),
        ("logs/second.log", second.as_bytes()),
        ("third.log", &third),
    ])
}
