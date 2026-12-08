//! Zip archives as input (requirement 13; task 1.16): entries read without unpacking,
//! in batches, with the same records, counts and summary as the unpacked files.
//!
//! The archives are built in a scratch directory: the ordinary ones by the `zip` crate
//! (a dev-dependency; the tool reads archives with its own code, so the crate is a
//! second opinion on the format), the hostile ones byte by byte.

use std::collections::HashMap;
use std::io::Write;
use std::path::{Path, PathBuf};

use l2d_core::input::content_sha256;
use l2d_core::zip_input::{DEFAULT_MAX_RECORD_BYTES, MAX_RECORD_BYTES};
use l2d_core::{
    ArchivePosition, ArchiveSummary, EntrySkip, InputAdapter, L2dError, Label, LinesAdapter,
    LogRecord, MemoryBudget, MemorySettings, ZipInput, ZipInputSettings,
};

mod entries;
mod equality;
mod settings;
mod structure;

const MIB: u64 = 1024 * 1024;
const GIB: u64 = 1024 * MIB;

// --- Helpers -------------------------------------------------------------------------------

/// A scratch directory in the system temp folder, removed when dropped.
struct Scratch {
    dir: PathBuf,
}

impl Scratch {
    fn new(name: &str) -> Self {
        let dir = std::env::temp_dir().join(format!("l2d-core-zip-{}-{name}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        Self { dir }
    }

    fn write(&self, name: &str, bytes: &[u8]) -> PathBuf {
        let path = self.dir.join(name);
        std::fs::write(&path, bytes).unwrap();
        path
    }

    /// The names of what is in the directory, sorted.
    fn listing(&self) -> Vec<String> {
        let mut names: Vec<String> = std::fs::read_dir(&self.dir)
            .unwrap()
            .map(|entry| entry.unwrap().file_name().to_string_lossy().into_owned())
            .collect();
        names.sort();
        names
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.dir);
    }
}

/// A budget with plenty of free memory; `limit` and `batch_rows` as the analyst's.
fn budget(limit: Option<u64>, batch_rows: Option<u64>) -> MemoryBudget {
    let settings = MemorySettings {
        memory_limit_bytes: limit,
        max_batch_rows: batch_rows,
        ..MemorySettings::default()
    };
    MemoryBudget::observe_with(&settings, || Ok(64 * GIB)).unwrap()
}

fn patterns(entries: &[&str]) -> ZipInputSettings {
    ZipInputSettings {
        entries: entries.iter().map(ToString::to_string).collect(),
        ..ZipInputSettings::default()
    }
}

/// What reading an archive to its end gave.
#[derive(Debug)]
struct ArchiveRead {
    /// The rows of all batches in the order they came, with the occurrence counts of
    /// the whole archive.
    rows: Vec<LogRecord>,
    summary: ArchiveSummary,
    /// The largest number of rows one batch held.
    largest_batch: usize,
}

impl ArchiveRead {
    fn texts(&self) -> Vec<&str> {
        self.rows.iter().map(|row| row.text.as_str()).collect()
    }

    fn entry(&self, path: &str) -> &l2d_core::EntryReport {
        self.summary
            .entries
            .iter()
            .find(|entry| entry.path == path)
            .unwrap_or_else(|| panic!("no entry {path} in {:?}", self.summary.entries))
    }

    /// Entry path, line and reason of every skipped record.
    fn skipped(&self) -> Vec<(String, u64, String)> {
        self.summary
            .input
            .skipped
            .iter()
            .map(|record| {
                let (path, line) = self.summary.locate(record.position).unwrap();
                (path.to_string(), line, record.reason.clone())
            })
            .collect()
    }
}

fn read_with(
    path: &Path,
    settings: &ZipInputSettings,
    budget: &mut MemoryBudget,
) -> Result<ArchiveRead, L2dError> {
    let mut input = ZipInput::open(path, settings, budget)?;
    let mut rows = Vec::new();
    let mut largest_batch = 0;
    for batch in input.batches(budget) {
        let batch = batch?;
        assert!(
            !batch.is_empty(),
            "a batch without new texts is not handed out"
        );
        largest_batch = largest_batch.max(batch.len());
        rows.extend(batch.records());
    }
    for row in &mut rows {
        row.occurrences = u32::try_from(input.occurrences(&row.text)).unwrap();
    }
    assert!(input.batch_plan().is_some(), "the plan of a completed read");
    Ok(ArchiveRead {
        rows,
        summary: input.finish(),
        largest_batch,
    })
}

fn read(path: &Path, settings: &ZipInputSettings) -> ArchiveRead {
    read_with(path, settings, &mut budget(None, None))
        .unwrap_or_else(|error| panic!("{}: {error}", path.display()))
}

fn open_error(path: &Path, settings: &ZipInputSettings) -> L2dError {
    let budget = budget(None, None);
    match ZipInput::open(path, settings, &budget) {
        Ok(_) => panic!("{} was opened", path.display()),
        Err(error) => error,
    }
}

// --- Archives written by the `zip` crate ---------------------------------------------------

#[derive(Clone, Copy, PartialEq)]
enum Pack {
    Stored,
    Deflated,
    /// Deflated with the zip64 fields written for the entry.
    Large,
}

fn crate_zip(entries: &[(&str, &[u8], Pack)]) -> Vec<u8> {
    let mut writer = zip::ZipWriter::new(std::io::Cursor::new(Vec::new()));
    for (name, content, pack) in entries {
        let options = zip::write::SimpleFileOptions::default()
            .compression_method(match pack {
                Pack::Stored => zip::CompressionMethod::Stored,
                Pack::Deflated | Pack::Large => zip::CompressionMethod::Deflated,
            })
            .large_file(*pack == Pack::Large);
        writer.start_file(*name, options).unwrap();
        writer.write_all(content).unwrap();
    }
    writer.finish().unwrap().into_inner()
}

fn gzip(content: &[u8]) -> Vec<u8> {
    let mut encoder = flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::default());
    encoder.write_all(content).unwrap();
    encoder.finish().unwrap()
}

// --- Archives written byte by byte ---------------------------------------------------------

/// One entry of a hand-made archive; every field is written as given, true or not.
#[derive(Clone)]
struct RawEntry {
    name: Vec<u8>,
    method: u16,
    flags: u16,
    /// The bytes in the archive.
    data: Vec<u8>,
    crc: u32,
    /// The size the directory declares for the content.
    size: u32,
    made_by: u16,
    external: u32,
    /// Sizes and offset are written to the directory as zip64 fields.
    zip64: bool,
}

fn crc32(bytes: &[u8]) -> u32 {
    let mut crc = flate2::Crc::new();
    crc.update(bytes);
    crc.sum()
}

impl RawEntry {
    fn stored(name: &str, content: &[u8]) -> Self {
        Self {
            name: name.as_bytes().to_vec(),
            method: 0,
            flags: 1 << 11,
            data: content.to_vec(),
            crc: crc32(content),
            size: content.len() as u32,
            made_by: 20,
            external: 0,
            zip64: false,
        }
    }

    fn deflated(name: &str, content: &[u8]) -> Self {
        let mut encoder =
            flate2::write::DeflateEncoder::new(Vec::new(), flate2::Compression::default());
        encoder.write_all(content).unwrap();
        Self {
            method: 8,
            data: encoder.finish().unwrap(),
            ..Self::stored(name, content)
        }
    }
}

/// A hand-made archive and where its parts are.
struct RawZip {
    bytes: Vec<u8>,
    /// Where the data of each entry starts.
    data_at: Vec<usize>,
    /// Where the central header of each entry starts.
    central_at: Vec<usize>,
    /// Where the end record starts.
    end_at: usize,
}

fn raw_zip(entries: &[RawEntry]) -> RawZip {
    let mut bytes = Vec::new();
    let mut local_at = Vec::new();
    let mut data_at = Vec::new();
    for entry in entries {
        local_at.push(bytes.len());
        bytes.extend_from_slice(b"PK\x03\x04");
        bytes.extend_from_slice(&20u16.to_le_bytes());
        bytes.extend_from_slice(&entry.flags.to_le_bytes());
        bytes.extend_from_slice(&entry.method.to_le_bytes());
        bytes.extend_from_slice(&[0; 4]);
        bytes.extend_from_slice(&entry.crc.to_le_bytes());
        bytes.extend_from_slice(&(entry.data.len() as u32).to_le_bytes());
        bytes.extend_from_slice(&entry.size.to_le_bytes());
        bytes.extend_from_slice(&(entry.name.len() as u16).to_le_bytes());
        bytes.extend_from_slice(&0u16.to_le_bytes());
        bytes.extend_from_slice(&entry.name);
        data_at.push(bytes.len());
        bytes.extend_from_slice(&entry.data);
    }
    let directory_at = bytes.len();
    let mut central_at = Vec::new();
    for (entry, local) in entries.iter().zip(&local_at) {
        central_at.push(bytes.len());
        bytes.extend_from_slice(b"PK\x01\x02");
        bytes.extend_from_slice(&entry.made_by.to_le_bytes());
        bytes.extend_from_slice(&20u16.to_le_bytes());
        bytes.extend_from_slice(&entry.flags.to_le_bytes());
        bytes.extend_from_slice(&entry.method.to_le_bytes());
        bytes.extend_from_slice(&[0; 4]);
        bytes.extend_from_slice(&entry.crc.to_le_bytes());
        if entry.zip64 {
            bytes.extend_from_slice(&[0xff; 8]);
        } else {
            bytes.extend_from_slice(&(entry.data.len() as u32).to_le_bytes());
            bytes.extend_from_slice(&entry.size.to_le_bytes());
        }
        bytes.extend_from_slice(&(entry.name.len() as u16).to_le_bytes());
        bytes.extend_from_slice(&(if entry.zip64 { 28u16 } else { 0 }).to_le_bytes());
        bytes.extend_from_slice(&[0; 6]);
        bytes.extend_from_slice(&entry.external.to_le_bytes());
        if entry.zip64 {
            bytes.extend_from_slice(&[0xff; 4]);
        } else {
            bytes.extend_from_slice(&(*local as u32).to_le_bytes());
        }
        bytes.extend_from_slice(&entry.name);
        if entry.zip64 {
            bytes.extend_from_slice(&1u16.to_le_bytes());
            bytes.extend_from_slice(&24u16.to_le_bytes());
            bytes.extend_from_slice(&u64::from(entry.size).to_le_bytes());
            bytes.extend_from_slice(&(entry.data.len() as u64).to_le_bytes());
            bytes.extend_from_slice(&(*local as u64).to_le_bytes());
        }
    }
    let end_at = bytes.len();
    bytes.extend_from_slice(b"PK\x05\x06");
    bytes.extend_from_slice(&[0; 4]);
    bytes.extend_from_slice(&(entries.len() as u16).to_le_bytes());
    bytes.extend_from_slice(&(entries.len() as u16).to_le_bytes());
    bytes.extend_from_slice(&((end_at - directory_at) as u32).to_le_bytes());
    bytes.extend_from_slice(&(directory_at as u32).to_le_bytes());
    bytes.extend_from_slice(&0u16.to_le_bytes());
    RawZip {
        bytes,
        data_at,
        central_at,
        end_at,
    }
}

fn put_u16(bytes: &mut [u8], at: usize, value: u16) {
    bytes[at..at + 2].copy_from_slice(&value.to_le_bytes());
}

fn put_u32(bytes: &mut [u8], at: usize, value: u32) {
    bytes[at..at + 4].copy_from_slice(&value.to_le_bytes());
}

fn put_u64(bytes: &mut [u8], at: usize, value: u64) {
    bytes[at..at + 8].copy_from_slice(&value.to_le_bytes());
}

/// The last place `needle` occurs at.
fn last_of(bytes: &[u8], needle: &[u8]) -> usize {
    bytes
        .windows(needle.len())
        .rposition(|window| window == needle)
        .expect("the bytes are there")
}
