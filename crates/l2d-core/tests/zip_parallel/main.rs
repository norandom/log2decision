//! Reading several entries of a zip archive at once (task 1.19; requirements 13.8,
//! 13.10, 12.6, 12.9 and 15): the batches, the rows, the occurrence counts and the
//! summary are those of reading one entry after the other, at any batch size, with a
//! damaged entry, with gzip entries and with deduplication on disk; the readers count
//! against the memory limit, and a number of them that does not fit is refused.

use std::io::Write;
use std::path::{Path, PathBuf};

use l2d_core::memory::PROCESS_BASELINE_BYTES;
use l2d_core::zip_input::{DEFAULT_ENTRIES_AT_ONCE, MAX_ENTRIES_AT_ONCE};
use l2d_core::{
    ArchiveSummary, DiskDedup, EntrySkip, L2dError, MemoryBudget, MemorySettings, ZipInput,
    ZipInputSettings,
};

mod dedup_on_disk;
mod equality;
mod readers;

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
            std::env::temp_dir().join(format!("l2d-core-parallel-{}-{name}", std::process::id()));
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

/// A budget with plenty of free memory; `limit` and `batch_rows` as the analyst's.
fn budget(limit: Option<u64>, batch_rows: Option<u64>) -> MemoryBudget {
    let settings = MemorySettings {
        memory_limit_bytes: limit,
        max_batch_rows: batch_rows,
        ..MemorySettings::default()
    };
    MemoryBudget::observe_with(&settings, || Ok(64 * GIB)).unwrap()
}

fn settings(at_once: Option<usize>) -> ZipInputSettings {
    ZipInputSettings {
        max_record_bytes: 200,
        entries_at_once: at_once,
        ..ZipInputSettings::default()
    }
}

/// What one read gave, everything that must not depend on how many entries are read
/// at once.
#[derive(Debug, PartialEq)]
struct Read {
    /// Every batch as it was handed out: text, packed first position, count in the
    /// batch (for a frame from disk, over the archive).
    batches: Vec<Vec<(String, u64, u32)>>,
    /// The count over the archive of every row, in row order.
    counts: Vec<u32>,
    summary: ArchiveSummary,
    /// What deduplication on disk did, when it was used.
    dedup: Option<DiskDedup>,
}

impl Read {
    /// The rows of all batches, one after the other.
    fn rows(&self) -> Vec<&(String, u64, u32)> {
        self.batches.iter().flatten().collect()
    }
}

/// Reads `path` to its end; with `spill`, deduplication on disk goes there, with at
/// most `set_texts` texts in memory. Also returns how many entries were read at once.
fn read_with(
    path: &Path,
    settings: &ZipInputSettings,
    budget: &mut MemoryBudget,
    spill: Option<(&Path, Option<u64>)>,
) -> Result<(Read, usize), L2dError> {
    let mut input = ZipInput::open(path, settings, budget)?;
    if let Some((dir, set_texts)) = spill {
        input.spill_into(dir, set_texts)?;
    }
    let mut batches = Vec::new();
    for batch in input.batches(budget) {
        let batch = batch?;
        assert!(!batch.is_empty(), "a batch without rows is not handed out");
        batches.push(
            batch
                .records()
                .map(|record| (record.text, record.first_position, record.occurrences))
                .collect::<Vec<_>>(),
        );
    }
    let counts = if spill.is_some() {
        let mut counts = Vec::new();
        for chunk in input.occurrence_counts() {
            counts.extend(chunk?);
        }
        counts
    } else {
        batches
            .iter()
            .flatten()
            .map(|(text, _, _)| u32::try_from(input.occurrences(text)).unwrap())
            .collect()
    };
    assert!(input.batch_plan().is_some(), "the plan of a completed read");
    let at_once = input.entries_at_once();
    let dedup = input.disk_dedup();
    Ok((
        Read {
            batches,
            counts,
            summary: input.finish(),
            dedup,
        },
        at_once,
    ))
}

fn read(path: &Path, settings: &ZipInputSettings, batch_rows: Option<u64>) -> (Read, usize) {
    read_with(path, settings, &mut budget(None, batch_rows), None)
        .unwrap_or_else(|error| panic!("{}: {error}", path.display()))
}

fn gzip(content: &[u8]) -> Vec<u8> {
    let mut encoder = flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::default());
    encoder.write_all(content).unwrap();
    encoder.finish().unwrap()
}

#[derive(Clone, Copy, PartialEq)]
enum Pack {
    Stored,
    Deflated,
}

/// An archive of `(name, content, pack)`; a name ending in `/` is a directory.
fn archive(entries: &[(String, Vec<u8>, Pack)]) -> Vec<u8> {
    let mut writer = zip::ZipWriter::new(std::io::Cursor::new(Vec::new()));
    for (name, content, pack) in entries {
        let options = zip::write::SimpleFileOptions::default().compression_method(match pack {
            Pack::Stored => zip::CompressionMethod::Stored,
            Pack::Deflated => zip::CompressionMethod::Deflated,
        });
        if name.ends_with('/') {
            writer.add_directory(name.as_str(), options).unwrap();
        } else {
            writer.start_file(name.as_str(), options).unwrap();
            writer.write_all(content).unwrap();
        }
    }
    writer.finish().unwrap().into_inner()
}

/// The marker inside the entry that is damaged after the archive is written.
const DAMAGE_MARK: &[u8] = b"damage-here";

/// An archive of many kinds of entries: logs deflated and stored, gzip entries, an
/// empty entry, a directory, a binary entry, a nested archive, many small entries,
/// texts that repeat within and across entries, blank lines, lines that are not UTF-8,
/// lines longer than the 200 bytes of [`settings`], CRLF, byte-order marks, and a
/// stored entry of more than 8 KiB whose checksum fails at its end. With `big`, two
/// entries of more than a megabyte each as well, read in many pieces.
fn varied(big: bool) -> Vec<u8> {
    let mut entries: Vec<(String, Vec<u8>, Pack)> = Vec::new();
    let mut access = String::new();
    for line in 0..300u32 {
        access.push_str(&format!("GET /page/{} 200\n", line % 37));
        if line % 50 == 7 {
            access.push('\n');
        }
    }
    entries.push(("a/".into(), Vec::new(), Pack::Stored));
    entries.push(("a/access.log".into(), access.into_bytes(), Pack::Deflated));
    entries.push(("a/empty.log".into(), Vec::new(), Pack::Deflated));
    // The lines a check would find are after the first 8 KiB, which must be text.
    let mut auth = b"\xef\xbb\xbfsshd: accepted for alice\r\n".to_vec();
    for line in 0..420u32 {
        auth.extend_from_slice(format!("sshd: failed for user{}\r\n", line % 13).as_bytes());
        if line >= 360 && line % 20 == 3 {
            auth.extend_from_slice(&[b'y'; 300]);
            auth.extend_from_slice(b"\r\n   \r\n\xff\xfe broken\r\n");
        }
    }
    auth.extend_from_slice("\u{feff}led by a mark\nlast line without end".as_bytes());
    entries.push(("b/auth.log".into(), auth, Pack::Stored));
    let mut rotated = String::new();
    for line in 0..250u32 {
        rotated.push_str(&format!(
            "GET /page/{} 200\nrotated {}\n",
            line % 41,
            line % 90
        ));
    }
    entries.push((
        "b/rotated.log.1.gz".into(),
        gzip(rotated.as_bytes()),
        Pack::Stored,
    ));
    let mut binary = b"\xd4\xc3\xb2\xa1".to_vec();
    binary.extend_from_slice(&[0; 64]);
    entries.push(("c/capture.pcap".into(), binary, Pack::Deflated));
    let nested = archive(&[("inner.log".into(), b"inside\n".to_vec(), Pack::Deflated)]);
    entries.push(("c/nested.zip".into(), nested, Pack::Stored));
    let mut damaged = String::new();
    for line in 0..600u32 {
        damaged.push_str(&format!(
            "damaged entry line {line} GET /page/{} 200\n",
            line % 7
        ));
    }
    damaged.push_str("damage-here and a little more\n");
    entries.push(("d/damaged.log".into(), damaged.into_bytes(), Pack::Stored));
    for small in 0..12u32 {
        let mut content = String::new();
        for line in 0..(small % 5 + 1) {
            content.push_str(&format!(
                "small {small} line {line}\nGET /page/{line} 200\n"
            ));
        }
        let pack = if small % 2 == 0 {
            Pack::Deflated
        } else {
            Pack::Stored
        };
        entries.push((format!("e/{small}.log"), content.into_bytes(), pack));
    }
    entries.push((
        "e/rotated.gz".into(),
        gzip(b"small 3 line 0\nzipped only here\n"),
        Pack::Deflated,
    ));
    if big {
        for (name, step) in [("f/big-one.log", 3u32), ("f/big-two.log", 7u32)] {
            let mut content = String::new();
            for line in 0..12_000u32 {
                content.push_str(&format!(
                    "{name} GET /search?q={}&page={} HTTP/1.1 200 {}\n",
                    (line * step) % 2_903,
                    line % 11,
                    "x".repeat((line % 60) as usize)
                ));
            }
            entries.push((name.into(), content.into_bytes(), Pack::Deflated));
        }
    }
    let mut after = String::new();
    for line in 0..80u32 {
        after.push_str(&format!("after {line}\nGET /page/{} 200\n", line % 37));
    }
    entries.push(("g/after.log".into(), after.into_bytes(), Pack::Deflated));

    let mut bytes = archive(&entries);
    // One byte of the stored entry's content is changed: it fails its checksum at its
    // end, after its lines were read.
    let at = bytes
        .windows(DAMAGE_MARK.len())
        .position(|window| window == DAMAGE_MARK)
        .unwrap();
    bytes[at] = b'D';
    bytes
}

/// Reads `path` one entry at a time and then at each of `at_once` entries at once,
/// all of which must be equal; returns the read one at a time.
fn same_as_one_at_a_time(path: &Path, batch_rows: Option<u64>, at_once: &[usize]) -> Read {
    let (one, counted) = read(path, &settings(Some(1)), batch_rows);
    assert_eq!(counted, 1);
    for &count in at_once {
        let (several, counted) = read(path, &settings(Some(count)), batch_rows);
        assert_eq!(
            counted, count,
            "{count} asked for, batches of {batch_rows:?}"
        );
        assert_eq!(
            several, one,
            "{count} entries at once, batches of {batch_rows:?}"
        );
    }
    one
}
