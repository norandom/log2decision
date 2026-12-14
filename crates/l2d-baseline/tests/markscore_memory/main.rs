//! Requirement 16.12 measured (with 12.9 and 15.2): fitting a score from a mark set over
//! an archive and over a store stays within its memory limit (task 1.23, review round 1).
//!
//! Like `redact_memory.rs`, this test binary counts every heap allocation of the process
//! (a counting global allocator around the system allocator). For a ladder of memory
//! limits the score is fitted; whether it completes or is refused, the heap may not have
//! grown by more than the limit less the share the tool keeps for the process itself
//! (`PROCESS_BASELINE_BYTES`). Every batch, the copies the fit takes of the logs, the logs
//! frame of the fit, the fit itself and the score returned are inside the measurement;
//! the mark set is made before it, under a roomy budget.
//!
//! The store is a test double that cuts its batches as `l2d-store` does
//! (`Store::text_batches_with`): a batch takes rows while its frame, charged at twice the
//! text and the id, a fixed share per row and the caller's `per_row`, fits beside what the
//! caller holds; it is refused with the figures when not even one row fits. Its charge is
//! close to what its frames really take, so what the caller copies of a batch and did not
//! ask room for shows in the heap.

use std::alloc::{GlobalAlloc, Layout, System};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};

use l2d_baseline::BaselineSettings;
use l2d_baseline::markscore::{MarkFitSettings, fit_from_marks};
use l2d_baseline::redact::RedactionInput;
use l2d_core::marks::{MarkQuery, MarkSet, MarkStore};
use l2d_core::memory::exact;
use l2d_core::polars::prelude::{Column, DataFrame};
use l2d_core::{L2dError, Label, MemoryBudget, MemorySettings, ZipInputSettings};
use sha2::{Digest, Sha256};

// `archive_batches` sorts first so `an_archive_read_in_many_batches_reports_each_batch_within_its_room`
// still starts first, as before the split. Both modules share this allocator and lock.
mod archive_batches;
mod fit_limits;

struct Counting;

static CURRENT: AtomicUsize = AtomicUsize::new(0);
static PEAK: AtomicUsize = AtomicUsize::new(0);

fn grew(bytes: usize) {
    let now = CURRENT.fetch_add(bytes, Ordering::Relaxed) + bytes;
    PEAK.fetch_max(now, Ordering::Relaxed);
}

// SAFETY: every call is forwarded unchanged to the system allocator; the counters are
// only bookkeeping beside it.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let pointer = unsafe { System.alloc(layout) };
        if !pointer.is_null() {
            grew(layout.size());
        }
        pointer
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        let pointer = unsafe { System.alloc_zeroed(layout) };
        if !pointer.is_null() {
            grew(layout.size());
        }
        pointer
    }

    unsafe fn dealloc(&self, pointer: *mut u8, layout: Layout) {
        unsafe { System.dealloc(pointer, layout) };
        CURRENT.fetch_sub(layout.size(), Ordering::Relaxed);
    }

    unsafe fn realloc(&self, pointer: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        let moved = unsafe { System.realloc(pointer, layout, new_size) };
        if !moved.is_null() {
            if new_size >= layout.size() {
                grew(new_size - layout.size());
            } else {
                CURRENT.fetch_sub(layout.size() - new_size, Ordering::Relaxed);
            }
        }
        moved
    }
}

#[global_allocator]
static ALLOCATOR: Counting = Counting;

/// The measurements share the counters: one at a time.
static ONE_AT_A_TIME: Mutex<()> = Mutex::new(());

const MIB: u64 = 1024 * 1024;
const GIB: u64 = 1024 * MIB;
const BASELINE: u64 = l2d_core::memory::PROCESS_BASELINE_BYTES;
const LOGS: u64 = 12_000;

/// Runs `run` and returns its result and by how many bytes the heap grew at its peak.
fn measure<T>(run: impl FnOnce() -> T) -> (T, u64) {
    let before = CURRENT.load(Ordering::Relaxed);
    PEAK.store(before, Ordering::Relaxed);
    let result = run();
    let peak = PEAK.load(Ordering::Relaxed);
    (result, peak.saturating_sub(before) as u64)
}

/// The log of line `i`: about 200 bytes, distinct, a third of them with the flag the
/// analyst marks by.
fn line(i: u64) -> String {
    format!(
        "GET http://h{}.example/p{}/x.jsp?a={i}&b=z{}&m={}&pad={}",
        i % 50,
        i % 20,
        (i * 31) % 99_991,
        (i / 7) % 3,
        "q".repeat(120 + (i % 40) as usize)
    )
}

struct Scratch {
    dir: PathBuf,
}

impl Scratch {
    fn new(name: &str) -> Self {
        let dir = std::env::temp_dir().join(format!(
            "l2d-baseline-markscore-memory-{}-{name}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        Self { dir }
    }

    /// An archive with the lines in two deflated entries of two hosts.
    fn archive(&self) -> PathBuf {
        let path = self.dir.join("testbed.zip");
        let file = std::io::BufWriter::new(std::fs::File::create(&path).unwrap());
        let mut writer = zip::ZipWriter::new(file);
        for (host, part) in [("web", 0), ("mail", 1)] {
            writer
                .start_file(
                    format!("gather/{host}/logs/all.log"),
                    zip::write::SimpleFileOptions::default(),
                )
                .unwrap();
            for index in (0..LOGS).filter(|index| index % 2 == part) {
                writer.write_all(line(index).as_bytes()).unwrap();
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

fn settings() -> MarkFitSettings {
    MarkFitSettings {
        baseline: BaselineSettings {
            buckets: 1024,
            ngram_max: 2,
            ..BaselineSettings::default()
        },
        group_key: None,
    }
}
