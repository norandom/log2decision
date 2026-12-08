//! Requirement 16.12 measured (with 12.9, 13.8 and 15.2): marking an archive stays
//! within its memory limit (task 1.21).
//!
//! Like `zip_memory.rs`, this test binary counts every heap allocation of the process
//! (a counting global allocator around the system allocator). For each shape a ladder
//! of memory limits is tried; whether the marking completes or is refused, the heap may
//! not have grown by more than the limit less the share the tool keeps for the process
//! itself (`PROCESS_BASELINE_BYTES`). Opening the archive, every batch, the marked
//! positions, the compiled pattern and the mark set returned are inside the
//! measurement.

use std::alloc::{GlobalAlloc, Layout, System};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};

use l2d_core::marks::{MarkQuery, MarkSet};
use l2d_core::{
    ArchivePosition, L2dError, Label, MemoryBudget, MemorySettings, ZipInput, ZipInputSettings,
};

// libtest starts the tests in the order of their full paths, and the first test to read an
// archive with a compiled pattern carries about 1.2 MiB of one-time allocations in its heap
// figures, so these names keep `a_large_regular_expression_...` first, as before the split.
mod expression;
mod marking;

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

/// The share of every limit the tool keeps for the process itself.
const BASELINE: u64 = l2d_core::memory::PROCESS_BASELINE_BYTES;

/// Runs `run` and returns its result and by how many bytes the heap grew at its peak.
fn measure<T>(run: impl FnOnce() -> T) -> (T, u64) {
    let before = CURRENT.load(Ordering::Relaxed);
    PEAK.store(before, Ordering::Relaxed);
    let result = run();
    let peak = PEAK.load(Ordering::Relaxed);
    (result, peak.saturating_sub(before) as u64)
}

struct Scratch {
    dir: PathBuf,
}

impl Scratch {
    fn new(name: &str) -> Self {
        let dir = std::env::temp_dir().join(format!(
            "l2d-core-marks-memory-{}-{name}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        Self { dir }
    }

    /// An archive with one deflated entry of `rows` lines made by `line`.
    fn lines(&self, name: &str, rows: u64, line: impl Fn(u64) -> String) -> PathBuf {
        let path = self.dir.join(name);
        let file = std::io::BufWriter::new(std::fs::File::create(&path).unwrap());
        let mut writer = zip::ZipWriter::new(file);
        writer
            .start_file("logs/all.log", zip::write::SimpleFileOptions::default())
            .unwrap();
        for index in 0..rows {
            writer.write_all(line(index).as_bytes()).unwrap();
            writer.write_all(b"\n").unwrap();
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

#[derive(Debug, PartialEq, Eq, Clone, Copy)]
enum Outcome {
    Completed,
    Refused,
}

/// Marks `path` under a limit that leaves `usable` bytes beside the baseline, with
/// plenty of free memory, and checks the heap growth against it.
fn mark_within(
    shape: &str,
    path: &Path,
    query: &MarkQuery,
    usable: u64,
    batch_rows: Option<u64>,
    marked: u64,
) -> Outcome {
    let limit = BASELINE + usable;
    let memory = MemorySettings {
        memory_limit_bytes: Some(limit),
        max_batch_rows: batch_rows,
        ..MemorySettings::default()
    };
    let mut budget = MemoryBudget::observe_with(&memory, || Ok(64 * GIB)).unwrap();
    let settings = ZipInputSettings::default();
    let started = std::time::Instant::now();
    let (result, growth) = measure(|| {
        MarkSet::mark_archive(
            "marks",
            Label::Bad,
            query.clone(),
            path,
            &settings,
            &mut budget,
        )
    });
    let elapsed = started.elapsed();
    let (outcome, detail) = match &result {
        Ok((set, summary)) => {
            assert_eq!(set.count(), marked, "{shape}");
            assert_eq!(set.positions().len() as u64, marked, "{shape}");
            (
                Outcome::Completed,
                format!(
                    "{} marked of {} distinct",
                    set.count(),
                    summary.input.distinct_texts
                ),
            )
        }
        Err(L2dError::Refused { reason }) => (Outcome::Refused, reason.clone()),
        Err(other) => panic!("{shape}: {other:?}"),
    };
    eprintln!(
        "16.12 {shape:<22} batch {:>6}  usable {:>4} MiB  {:<9}  heap growth {:>6.1} MiB = {:>4.2} x usable  {elapsed:.1?}  {detail}",
        batch_rows.map_or("auto".to_string(), |rows| rows.to_string()),
        usable / MIB,
        format!("{outcome:?}"),
        growth as f64 / MIB as f64,
        growth as f64 / usable as f64,
    );
    assert!(
        growth <= usable,
        "{shape}: the heap grew by {growth} bytes under a limit of {limit} bytes that leaves \
         {usable} bytes beside the baseline ({outcome:?})"
    );
    drop(result);
    outcome
}
