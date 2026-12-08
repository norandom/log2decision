//! Requirements 13.8, 13.12 and 12.9 measured: the memory reading a zip archive really
//! takes, against its memory limit.
//!
//! Like `memory_limit.rs`, this test binary counts every heap allocation of the process
//! (a counting global allocator around the system allocator). For each archive shape a
//! ladder of memory limits is tried; whether the read completes or is refused, the heap
//! may not have grown by more than the limit less the share the tool keeps for the
//! process itself (`PROCESS_BASELINE_BYTES`). Opening the archive (its hash and its
//! directory), every batch and the summary are inside the measurement.
//!
//! The last test reads an archive of the AIT Log Data Set and runs on request only:
//!
//! ```text
//! cargo test --release -j 4 -p l2d-core --test zip_memory -- --ignored --nocapture
//! ```
//!
//! `L2D_AIT_ARCHIVE` names another archive than `data/ait-lds-v2/russellmitchell.zip`,
//! `L2D_AIT_ENTRY` other entry patterns than `*.log` (separated by `;`), and
//! `L2D_AIT_LIMIT` another memory limit than `512MB`.

use std::alloc::{GlobalAlloc, Layout, System};
use std::collections::BTreeMap;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};

use l2d_core::memory::parse_memory_size;
use l2d_core::{
    ArchiveSummary, BatchPlan, EntrySkip, L2dError, MemoryBudget, MemorySettings, ZipInput,
    ZipInputSettings,
};

// libtest starts the tests in the order of their full paths; these names keep `archives::`
// first among the tests that run, as before the split, because the first test to read carries
// the process's one-time allocations (about 1.2 MiB) in its heap figures.
mod ait;
mod archives;
mod dedup_on_disk;
mod directory;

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
        let dir =
            std::env::temp_dir().join(format!("l2d-core-zip-memory-{}-{name}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        Self { dir }
    }

    /// Writes an archive called `name` whose entries are filled by `fill`.
    fn archive(
        &self,
        name: &str,
        fill: impl FnOnce(&mut zip::ZipWriter<std::io::BufWriter<std::fs::File>>),
    ) -> PathBuf {
        let path = self.dir.join(name);
        let file = std::io::BufWriter::new(std::fs::File::create(&path).unwrap());
        let mut writer = zip::ZipWriter::new(file);
        fill(&mut writer);
        writer.finish().unwrap().flush().unwrap();
        path
    }

    /// An archive with one deflated entry of `rows` lines made by `line`.
    fn lines(&self, name: &str, rows: u64, line: impl Fn(u64) -> String) -> PathBuf {
        self.archive(name, |writer| {
            writer
                .start_file("logs/all.log", zip::write::SimpleFileOptions::default())
                .unwrap();
            for index in 0..rows {
                writer.write_all(line(index).as_bytes()).unwrap();
                writer.write_all(b"\n").unwrap();
            }
        })
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.dir);
    }
}

/// Reads the archive to its end, dropping every batch as a caller that only counts
/// would.
fn read_all(
    path: &Path,
    settings: &ZipInputSettings,
    budget: &mut MemoryBudget,
) -> Result<(ArchiveSummary, BatchPlan, u64), L2dError> {
    let mut input = ZipInput::open(path, settings, budget)?;
    let mut rows = 0;
    for batch in input.batches(budget) {
        rows += batch?.len() as u64;
    }
    let plan = input.batch_plan().cloned().expect("the plan of a read");
    Ok((input.finish(), plan, rows))
}
