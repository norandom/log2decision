//! Triager task 1.1, requirements 1.2 and 6.2 measured: opening a scope over an archive
//! or a store and joining keys to it stays within the memory limit and within what the
//! budget admitted.
//!
//! As `l2d-core`'s `marks_memory.rs`, this test binary counts every heap allocation of
//! the process (a counting global allocator around the system allocator), reader
//! threads included; for a store SQLite's own counter is added, since SQLite allocates
//! through the C runtime. For each source a ladder of memory limits is tried. Whether a
//! run completes or is refused, the heaps may not have grown by more than the limit
//! leaves beside the share kept for the process, nor by more than the peak the budget
//! counted as admitted. A completed run gives the same scope and the same join at every
//! limit, batch size and index placement, and what the scope keeps in memory is at most
//! what it reports as held.

use std::alloc::{GlobalAlloc, Layout, System};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};

use l2d_core::{
    ArchivePosition, ArchiveSummary, BatchPlan, EncoderIdentity, InputAdapter, InputSummary,
    L2dError, Label, LinesAdapter, LogRecord, LogsFrame, MemoryBudget, MemorySettings,
    ProjectPaths, SkippedRecord, Source, ZipInputSettings,
};
use l2d_store::{LogFlags, Store, VectorOrigin, log_id, rows_frame};
use l2d_triager::scope::{
    IndexPlacement, NativeKey, Scope, ScopeSettings, archive_summary_bytes, input_summary_bytes,
};
use sha2::{Digest, Sha256};

mod ladder;
mod skipped;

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
        // SAFETY: forwarded unchanged; the caller upholds the contract of `GlobalAlloc::alloc`.
        let pointer = unsafe { System.alloc(layout) };
        if !pointer.is_null() {
            grew(layout.size());
        }
        pointer
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        // SAFETY: forwarded unchanged; the caller upholds the contract of `alloc_zeroed`.
        let pointer = unsafe { System.alloc_zeroed(layout) };
        if !pointer.is_null() {
            grew(layout.size());
        }
        pointer
    }

    unsafe fn dealloc(&self, pointer: *mut u8, layout: Layout) {
        // SAFETY: every block of this allocator came from `System` with the layout given here.
        unsafe { System.dealloc(pointer, layout) };
        CURRENT.fetch_sub(layout.size(), Ordering::Relaxed);
    }

    unsafe fn realloc(&self, pointer: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        // SAFETY: `pointer` came from `System` with `layout`; the caller keeps `new_size` valid.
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

const MIB: u64 = 1024 * 1024;
const GIB: u64 = 1024 * MIB;
const BASELINE: u64 = l2d_core::memory::PROCESS_BASELINE_BYTES;

/// SQLite's bytes in use now and its peak since the last reset, resetting the peak.
fn sqlite_now_and_peak() -> (u64, u64) {
    // SAFETY: both functions only read (and reset) SQLite's allocation counters; they
    // take no pointers and may be called at any time.
    unsafe {
        (
            rusqlite::ffi::sqlite3_memory_used() as u64,
            rusqlite::ffi::sqlite3_memory_highwater(1) as u64,
        )
    }
}

/// One measured run: what it gave, or that it was refused.
#[derive(Debug, PartialEq, Eq, Clone)]
enum Outcome {
    /// A run that gave a scope.
    Completed {
        handle: String,
        originals: u64,
        occurrences: u64,
        /// The digest of the join.
        join: String,
        /// Whether the index stayed on disk.
        on_disk: bool,
    },
    Refused,
}

impl Outcome {
    /// The originals, the occurrences and whether the index is on disk.
    fn sizes(&self) -> Option<(u64, u64, bool)> {
        match self {
            Outcome::Completed {
                originals,
                occurrences,
                on_disk,
                ..
            } => Some((*originals, *occurrences, *on_disk)),
            Outcome::Refused => None,
        }
    }

    /// The handle and the digest of the join.
    fn join(&self) -> Option<(&str, &str)> {
        match self {
            Outcome::Completed { handle, join, .. } => Some((handle, join)),
            Outcome::Refused => None,
        }
    }
}

struct Run<'a> {
    shape: &'a str,
    usable: u64,
    batch_rows: Option<u64>,
    index: IndexPlacement,
    /// For an archive: deduplication goes on on disk after this many texts.
    dedup_set_texts: Option<u64>,
    work: PathBuf,
}

/// The reader's summary an open returns. It is the caller's to hold, so it stays alive
/// through the measurement.
enum Kept {
    Nothing,
    Input(InputSummary),
    Archive(ArchiveSummary),
}

impl Kept {
    fn bytes(&self) -> u64 {
        match self {
            Kept::Nothing => 0,
            Kept::Input(summary) => input_summary_bytes(summary),
            Kept::Archive(summary) => archive_summary_bytes(summary),
        }
    }
}

/// Opens a scope with `open`, joins `keys` to it, and checks the heaps against the
/// limit, the admitted peak and what the scope and the summary are said to hold.
fn measured<'k>(
    run: &Run<'_>,
    open: impl FnOnce(&ScopeSettings, &mut MemoryBudget) -> Result<(Scope, Kept), L2dError>,
    keys: impl Iterator<Item = NativeKey<'k>>,
) -> Outcome {
    let settings = MemorySettings {
        memory_limit_bytes: Some(BASELINE + run.usable),
        max_batch_rows: run.batch_rows,
        ..MemorySettings::default()
    };
    let mut budget = MemoryBudget::observe_with(&settings, || Ok(64 * GIB)).unwrap();
    let scope_settings = ScopeSettings {
        index: run.index,
        dedup_set_texts: run.dedup_set_texts,
        ..ScopeSettings::new(&run.work)
    };
    let (sqlite_before, _) = sqlite_now_and_peak();
    let rust_before = CURRENT.load(Ordering::Relaxed);
    PEAK.store(rust_before, Ordering::Relaxed);
    let started = std::time::Instant::now();
    let result = open(&scope_settings, &mut budget).and_then(|(scope, summary)| {
        // What stays in memory once the scope is open is what the scope reports as
        // held and what the summary takes.
        let kept = (CURRENT.load(Ordering::Relaxed).saturating_sub(rust_before)) as u64;
        let held = scope.held_bytes() + summary.bytes();
        assert!(
            kept <= held,
            "{}: the open scope and its summary keep {kept} bytes, and {} + {} are held",
            run.shape,
            scope.held_bytes(),
            summary.bytes()
        );
        assert_eq!(scope.index_on_disk(), scope.disk_bytes() > 0);
        budget.hold(held);
        let mut digest = Sha256::new();
        let report = scope
            .join_keys(scope.source(), keys, &mut budget, |index, original| {
                digest.update(index.to_le_bytes());
                digest.update(original.id.0.to_le_bytes());
                digest.update(original.occurrences.to_le_bytes());
                digest.update(original.native_id.to_hex().as_bytes());
                Ok(())
            })
            .map_err(L2dError::from)?;
        assert_eq!(report.keys, report.originals);
        assert_eq!(budget.held_bytes(), held);
        budget.hold(0);
        drop(summary);
        Ok(Outcome::Completed {
            handle: scope.handle().to_string(),
            originals: scope.originals(),
            occurrences: scope.occurrences(),
            join: format!("{:x}", digest.finalize()),
            on_disk: scope.index_on_disk(),
        })
    });
    let elapsed = started.elapsed();
    let rust = (PEAK.load(Ordering::Relaxed).saturating_sub(rust_before)) as u64;
    let (_, sqlite_peak) = sqlite_now_and_peak();
    let sqlite = sqlite_peak.saturating_sub(sqlite_before);
    let admitted = budget
        .usage()
        .report()
        .counted_peak_bytes
        .saturating_sub(BASELINE);
    let (outcome, detail) = match result {
        Ok(outcome) => {
            let detail = match &outcome {
                Outcome::Completed {
                    originals,
                    occurrences,
                    on_disk,
                    ..
                } => format!(
                    "{originals} originals, {occurrences} occurrences, index {}",
                    if *on_disk { "on disk" } else { "in memory" }
                ),
                Outcome::Refused => unreachable!(),
            };
            (outcome, detail)
        }
        Err(L2dError::Refused { reason }) => (Outcome::Refused, reason),
        Err(other) => panic!("{}: {other:?}", run.shape),
    };
    let growth = rust + sqlite;
    eprintln!(
        "scope {:<8} batch {:>6}  {:<18}  usable {:>3} MiB  rust {:>5.2} MiB + sqlite {:>5.2} MiB = {:>4.2} x usable, {:>4.2} x admitted ({:>5.2} MiB)  {elapsed:.1?}  {detail}",
        run.shape,
        run.batch_rows
            .map_or("auto".to_string(), |rows| rows.to_string()),
        format!("{:?}", run.index),
        run.usable / MIB,
        rust as f64 / MIB as f64,
        sqlite as f64 / MIB as f64,
        growth as f64 / run.usable as f64,
        growth as f64 / admitted.max(1) as f64,
        admitted as f64 / MIB as f64,
    );
    assert!(
        growth <= run.usable,
        "{}: the heaps grew by {rust} + {sqlite} bytes under a limit that leaves {} bytes",
        run.shape,
        run.usable
    );
    assert!(
        growth <= admitted,
        "{}: the heaps grew by {rust} + {sqlite} bytes, and the budget admitted a peak of \
         {admitted} bytes",
        run.shape
    );
    assert_eq!(budget.held_bytes(), 0, "{}: nothing stays held", run.shape);
    assert!(
        !run.work.exists(),
        "{}: the work directory is removed with the scope",
        run.shape
    );
    outcome
}

/// Runs the ladder and checks that every completed run gave the same scope and join.
fn ladder(
    shape: &str,
    dir: &Path,
    limits: &[u64],
    mut one: impl FnMut(&Run<'_>) -> Outcome,
) -> Vec<(IndexPlacement, u64, Outcome)> {
    let mut outcomes = Vec::new();
    let mut expected: Option<(String, u64, u64, String)> = None;
    for index in [IndexPlacement::MemoryWhenAdmitted, IndexPlacement::Disk] {
        for batch_rows in [None, Some(1_024)] {
            for &usable in limits {
                let run = Run {
                    shape,
                    usable,
                    batch_rows,
                    index,
                    dedup_set_texts: None,
                    work: dir.join(format!("work-{}", outcomes.len())),
                };
                let outcome = one(&run);
                if let Outcome::Completed {
                    handle,
                    originals,
                    occurrences,
                    join,
                    ..
                } = &outcome
                {
                    let found = (handle.clone(), *originals, *occurrences, join.clone());
                    match &expected {
                        None => expected = Some(found),
                        Some(expected) => assert_eq!(
                            &found, expected,
                            "{shape}: the same scope and join at {usable} bytes, batch \
                             {batch_rows:?}, {index:?}"
                        ),
                    }
                }
                outcomes.push((index, usable, outcome));
            }
        }
    }
    assert_eq!(
        outcomes.first().map(|run| &run.2),
        Some(&Outcome::Refused),
        "{shape}: the smallest limit is refused"
    );
    assert!(
        matches!(outcomes.last(), Some((_, _, Outcome::Completed { .. }))),
        "{shape}: the largest limit completes"
    );
    outcomes
}

/// The measurements share the counters: one at a time.
static ONE_AT_A_TIME: Mutex<()> = Mutex::new(());

/// One open before the measurements: what the process sets up once and keeps (the data
/// layer's thread pool, the lease records) is no part of a scope.
fn warm_up(dir: &Path) {
    let path = dir.join("warm.log");
    std::fs::write(&path, "warm\n").unwrap();
    let mut budget =
        MemoryBudget::observe_with(&MemorySettings::default(), || Ok(64 * GIB)).unwrap();
    let settings = ScopeSettings::new(dir.join("warm"));
    Scope::open_file(&path, &LinesAdapter, &settings, &mut budget).unwrap();
}
