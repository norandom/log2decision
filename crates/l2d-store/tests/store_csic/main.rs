//! The store measured: the memory an add really takes against what it asks of the
//! budget (requirements 12.5, 12.9), on synthetic logs in every run and on HTTP CSIC
//! 2010 on request.
//!
//! Two heaps are read. This test binary counts every allocation of the Rust side (a
//! counting global allocator around the system allocator, as
//! `l2d-decide/tests/conformal_csic/main.rs` does). SQLite allocates through the C runtime,
//! which that counter does not see; its own counter (`sqlite3_memory_highwater`) is read
//! for it. The page cache, the text index and the statements are all in that figure.
//!
//! The CSIC measurement runs on request only, in release mode:
//!
//! ```text
//! cargo test --release -p l2d-store --test store_csic -- --ignored --nocapture --test-threads=1
//! ```
//!
//! It is skipped with a note when `data/csic-2010/csic_database.csv` is absent. The
//! vectors are synthetic (no encoder exists yet); the store is written below the system
//! temporary directory and removed afterwards.

use std::alloc::{GlobalAlloc, Layout, System};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Mutex, MutexGuard};
use std::time::Instant;

use l2d_core::polars::prelude::DataFrame;
use l2d_core::{
    Csic2010Adapter, EncoderIdentity, InputAdapter, L2dError, Label, LogRecord, LogsFrame,
    MemoryBudget, MemorySettings, ProjectPaths,
};
use l2d_store::{
    ADD_FIXED_BYTES, ADD_TEXT_FACTOR, AddReport, DISTANCE, Filter, IDLE_BYTES, INDEX_TEXT_FACTOR,
    LogFlags, MAX_TEXT_BYTES, Nearest, PHRASE_BYTE_BYTES, RELEASE_TEXT_BYTES, RETAINED_TEXT_FACTOR,
    SCHEMA_VERSION, SEARCH_FIXED_BYTES, Store, StoreError, TEXT, TEXT_READ_FACTOR, VectorOrigin,
    log_id, rows_frame,
};
use rusqlite::{Connection, OpenFlags};

// libtest starts tests in the order of their full paths; `long_texts` sorts before `searching`,
// so `a_long_text_among_short_ones_stays_within_the_adds_own_share` is started first of the tests
// that run, as before the split. Which test takes the lock first is not fixed by that.
mod add;
mod csic_searches;
mod long_texts;
mod searching;
mod shared;
mod text_heap;
mod text_index;
use shared::*;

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

/// The tests of this file share two sets of counters, the allocation counters above and
/// SQLite's own, so they run one at a time. That is enforced here, in one place: a
/// scratch directory (and so a store) and every reading of the counters need this guard,
/// and only [`alone`] makes one. A test added to this file cannot open a store or
/// measure beside a running measurement without it.
///
/// SQLite's figures are read as differences from what SQLite held when the guard was
/// taken, so that a connection left open elsewhere in the process shifts no figure.
struct Alone {
    _guard: MutexGuard<'static, ()>,
    /// What SQLite held when this test got its turn.
    sqlite_before: u64,
}

fn alone() -> Alone {
    static ONE_AT_A_TIME: Mutex<()> = Mutex::new(());
    let guard = ONE_AT_A_TIME
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    // SAFETY: reads SQLite's allocation counter; no pointers, callable at any time.
    let sqlite_before = unsafe { rusqlite::ffi::sqlite3_memory_used() } as u64;
    Alone {
        _guard: guard,
        sqlite_before,
    }
}

impl Alone {
    /// The bytes SQLite holds now, beyond what it held when this test started.
    fn sqlite_used(&self) -> u64 {
        sqlite_heap(self, false).0
    }
}

const MIB: f64 = 1024.0 * 1024.0;
const REVISION: &str = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";

/// The bytes SQLite holds now, and the most it held since the last reset, both beyond
/// what it held when the test started.
fn sqlite_heap(one: &Alone, reset: bool) -> (u64, u64) {
    // SAFETY: both functions only read (and, on request, reset) SQLite's allocation
    // counters; they take no pointers and may be called at any time.
    let (used, peak) = unsafe {
        (
            rusqlite::ffi::sqlite3_memory_used(),
            rusqlite::ffi::sqlite3_memory_highwater(i32::from(reset)),
        )
    };
    (
        (used as u64).saturating_sub(one.sqlite_before),
        (peak as u64).saturating_sub(one.sqlite_before),
    )
}

/// What `run` took at its peak.
struct Taken {
    /// By how much the Rust heap grew beyond what was held when `run` started (the
    /// caller's frames are held then and are not the add's).
    rust_bytes: u64,
    /// The most SQLite held during `run`, in all: a connection keeps its page cache
    /// between adds, so what it held before counts too.
    sqlite_bytes: u64,
}

fn measure<T>(one: &Alone, run: impl FnOnce() -> T) -> (T, Taken) {
    let rust_before = CURRENT.load(Ordering::Relaxed);
    PEAK.store(rust_before, Ordering::Relaxed);
    sqlite_heap(one, true);
    let result = run();
    let rust_peak = PEAK.load(Ordering::Relaxed);
    let (_, sqlite_peak) = sqlite_heap(one, false);
    (
        result,
        Taken {
            rust_bytes: rust_peak.saturating_sub(rust_before) as u64,
            sqlite_bytes: sqlite_peak,
        },
    )
}

/// A project root in the system temporary directory, removed when dropped.
struct Scratch {
    root: PathBuf,
}

impl Scratch {
    /// Only a test that has its turn ([`alone`]) gets a place for a store.
    fn new(_one: &Alone, name: &str) -> Self {
        let root =
            std::env::temp_dir().join(format!("l2d-store-csic-{}-{name}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).expect("the scratch root can be created");
        Self { root }
    }

    fn paths(&self) -> ProjectPaths {
        ProjectPaths::new(&self.root)
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.root);
    }
}

fn identity(dimension: u16) -> EncoderIdentity {
    EncoderIdentity {
        name: "synthetic".to_string(),
        revision: REVISION.to_string(),
        dimension,
    }
}

/// FNV-1a over the bytes of `text`: a fixed pseudo-random number per text.
fn fnv(text: &str) -> u64 {
    text.bytes().fold(0xcbf2_9ce4_8422_2325, |hash, byte| {
        (hash ^ u64::from(byte)).wrapping_mul(0x0000_0100_0000_01b3)
    })
}

/// Fixed unit vectors, one per log of `logs`.
fn vectors_of(logs: &LogsFrame, dimension: u16) -> Vec<f32> {
    let mut vectors = Vec::with_capacity(logs.len() * usize::from(dimension));
    for record in logs.records() {
        let mut state = fnv(&record.text) | 1;
        let start = vectors.len();
        for _ in 0..dimension {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            vectors.push(((state >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0);
        }
        let norm = vectors[start..].iter().map(|v| v * v).sum::<f32>().sqrt();
        for value in &mut vectors[start..] {
            *value /= norm;
        }
    }
    vectors
}

fn rows_of(logs: &LogsFrame, source: &str, dimension: u16) -> DataFrame {
    let flags: Vec<LogFlags> = logs
        .records()
        .map(|record| LogFlags {
            truncated: record.text.len() > 256,
            text_longer_than_input: record.text.len() > 256,
            empty: false,
        })
        .collect();
    rows_frame(
        logs,
        source,
        &vectors_of(logs, dimension),
        dimension,
        &flags,
    )
    .expect("the logs make a rows frame")
}

/// What the add asked of the budget: its own share (the fixed part and the part for its
/// longest text) and one batch.
fn asked(report: &AddReport) -> u64 {
    report.held_bytes + report.plan.bytes_per_row * report.plan.max_rows_used.min(report.rows)
}

/// A budget that does not depend on the host: 64 GiB free, so a limit of 32 GiB.
fn roomy_budget() -> MemoryBudget {
    MemoryBudget::observe_with(&MemorySettings::default(), || Ok(64 << 30))
        .expect("the budget is usable")
}

// Helpers of section Searching (task 1.9) from here on; its banner is in `searching.rs`.
fn phrase(text: &str) -> Filter {
    Filter {
        contains: vec![text.to_string()],
        ..Filter::default()
    }
}

/// What a nearest search asked of the budget: its own share (SQLite's, the texts it
/// reads, and its best hits), one batch of vectors, and the hits.
fn asked_by(found: &Nearest, stored: u64) -> u64 {
    let plan = found.plan.as_ref().expect("the search read the store");
    found.held_bytes + plan.bytes_per_row * plan.max_rows_used.min(stored) + found.hits_bytes
}

/// A text of `bytes` bytes that repeats `unit`.
fn repeated(unit: &str, bytes: usize) -> String {
    let mut text = unit.repeat(bytes / unit.len() + 1);
    while text.len() > bytes || !text.is_char_boundary(text.len()) {
        text.pop();
    }
    text
}

/// Searches `store` for `filter`, whose phrases occur in its long text, in the three
/// ways (counting, reading back, nearest) and asserts each time that SQLite's heap
/// stayed within what the search held for it (requirement 12.9) and the Rust side
/// within the rest. Returns the largest part of the held share that SQLite used.
fn assert_phrase_search_within(one: &Alone, what: &str, store: &Store, filter: &Filter) -> f64 {
    let explained = store.explain(filter).unwrap();
    let held = explained.held_bytes;
    let text_share = TEXT_READ_FACTOR * explained.longest_text_bytes;
    let mut budget = roomy_budget();
    let left = budget.left_bytes();
    let within = |way: &str, sqlite: u64| {
        assert!(
            sqlite <= held,
            "{what}, {way}: SQLite took {sqlite} bytes, the search held {held} ({:.2})",
            sqlite as f64 / held as f64
        );
    };

    let (matching, counting) =
        measure(one, || store.matching_with(filter, usize::MAX, &mut budget));
    let matching = matching.expect("the logs are counted");
    assert!(
        matching.rows >= 1,
        "{what}: the long text holds the phrases"
    );
    within("counting", counting.sqlite_bytes);
    // What is held already contains the share for the texts: both sides together.
    assert!(
        counting.sqlite_bytes + counting.rust_bytes <= held,
        "{what}, counting: SQLite and the Rust side took {} bytes together, {held} were held",
        counting.sqlite_bytes + counting.rust_bytes
    );
    assert!(
        counting.rust_bytes <= text_share,
        "{what}, counting: the Rust side took {} bytes",
        counting.rust_bytes
    );

    let (frame, reading) = measure(one, || {
        store.text_search_with(filter, usize::MAX, &mut budget)
    });
    let frame = frame.expect("the logs are read back");
    assert_eq!(frame.height() as u64, matching.rows);
    drop(frame);
    within("reading back", reading.sqlite_bytes);
    assert!(
        reading.sqlite_bytes + reading.rust_bytes <= held + matching.read_bytes,
        "{what}, reading back: SQLite and the Rust side took {} bytes together",
        reading.sqlite_bytes + reading.rust_bytes
    );
    assert!(
        reading.rust_bytes <= matching.read_bytes + text_share,
        "{what}, reading back: the Rust side took {} bytes",
        reading.rust_bytes
    );

    let queries = query_vectors(1, 8);
    let (found, nearest) = measure(one, || {
        store.nearest_with(
            &queries,
            VectorOrigin::without_release(&identity(8)),
            3,
            filter,
            &mut budget,
        )
    });
    let found = found.expect("the nearest logs are found");
    assert_eq!(found.candidates, matching.rows);
    assert!(found.held_bytes >= held);
    within("nearest", nearest.sqlite_bytes);
    assert!(
        nearest.sqlite_bytes + nearest.rust_bytes <= asked_by(&found, 201),
        "{what}, nearest: SQLite and the Rust side took {} bytes together",
        nearest.sqlite_bytes + nearest.rust_bytes
    );
    assert!(
        nearest.rust_bytes <= asked_by(&found, 201) - held + text_share,
        "{what}, nearest: the Rust side took {} bytes",
        nearest.rust_bytes
    );
    drop(found);
    assert_eq!(budget.left_bytes(), left);
    assert!(one.sqlite_used() <= IDLE_BYTES);

    let most = counting
        .sqlite_bytes
        .max(reading.sqlite_bytes)
        .max(nearest.sqlite_bytes);
    println!(
        "{what}: pieces {:?}; held {:.2} MiB; SQLite heap peak {:.2} MiB counting, {:.2} \
         reading back, {:.2} nearest ({:.2} of held)",
        explained.index_pieces,
        held as f64 / MIB,
        counting.sqlite_bytes as f64 / MIB,
        reading.sqlite_bytes as f64 / MIB,
        nearest.sqlite_bytes as f64 / MIB,
        most as f64 / held as f64
    );
    most as f64 / held as f64
}
