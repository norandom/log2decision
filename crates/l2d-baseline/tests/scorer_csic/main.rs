//! The baseline scorer measured: the memory a fit really takes against its estimate
//! (requirements 12.5, 12.9), and a sanity run on HTTP CSIC 2010.
//!
//! This test binary counts every heap allocation of the process (a counting global
//! allocator around the system allocator), so the memory figures do not depend on how
//! the operating system trims working sets.
//!
//! The CSIC tests run on request only, in release mode, one at a time:
//!
//! ```text
//! cargo test --release -p l2d-baseline --test scorer_csic -- --ignored --nocapture --test-threads=1
//! ```
//!
//! They are skipped with a note when `data/csic-2010/csic_database.csv` is absent. They
//! print figures and assert only what must hold on any host (the memory estimate covers
//! the heap the fit takes; ratios are in range). The pass/fail gate on ranking quality
//! is the grouped cross-validation of task 1.12.

use std::alloc::{GlobalAlloc, Layout, System};
use std::collections::BTreeMap;
use std::path::Path;
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

use l2d_baseline::{BaselineScorer, BaselineSettings, RoutingMode};
use l2d_core::{
    Csic2010Adapter, InputAdapter, InputSummary, L2dError, Label, LabelledAdapter, LabelledFormat,
    LogRecord, LogsFrame, MemoryBudget, MemorySettings, ProjectPaths,
};

// The tests are in `measurements`, under their two banners; this file keeps the one
// counting allocator of the binary, its counters, the lock every test takes and the
// measuring helpers. The four tests keep the order of their full paths, in which libtest
// starts them: `the_heap_a_fixture_fit_takes_stays_within_its_estimate` is still the only
// test that runs by default, and the three ignored CSIC measurements still follow each
// other in the same order.
mod measurements;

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

const MIB: f64 = 1024.0 * 1024.0;

/// Runs `run` and returns its result and by how many bytes the heap grew at its peak.
fn measure<T>(run: impl FnOnce() -> T) -> (T, u64) {
    let before = CURRENT.load(Ordering::Relaxed);
    PEAK.store(before, Ordering::Relaxed);
    let result = run();
    let peak = PEAK.load(Ordering::Relaxed);
    (result, peak.saturating_sub(before) as u64)
}

fn budget() -> MemoryBudget {
    MemoryBudget::observe(&MemorySettings::default()).expect("the host has free memory")
}

fn repository() -> std::path::PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("..").join("..")
}

/// Fits under the counting allocator and checks the estimate against the heap taken.
fn measured_fit(
    logs: &LogsFrame,
    inputs: &[InputSummary],
    settings: &BaselineSettings,
) -> (BaselineScorer, u64, f64) {
    let budget = budget();
    let started = Instant::now();
    let (scorer, heap) = measure(|| BaselineScorer::fit_with(logs, inputs, settings, &budget));
    let seconds = started.elapsed().as_secs_f64();
    let scorer = scorer.expect("the fit succeeds");
    let estimate = scorer.fit_report().estimated_bytes;
    assert!(
        heap <= estimate,
        "the fit took {heap} bytes of heap at its peak, above its estimate of {estimate}"
    );
    (scorer, heap, seconds)
}

/// Area under the ROC curve from ranks, ties counting one half.
fn roc_auc(scored: &mut [(f32, bool)]) -> f64 {
    scored.sort_by(|a, b| a.0.total_cmp(&b.0));
    let bad = scored.iter().filter(|(_, bad)| *bad).count() as f64;
    let good = scored.len() as f64 - bad;
    let mut rank_sum = 0.0;
    let mut start = 0;
    while start < scored.len() {
        let mut end = start;
        while end < scored.len() && scored[end].0 == scored[start].0 {
            end += 1;
        }
        // Rows start..end tie; each gets the mean of the ranks start+1..=end.
        let rank = (start + 1 + end) as f64 / 2.0;
        rank_sum += rank * scored[start..end].iter().filter(|(_, bad)| *bad).count() as f64;
        start = end;
    }
    (rank_sum - bad * (bad + 1.0) / 2.0) / (bad * good)
}
