//! Triage and the calibration it uses, measured against the memory they say they take
//! (task 1.10; requirements 12.6, 12.9), and triage of HTTP CSIC 2010 on request.
//!
//! This test binary counts every heap allocation of the process (a counting global
//! allocator around the system allocator), as `conformal_csic/main.rs` does.
//!
//! The CSIC measurement runs on request only, in release mode:
//!
//! ```text
//! cargo test --release -p l2d-decide --test triage_memory -- --ignored --nocapture --test-threads=1
//! ```
//!
//! It is skipped with a note when `data/csic-2010/csic_database.csv` is absent.

use std::alloc::{GlobalAlloc, Layout, System};
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::sync::atomic::{AtomicU32, AtomicUsize, Ordering};
use std::time::Instant;

use l2d_baseline::{BaselineScorer, BaselineSettings};
use l2d_core::polars::prelude::{Column, DataFrame};
use l2d_core::{
    Csic2010Adapter, InputAdapter, L2dError, Label, LogRecord, LogsFrame, MemoryBudget,
    MemorySettings, ProjectPaths,
};
use l2d_decide::ScorerKind;
use l2d_decide::conformal::{
    CalibrationPoint, CalibrationSettings, ConformalCalibrator, points_frame,
};
use l2d_decide::scorer::{Scorer, ScoringCost};
use l2d_decide::triage::{TriageCalibration, TriageResult, TriageSettings, triage_with};

// libtest starts tests in the order of their full paths:
// `a_calibration_keeps_what_it_says_it_keeps` stays here and is started first, as before the
// split, and `triage_heap` keeps the order of the other three tests that run.
mod csic;
mod triage_heap;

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
const GIB: u64 = 1024 * 1024 * 1024;
const REVISION: &str = "0123456789abcdef0123456789abcdef01234567";

/// What a run did to the heap: its peak above the level before, and what it left.
struct Heap {
    peak: u64,
    kept: u64,
}

/// Runs `run` and returns its result with the heap's peak above the level before and
/// the bytes still allocated afterwards (the result is alive then).
fn measure<T>(run: impl FnOnce() -> T) -> (T, Heap) {
    let before = CURRENT.load(Ordering::Relaxed);
    PEAK.store(before, Ordering::Relaxed);
    let result = run();
    let heap = Heap {
        peak: PEAK.load(Ordering::Relaxed).saturating_sub(before) as u64,
        kept: CURRENT.load(Ordering::Relaxed).saturating_sub(before) as u64,
    };
    (result, heap)
}

/// A budget with a fixed free-memory reading, so the tests do not depend on the host.
fn budget_of(batch_rows: Option<u64>) -> MemoryBudget {
    let settings = MemorySettings {
        max_batch_rows: batch_rows,
        ..MemorySettings::default()
    };
    MemoryBudget::observe_with(&settings, || Ok(8 * GIB)).expect("the budget is usable")
}

/// FNV-1a over the bytes of `text`: a fixed pseudo-random number per text.
fn fnv(text: &str) -> u64 {
    text.bytes().fold(0xcbf2_9ce4_8422_2325, |hash, byte| {
        (hash ^ u64::from(byte)).wrapping_mul(0x0000_0100_0000_01b3)
    })
}

fn unit(seed: &str) -> f64 {
    (fnv(seed) >> 11) as f64 / (1u64 << 53) as f64
}

/// A project root in the system temporary directory, removed when dropped.
struct Scratch {
    root: PathBuf,
}

impl Scratch {
    fn new(name: &str) -> Self {
        static NEXT: AtomicU32 = AtomicU32::new(0);
        let root = std::env::temp_dir().join(format!(
            "l2d-decide-triage-memory-{}-{}-{name}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).expect("the scratch root can be created");
        Self { root }
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.root);
    }
}

/// Calibration points: `groups` groups (none when 0) with `per_group` good and as many
/// bad logs each, the group names padded to `name_bytes` bytes.
fn points(groups: usize, per_group: usize, name_bytes: usize) -> Vec<CalibrationPoint> {
    let mut points = Vec::new();
    for group in 0..groups.max(1) {
        let name = (groups > 0).then(|| format!("{:/<name_bytes$}", format!("/g{group}")));
        for index in 0..per_group {
            for (label, centre) in [(Label::Good, 0.3), (Label::Bad, 0.7)] {
                let noise = unit(&format!("{group}-{index}-{centre}")) - 0.5;
                points.push(CalibrationPoint {
                    ratio: (centre + 0.4 * noise).clamp(0.0, 1.0) as f32,
                    label,
                    group: name.clone(),
                });
            }
        }
    }
    points
}

fn calibrate(points: &[CalibrationPoint], min_per_group: u32) -> ConformalCalibrator {
    ConformalCalibrator::fit_with(
        &points_frame(points).unwrap(),
        ScorerKind::Baseline,
        REVISION,
        &CalibrationSettings { min_per_group },
        &budget_of(None),
    )
    .expect("the points calibrate")
}

// ---------------------------------------------------------------------------------------
// What a calibration keeps (requirement 12.9)
// ---------------------------------------------------------------------------------------

/// The figure a calibration states (`held_bytes`) against the heap a loaded and a
/// fitted calibration really keep, over shapes from "two long lists" to "a list per
/// group and label, with long names". For a loaded calibration the figure is never
/// below the heap and at most an eighth above it (the most for many small groups, whose
/// index entries are counted at their largest). While it is being loaded a calibration
/// takes about twice what it keeps (the file's bytes beside the lists), which is
/// printed and not asserted: `load` takes no budget.
#[test]
fn a_calibration_keeps_what_it_says_it_keeps() {
    let _one = ONE_AT_A_TIME
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    let scratch = Scratch::new("kept");
    let paths = ProjectPaths::new(&scratch.root);
    // What Polars sets up once, on its first query, is not the calibration's.
    drop(calibrate(&points(3, 200, 0), 100));
    for (shape, groups, per_group, name_bytes, min_per_group) in [
        ("no groups, 40,000 logs", 0, 20_000, 0, 100),
        ("no groups, 400 logs", 0, 200, 0, 100),
        ("2,000 groups of 20 logs", 2_000, 10, 0, 10),
        (
            "300 groups of 200 logs, names of 200 bytes",
            300,
            100,
            200,
            100,
        ),
        ("5,000 groups too small for a list", 5_000, 4, 0, 100),
    ] {
        let points = points(groups, per_group, name_bytes);
        let frame = points_frame(&points).unwrap();
        let settings = CalibrationSettings { min_per_group };
        let budget = budget_of(None);
        let (fitted, fit) = measure(|| {
            ConformalCalibrator::fit_with(
                &frame,
                ScorerKind::Baseline,
                REVISION,
                &settings,
                &budget,
            )
            .expect("the points calibrate")
        });
        let values: u64 = fitted.strata().iter().map(|list| list.logs).sum();
        let lists = fitted.strata().len();
        let dir = fitted.save(&paths, "kept").expect("the calibration saves");
        let stated = fitted.held_bytes();
        drop(fitted);

        let (loaded, load) = measure(|| ConformalCalibrator::load(&dir).expect("it loads"));
        assert_eq!(loaded.held_bytes(), stated);
        println!(
            "L2D_CALIBRATION_KEPT {shape}: lists={lists} values={values} stated={stated} \
             loaded_keeps={} ({:.3} of stated) fitted_keeps={} load_peak={} ({:.2} bytes per \
             value)",
            load.kept,
            load.kept as f64 / stated as f64,
            fit.kept,
            load.peak,
            load.peak as f64 / values as f64,
        );
        // Loading allocates nothing but the calibration, so its figure is exact.
        assert!(
            load.kept <= stated,
            "{shape}: a loaded calibration keeps {} bytes of heap, above the {stated} it \
             states",
            load.kept
        );
        assert!(
            stated <= load.kept + load.kept / 8 + 512,
            "{shape}: a loaded calibration states {stated} bytes but keeps {}",
            load.kept
        );
        // Fitting counts in Polars, whose threads keep a little of their own (a few
        // hundred bytes were seen), so the fitted figure gets that much room.
        assert!(
            fit.kept <= stated + 4_096,
            "{shape}: a fitted calibration keeps {} bytes of heap, far above the {stated} it \
             states",
            fit.kept
        );
        assert!(stated >= 8 * values);
        drop(loaded);
        std::fs::remove_dir_all(&dir).unwrap();
    }
}

// Helpers of section The heap triage takes ... (banner in `triage_heap.rs`); `csic` uses them too.
/// What triage asked the budget for at its peak, beside the calibration (which was on
/// the heap before triage began): what it held and its largest batch.
fn asked(result: &TriageResult, logs: usize) -> u64 {
    let calibration = result.calibration().map_or(0, |used| used.held_bytes);
    let largest = result.plan().max_rows_used.min(logs as u64);
    result.held_bytes() - calibration + largest * result.plan().bytes_per_row
}

fn settings<'c>(
    calibrator: Option<&'c ConformalCalibrator>,
    error_rate: f32,
    review_budget: Option<u64>,
) -> TriageSettings<'c> {
    TriageSettings {
        primary: ScorerKind::Baseline,
        review_budget,
        calibration: calibrator.map(|calibrator| TriageCalibration {
            calibrator,
            error_rate,
        }),
    }
}
