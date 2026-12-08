//! Contract tests of the conformal calibration layer (task 1.13, requirement 11).
//!
//! Everything here runs on synthetic ratios or on the mini fixture, writes only below
//! the system temporary directory and needs no dataset. The evaluation on HTTP CSIC
//! 2010 is in `conformal_csic/csic.rs` and runs on request.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU32, Ordering};

use l2d_baseline::{BaselineScorer, BaselineSettings};
use l2d_core::input::content_sha256;
use l2d_core::polars::prelude::{Column, DataFrame, DataType};
use l2d_core::{
    InputAdapter, InputSummary, L2dError, Label, LabelledAdapter, LabelledFormat, LogsFrame,
    MemoryBudget, MemorySettings, ProjectPaths,
};
use l2d_decide::ScorerKind;
use l2d_decide::conformal::{
    Calibrated, CalibrationError, CalibrationPoint, CalibrationSettings, ConformalCalibrator,
    DEFAULT_ERROR_RATE, DEFAULT_MIN_PER_GROUP, EXCHANGEABILITY_NOTE, LabelSet, MANIFEST_FILE,
    SCORES_FILE, Stratum, calibration_points, estimated_bytes, points_frame,
};
use l2d_decide::scorer::{Scorer, ScoringCost};

// One module per section, named for it; section Helpers stays here. Section The fixture is
// split in two: `held_out` (with its banner) and `saved_files`.
mod abstentions;
mod achieved_error;
mod defaults_and_names;
mod held_out;
mod p_values;
mod refusals;
mod repeatability;
mod saved_files;
mod strata;

// ---------------------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------------------

const GIB: u64 = 1024 * 1024 * 1024;
const MIB: u64 = 1024 * 1024;
const REVISION: &str = "0123456789abcdef0123456789abcdef01234567";

/// A budget with a fixed free-memory reading, so the tests do not depend on the host.
fn budget_with_limit(limit: Option<u64>) -> MemoryBudget {
    let settings = MemorySettings {
        memory_limit_bytes: limit,
        ..MemorySettings::default()
    };
    MemoryBudget::observe_with(&settings, || Ok(8 * GIB)).expect("the budget is usable")
}

fn budget() -> MemoryBudget {
    budget_with_limit(None)
}

type Row<'a> = (f32, Label, Option<&'a str>);

fn frame(rows: &[Row<'_>]) -> DataFrame {
    let points: Vec<CalibrationPoint> = rows
        .iter()
        .map(|(ratio, label, group)| CalibrationPoint {
            ratio: *ratio,
            label: *label,
            group: group.map(str::to_owned),
        })
        .collect();
    points_frame(&points).expect("the points make a frame")
}

fn settings(min_per_group: u32) -> CalibrationSettings {
    CalibrationSettings { min_per_group }
}

fn fit_rows(rows: &[Row<'_>], min_per_group: u32) -> Result<ConformalCalibrator, CalibrationError> {
    ConformalCalibrator::fit_with(
        &frame(rows),
        ScorerKind::Baseline,
        REVISION,
        &settings(min_per_group),
        &budget(),
    )
}

fn fitted(rows: &[Row<'_>], min_per_group: u32) -> ConformalCalibrator {
    fit_rows(rows, min_per_group).expect("the calibration fits")
}

/// `good` and `bad` ratios without groups.
fn ungrouped<'a>(good: &[f32], bad: &[f32]) -> Vec<Row<'a>> {
    good.iter()
        .map(|ratio| (*ratio, Label::Good, None))
        .chain(bad.iter().map(|ratio| (*ratio, Label::Bad, None)))
        .collect()
}

/// The nonconformity of the design: `ratio` for good, `1 - ratio` for bad, in double
/// precision.
fn nonconformity(ratio: f32, label: Label) -> f64 {
    match label {
        Label::Good => f64::from(ratio),
        Label::Bad => 1.0 - f64::from(ratio),
        Label::Unknown => unreachable!("unknown logs have no nonconformity"),
    }
}

/// The p-value of the design computed directly: `(1 + calibration logs of the label
/// whose nonconformity is at least the new log's) / (n + 1)`.
fn direct_p(calibration: &[f32], label: Label, ratio: f32) -> f32 {
    let new = nonconformity(ratio, label);
    let at_least = calibration
        .iter()
        .filter(|other| nonconformity(**other, label) >= new)
        .count();
    ((at_least as f64 + 1.0) / (calibration.len() as f64 + 1.0)) as f32
}

fn direct_set(p_good: f32, p_bad: f32, error_rate: f32) -> LabelSet {
    match (p_good > error_rate, p_bad > error_rate) {
        (true, false) => LabelSet::Good,
        (false, true) => LabelSet::Bad,
        (true, true) => LabelSet::Both,
        (false, false) => LabelSet::Neither,
    }
}

/// SplitMix64: a fixed sequence, so every run of a test sees the same draws.
struct Draws(u64);

impl Draws {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    /// Uniform in `0.0..1.0`.
    fn unit(&mut self) -> f64 {
        (self.next() >> 11) as f64 / (1u64 << 53) as f64
    }

    /// Close to a standard normal draw: the sum of twelve uniform draws, less six.
    fn normal(&mut self) -> f64 {
        (0..12).map(|_| self.unit()).sum::<f64>() - 6.0
    }

    /// A ratio around `centre`, kept within `0.0..=1.0`.
    fn ratio(&mut self, centre: f64, spread: f64) -> f32 {
        (centre + spread * self.normal()).clamp(0.0, 1.0) as f32
    }

    fn ratios(&mut self, count: usize, centre: f64, spread: f64) -> Vec<f32> {
        (0..count).map(|_| self.ratio(centre, spread)).collect()
    }
}

/// The share of `ratios`, all of the true label `label`, whose label set leaves that
/// label out: the achieved error rate.
fn achieved_error(
    calibrator: &ConformalCalibrator,
    ratios: &[f32],
    label: Label,
    group: Option<&str>,
    error_rate: f32,
) -> f64 {
    let missed = ratios
        .iter()
        .filter(|ratio| {
            let calibrated = calibrator
                .predict(**ratio, group, error_rate)
                .expect("the error rate is supported");
            !calibrated.set.contains(label)
        })
        .count();
    missed as f64 / ratios.len() as f64
}

/// A project root in the system temporary directory, removed when dropped.
struct Scratch {
    root: PathBuf,
}

impl Scratch {
    fn new(name: &str) -> Self {
        static NEXT: AtomicU32 = AtomicU32::new(0);
        let root = std::env::temp_dir().join(format!(
            "l2d-decide-conformal-{}-{}-{name}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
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

/// The little-endian doubles in `bytes`.
fn doubles(bytes: &[u8]) -> Vec<f64> {
    let (chunks, rest) = bytes.as_chunks::<8>();
    assert!(
        rest.is_empty(),
        "{} bytes are not whole doubles",
        bytes.len()
    );
    chunks
        .iter()
        .map(|bits| f64::from_bits(u64::from_le_bytes(*bits)))
        .collect()
}

fn files_of(dir: &Path) -> Vec<String> {
    let mut names: Vec<String> = std::fs::read_dir(dir)
        .unwrap()
        .map(|entry| entry.unwrap().file_name().to_string_lossy().into_owned())
        .collect();
    names.sort();
    names
}

/// Overlapping ratios: 300 good around 0.35 and 300 bad around 0.65.
fn overlapping() -> (Vec<f32>, Vec<f32>) {
    let mut draws = Draws(7);
    (draws.ratios(300, 0.35, 0.15), draws.ratios(300, 0.65, 0.15))
}

/// Ratios from 0 to 1 in steps of 1/200, plus the values around the ends.
fn grid() -> Vec<f32> {
    let mut grid: Vec<f32> = (0..=200).map(|step| step as f32 / 200.0).collect();
    grid.extend([f32::MIN_POSITIVE, 1e-30, 1e-12, 1.0 - f32::EPSILON]);
    grid
}

fn decisions(calibrator: &ConformalCalibrator, group: Option<&str>, e: f32) -> Vec<Calibrated> {
    grid()
        .into_iter()
        .map(|ratio| calibrator.predict(ratio, group, e).expect("supported"))
        .collect()
}

// Helpers of section The fixture: provenance, saving and loading (banner in `held_out.rs`).
/// The four of the fixture's eight groups that are held out for calibration.
const HELD_OUT: [&str; 4] = [
    "GET /tienda1/index.jsp",
    "GET /tienda1/publico/buscar.jsp",
    "POST /tienda1/miembros/editar.jsp",
    "POST /tienda1/publico/autenticar.jsp",
];

struct Fixture {
    scratch: Scratch,
    fitting: (LogsFrame, InputSummary),
    held_out: (LogsFrame, InputSummary),
    scorer: BaselineScorer,
}

/// The mini fixture split by group into two files below a scratch root: the scorer is
/// fitted on one, the other is held out for calibration.
fn fixture(name: &str) -> Fixture {
    let source = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("..")
        .join("tests")
        .join("fixtures")
        .join("mini-labelled.csv");
    let text = std::fs::read_to_string(&source).expect("the fixture is readable");
    let mut lines = text.lines();
    let header = lines.next().expect("the fixture has a header");
    let (mut fitting, mut held_out) = (vec![header], vec![header]);
    for line in lines {
        let held = HELD_OUT
            .iter()
            .any(|group| line.ends_with(&format!(",{group}")));
        if held { &mut held_out } else { &mut fitting }.push(line);
    }
    let scratch = Scratch::new(name);
    let read = |file: &str, lines: &[&str]| {
        let path = scratch.root.join(file);
        std::fs::write(&path, lines.join("\n") + "\n").unwrap();
        LabelledAdapter::new(LabelledFormat::Csv)
            .with_group_column("group")
            .read(&path)
            .expect("the part is readable")
    };
    let fitting = read("fitting.csv", &fitting);
    let held_out = read("held-out.csv", &held_out);
    let small = BaselineSettings {
        buckets: 4_096,
        ..BaselineSettings::default()
    };
    let scorer = BaselineScorer::fit_with(
        &fitting.0,
        std::slice::from_ref(&fitting.1),
        &small,
        &budget(),
    )
    .expect("the fitting part fits");
    Fixture {
        scratch,
        fitting,
        held_out,
        scorer,
    }
}

impl Fixture {
    /// Calibrates on the held-out part with ten logs per group as the minimum.
    fn calibrate(&self) -> ConformalCalibrator {
        ConformalCalibrator::fit_baseline(
            &self.scorer,
            &self.held_out.0,
            std::slice::from_ref(&self.held_out.1),
            &settings(10),
            &budget(),
        )
        .expect("the held-out part calibrates")
    }
}
