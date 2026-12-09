//! The baseline scorer (task 1.7): fit, ratio, scores frame, refusals, determinism,
//! memory check, save and load.
//!
//! Requirements 2.1 to 2.5, 10.5, 11.1 (fitting-input hashes), 12.5.
//!
//! Fixture fits use routing mode keep: the POST rows of the mini fixture have a space
//! before the body, so strip would leave them without features.

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU32, Ordering};

use l2d_baseline::scorer::{
    ESTIMATE_SAMPLE_ROWS, FITTED_TEXTS_FILE, MANIFEST_FILE, SCORER_KIND, SCORES_ABSTAINED,
    SCORES_NO_FEATURES, SCORES_RATIO, SCORES_SCORER, SCORES_TEXT, WEIGHTS_FILE,
};
use l2d_baseline::{
    BaselineScorer, BaselineSettings, CharHasher, FitError, RoutingMode, Termination,
};
use l2d_core::input::content_sha256;
use l2d_core::memory::PROCESS_BASELINE_BYTES;
use l2d_core::polars::prelude::{DataFrame, DataType};
use l2d_core::{
    InputAdapter, InputSummary, L2dError, Label, LabelledAdapter, LabelledFormat, LogRecord,
    LogsFrame, MemoryBudget, MemorySettings, ProjectPaths,
};

// The test `process_probe` stays in this file: `fits_of_a_child_process` in `determinism.rs`
// starts this binary again with `--exact` and that name, which a path with a module segment
// would not match. Section Helpers stays here whole, under its banner, and so does the
// banner of section Determinism (2.4), above `process_probe` and `probe_lines`; the other
// three tests of that section are in `determinism.rs`. Section Save and load, 383 lines
// before the split, has three children: `save_and_load` with its banner, and
// `damaged_and_missing` and `names_and_targets`, which left it and have none.
mod damaged_and_missing;
mod determinism;
mod fitting;
mod memory;
mod merged_inputs;
mod names_and_targets;
mod refusals;
mod save_and_load;
mod scores_frame;
mod settings_and_revision;

// ---------------------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------------------

const GIB: u64 = 1024 * 1024 * 1024;

fn fixture_path() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("..")
        .join("tests")
        .join("fixtures")
        .join("mini-labelled.csv")
}

/// The mini fixture: 169 distinct texts, 96 good, 72 bad, 1 unknown.
fn fixture() -> &'static (LogsFrame, InputSummary) {
    static FIXTURE: OnceLock<(LogsFrame, InputSummary)> = OnceLock::new();
    FIXTURE.get_or_init(|| {
        LabelledAdapter::new(LabelledFormat::Csv)
            .with_group_column("group")
            .read(&fixture_path())
            .expect("the fixture is readable")
    })
}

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

/// Settings with a small feature space, for tests of the mechanics.
fn small() -> BaselineSettings {
    BaselineSettings {
        buckets: 4_096,
        ..BaselineSettings::default()
    }
}

fn fit(logs: &LogsFrame, settings: &BaselineSettings) -> BaselineScorer {
    BaselineScorer::fit_with(logs, &[], settings, &budget()).expect("the fit succeeds")
}

/// The fixture fitted with the default settings (65,536 buckets, keep).
fn fitted() -> &'static BaselineScorer {
    static FITTED: OnceLock<BaselineScorer> = OnceLock::new();
    FITTED.get_or_init(|| {
        let (logs, summary) = fixture();
        BaselineScorer::fit_with(
            logs,
            std::slice::from_ref(summary),
            &BaselineSettings::default(),
            &budget(),
        )
        .expect("the fixture fits")
    })
}

/// The fixture fitted with [`small`] settings.
fn fitted_small() -> &'static BaselineScorer {
    static FITTED: OnceLock<BaselineScorer> = OnceLock::new();
    FITTED.get_or_init(|| {
        let (logs, summary) = fixture();
        BaselineScorer::fit_with(logs, std::slice::from_ref(summary), &small(), &budget())
            .expect("the fixture fits")
    })
}

/// A project root in the system temporary directory, removed when dropped.
struct Scratch {
    root: PathBuf,
}

impl Scratch {
    fn new(name: &str) -> Self {
        static NEXT: AtomicU32 = AtomicU32::new(0);
        let root = std::env::temp_dir().join(format!(
            "l2d-baseline-scorer-{}-{}-{name}",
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

fn record(text: String, label: Label) -> LogRecord {
    LogRecord {
        text,
        label,
        group: None,
        first_position: 0,
        occurrences: 1,
    }
}

/// Distinct synthetic request texts: `good` good, `bad` bad and `unknown` unlabelled,
/// interleaved in a fixed order.
fn synthetic(good: usize, bad: usize, unknown: usize) -> LogsFrame {
    let mut records = Vec::new();
    for index in 0..good.max(bad).max(unknown) {
        if index < good {
            records.push(record(
                format!("GET http://localhost:8080/tienda1/index.jsp?id={index}&lang=es"),
                Label::Good,
            ));
        }
        if index < bad {
            records.push(record(
                format!("GET http://localhost:8080/tienda1/index.jsp?id={index}' OR '1'='1"),
                Label::Bad,
            ));
        }
        if index < unknown {
            records.push(record(
                format!("GET http://localhost:8080/tienda1/index.jsp?id={index}&x=<script>"),
                Label::Unknown,
            ));
        }
    }
    LogsFrame::from_records(&records).expect("the records form a logs frame")
}

fn texts_of(logs: &LogsFrame) -> Vec<String> {
    logs.records().map(|record| record.text).collect()
}

fn ratio_bits(scorer: &BaselineScorer, texts: &[String]) -> Vec<u32> {
    texts
        .iter()
        .map(|text| scorer.ratio(text).to_bits())
        .collect()
}

fn weight_bits(scorer: &BaselineScorer) -> Vec<u64> {
    scorer
        .weights()
        .iter()
        .map(|weight| weight.to_bits())
        .chain([scorer.bias().to_bits()])
        .collect()
}

fn sigmoid(z: f64) -> f64 {
    1.0 / (1.0 + (-z).exp())
}

/// Area under the ROC curve: the share of (bad, good) pairs in which the bad log has the
/// higher ratio, ties counting one half.
fn roc_auc(scored: &[(f32, bool)]) -> f64 {
    let mut wins = 0.0;
    let mut pairs = 0.0;
    for (bad_ratio, _) in scored.iter().filter(|(_, bad)| *bad) {
        for (good_ratio, _) in scored.iter().filter(|(_, bad)| !*bad) {
            pairs += 1.0;
            if bad_ratio > good_ratio {
                wins += 1.0;
            } else if bad_ratio == good_ratio {
                wins += 0.5;
            }
        }
    }
    wins / pairs
}

fn ratios(frame: &DataFrame) -> Vec<f32> {
    frame
        .column(SCORES_RATIO)
        .unwrap()
        .f32()
        .unwrap()
        .iter()
        .map(|ratio| ratio.expect("the baseline never leaves a ratio empty"))
        .collect()
}

fn refusal(error: FitError) -> String {
    match L2dError::from(error) {
        L2dError::Refused { reason } => reason,
        other => panic!("expected a refusal, got {other:?}"),
    }
}

// ---------------------------------------------------------------------------------------
// Determinism (2.4)
// ---------------------------------------------------------------------------------------

const PROBE_VARIABLE: &str = "L2D_SCORER_PROCESS_PROBE";
const PROBE_MARKER: &str = "L2D_SCORER_PROBE ";

/// Revision, weights and fixture ratios of two fits, as text.
fn probe_lines() -> Vec<String> {
    let (logs, _) = fixture();
    let texts = texts_of(logs);
    let mut lines = Vec::new();
    for settings in [
        small(),
        BaselineSettings {
            routing: RoutingMode::Isolate,
            ..small()
        },
    ] {
        let scorer = fit(logs, &settings);
        let weights: Vec<String> = weight_bits(&scorer)
            .iter()
            .filter(|bits| **bits != 0)
            .map(|bits| format!("{bits:016x}"))
            .collect();
        let ratios: Vec<String> = ratio_bits(&scorer, &texts)
            .iter()
            .map(|bits| format!("{bits:08x}"))
            .collect();
        lines.push(format!(
            "{:?} revision={} iterations={} weights=[{}] ratios=[{}]",
            settings.routing,
            scorer.revision(),
            scorer.fit_report().iterations,
            weights.join(","),
            ratios.join(",")
        ));
    }
    lines
}

/// Prints the probe fits when started as a child of
/// [`fits_are_bit_identical_across_processes`]; does nothing in a normal test run.
#[test]
fn process_probe() {
    if std::env::var_os(PROBE_VARIABLE).is_none() {
        return;
    }
    println!();
    for line in probe_lines() {
        println!("{PROBE_MARKER}{line}");
    }
}
