//! The grouped evaluation of the baseline scorer on small synthetic logs and on the mini
//! fixture: what is pooled where, that nothing of a fold's held-out side reaches the
//! fit, the choice of the penalty or the calibration, and that a run repeats exactly.

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

use l2d_baseline::{BaselineSettings, RoutingMode};
use l2d_core::{
    InputAdapter, InputSummary, L2dError, Label, LabelledAdapter, LabelledFormat, LogRecord,
    LogsFrame, MemoryBudget, MemorySettings,
};
use l2d_decide::CalibrationSettings;
use l2d_eval::evaluate::{
    Arrangement, EvalLogs, EvalSettings, FoldResult, calibration_summary, evaluate, evaluate_fold,
    predictions_frame, rule_summary, summarize,
};
use l2d_eval::report::{Dataset, Report, date_of, report_json, report_markdown, write_report};
use l2d_eval::split::{Folds, units};

mod arrangements;
mod calibration;
mod held_metrics;
mod reports;
mod separation;

const GIB: u64 = 1024 * 1024 * 1024;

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

fn close(found: f64, expected: f64) {
    assert!(
        (found - expected).abs() < 1e-12,
        "found {found}, expected {expected}"
    );
}

const ATTACKS: [&str; 6] = [
    "'+OR+1%3D1--",
    "<script>alert(1)</script>",
    "../../../../etc/passwd",
    "%27%3B+DROP+TABLE+usuarios%3B--",
    "|cat+/etc/shadow",
    "%3Cimg+src%3Dx+onerror%3Dalert(2)%3E",
];
const WORDS: [&str; 7] = [
    "jamon", "queso", "vino", "aceite", "azafran", "pimenton", "chorizo",
];

fn record(group: &str, index: usize, bad: bool, position: u64) -> LogRecord {
    let value = if bad {
        ATTACKS[index % ATTACKS.len()]
    } else {
        WORDS[index % WORDS.len()]
    };
    LogRecord {
        text: format!(
            "GET http://localhost:8080{group}?id={index}&nombre={value}&cantidad={}",
            index % 9 + 1
        ),
        label: if bad { Label::Bad } else { Label::Good },
        group: Some(group.to_string()),
        first_position: position,
        occurrences: 1,
    }
}

/// Six endpoints with both labels (30 good and 20 bad logs each), ten endpoints with
/// two bad logs each and two with one good log each, interleaved.
fn synthetic_records() -> Vec<LogRecord> {
    let mut records = Vec::new();
    let mut position = 0;
    let mut push = |group: &str, index: usize, bad: bool| {
        position += 1;
        records.push(record(group, index, bad, position));
    };
    for index in 0..50 {
        for endpoint in 0..6 {
            push(
                &format!("/tienda/e{endpoint}.jsp"),
                index * 6 + endpoint,
                index % 5 >= 3,
            );
        }
        if index < 20 {
            push(&format!("/old/b{}.bak", index / 2), 1000 + index, true);
        }
        if index < 2 {
            push(&format!("/static/s{index}.css"), 2000 + index, false);
        }
    }
    records
}

fn synthetic() -> EvalLogs {
    EvalLogs::new(&LogsFrame::from_records(&synthetic_records()).unwrap())
}

fn settings() -> EvalSettings {
    EvalSettings {
        baseline: BaselineSettings {
            buckets: 1_024,
            routing: RoutingMode::Strip,
            ..BaselineSettings::default()
        },
        penalties: vec![0.1, 1.0, 10.0],
        inner_folds: 2,
        error_rate: 0.1,
        calibration: CalibrationSettings { min_per_group: 10 },
        budget_share: 0.1,
        small_endpoint: 10,
    }
}

fn mixed_first(data: &EvalLogs, folds: usize) -> Folds {
    Folds::dealt(
        &units(data.groups(), &[]).unwrap(),
        folds,
        &data.mixed_groups(),
    )
    .unwrap()
}

/// Everything of a fold's result that must repeat (all but the timing).
fn same(a: &FoldResult, b: &FoldResult) -> bool {
    a.held_rows == b.held_rows
        && a.fitting_logs == b.fitting_logs
        && a.inner == b.inner
        && a.by_penalty == b.by_penalty
        && a.calibration == b.calibration
}
