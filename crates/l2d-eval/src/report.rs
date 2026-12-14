//! The evaluation as a JSON report and a readable summary (requirement 9.6).
//!
//! A report names the dataset and its hash, the settings, the date and the fold
//! membership, and holds every figure of [`crate::evaluate`]: per fold, per endpoint and
//! over the folds, for the default penalty, for the penalty chosen inside each fold, and
//! for every penalty of the grid.
//!
//! Nothing in a report depends on the clock beyond the date its caller gives, on the
//! number of workers or on the host's memory: two runs on the same logs with the same
//! settings write the same bytes. Times and memory are measurements of a run and belong
//! in a file of their own.

use crate::evaluate::{
    Arrangement, ArrangementResult, CalibrationSummary, EvalLogs, EvalSettings, FoldResult,
    RuleSummary, calibration_summary, rule_summary,
};
use l2d_baseline::RoutingMode;
use l2d_core::{InputSummary, L2dError};
use serde_json::{Value, json};
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

mod dataset_json;
mod fold_json;
mod markdown;

pub use dataset_json::report_json;
pub use markdown::report_markdown;

/// The dataset of a report.
#[derive(Debug, Clone)]
pub struct Dataset {
    /// A short name, as in the name of the report files.
    pub name: String,
    /// What the input adapter read: path, content hash, record and text counts.
    pub summary: InputSummary,
}

/// Everything a report is written from.
pub struct Report<'a> {
    /// The task or command the evaluation belongs to.
    pub task: String,
    /// The calendar day of the evaluation, `YYYY-MM-DD` ([`date_of`]).
    pub date: String,
    pub dataset: Dataset,
    pub data: &'a EvalLogs,
    pub arrangements: &'a [Arrangement],
    /// The settings of each routing mode, in the order of `ArrangementResult::modes`.
    pub modes: &'a [EvalSettings],
    pub results: &'a [ArrangementResult],
    /// Anything else the caller wants on record; it must repeat exactly on a rerun.
    pub notes: Value,
}

/// The calendar day of `time` in UTC, `YYYY-MM-DD`.
pub fn date_of(time: SystemTime) -> String {
    let days = time
        .duration_since(UNIX_EPOCH)
        .map_or(0, |since| since.as_secs() / 86_400) as i64;
    // Days since 1970-01-01 to a date of the proleptic Gregorian calendar.
    let shifted = days + 719_468;
    let era = shifted.div_euclid(146_097);
    let day_of_era = shifted.rem_euclid(146_097);
    let year_of_era =
        (day_of_era - day_of_era / 1_460 + day_of_era / 36_524 - day_of_era / 146_096) / 365;
    let day_of_year = day_of_era - (365 * year_of_era + year_of_era / 4 - year_of_era / 100);
    let shifted_month = (5 * day_of_year + 2) / 153;
    let day = day_of_year - (153 * shifted_month + 2) / 5 + 1;
    let month = if shifted_month < 10 {
        shifted_month + 3
    } else {
        shifted_month - 9
    };
    let year = year_of_era + era * 400 + i64::from(month <= 2);
    format!("{year:04}-{month:02}-{day:02}")
}

/// The name of a routing mode in reports.
pub fn routing_name(routing: RoutingMode) -> &'static str {
    match routing {
        RoutingMode::Keep => "keep",
        RoutingMode::Strip => "strip",
        RoutingMode::Isolate => "isolate",
    }
}

fn number(value: Option<f64>) -> Value {
    value.map_or(Value::Null, |value| json!(value))
}

/// A 32-bit float as the decimal number it prints as (0.05, not 0.05000000074505806).
fn short(value: f32) -> Value {
    value
        .to_string()
        .parse::<f64>()
        .map_or(Value::Null, |value| json!(value))
}

/// The summaries of one mode of one arrangement: `(name, summary, calibration)`.
struct Rules {
    default: RuleSummary,
    default_calibration: CalibrationSummary,
    chosen: Option<(RuleSummary, CalibrationSummary)>,
    /// The second rule that reads the fitting side only: the highest inner ROC AUC.
    by_roc_auc: Option<RuleSummary>,
    sensitivity: Vec<(f64, RuleSummary)>,
}

fn rules(data: &EvalLogs, folds: &[FoldResult], settings: &EvalSettings) -> Rules {
    let has_choice = folds.iter().all(|fold| fold.inner.is_some());
    Rules {
        default: rule_summary(data, folds, settings, |fold| fold.default_penalty()),
        default_calibration: calibration_summary(folds, false),
        chosen: has_choice.then(|| {
            (
                rule_summary(data, folds, settings, |fold| fold.chosen()),
                calibration_summary(folds, true),
            )
        }),
        by_roc_auc: has_choice
            .then(|| rule_summary(data, folds, settings, |fold| fold.chosen_by_roc_auc())),
        sensitivity: settings
            .penalties
            .iter()
            .map(|&penalty| {
                (
                    penalty,
                    rule_summary(data, folds, settings, |fold| fold.at(penalty)),
                )
            })
            .collect(),
    }
}

/// Writes the report as `<stem>.json` (indented, one line feed at the end) and
/// `<stem>.md` into `dir`, which is created when missing, and returns the two paths.
/// Existing files of these names are replaced.
pub fn write_report(
    dir: &Path,
    stem: &str,
    report: &Report,
) -> Result<(PathBuf, PathBuf), L2dError> {
    let failed = |what: &Path, error: &dyn std::fmt::Display| L2dError::Runtime {
        detail: format!("writing {} failed: {error}", what.display()),
    };
    std::fs::create_dir_all(dir).map_err(|error| failed(dir, &error))?;
    let json_path = dir.join(format!("{stem}.json"));
    let text_path = dir.join(format!("{stem}.md"));
    let mut json = serde_json::to_string_pretty(&report_json(report))
        .map_err(|error| failed(&json_path, &error))?;
    json.push('\n');
    std::fs::write(&json_path, json).map_err(|error| failed(&json_path, &error))?;
    std::fs::write(&text_path, report_markdown(report))
        .map_err(|error| failed(&text_path, &error))?;
    Ok((json_path, text_path))
}
