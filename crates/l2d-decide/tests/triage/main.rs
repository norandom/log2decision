//! Contract tests of triage (task 1.10; requirements 6.4 to 6.6, 6.9, 11.6, 11.7, 11.9,
//! 11.10, 12.6).
//!
//! The engine is tested against the `Scorer` contract with a scripted scorer (which can
//! abstain and can break the contract) and with the baseline scorer on the mini
//! fixture. What a result must be is computed here a second time, directly, from the
//! ratios and from `ConformalCalibrator::predict`. Everything writes only below the
//! system temporary directory.

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU32, Ordering};

use l2d_baseline::{BaselineScorer, BaselineSettings};
use l2d_core::polars::prelude::{Column, DataFrame, DataType};
use l2d_core::{
    InputAdapter, InputSummary, L2dError, Label, LabelledAdapter, LabelledFormat, LogRecord,
    LogsFrame, MemoryBudget, MemorySettings,
};
use l2d_decide::conformal::{
    CalibrationError, CalibrationPoint, CalibrationSettings, ConformalCalibrator,
    EXCHANGEABILITY_NOTE, LabelSet, Stratum, points_frame,
};
use l2d_decide::scorer::{Scorer, ScoringCost};
use l2d_decide::triage::{
    AbstainReason, ListUse, ScoredDownBy, TriageCalibration, TriageError, TriageList, TriageResult,
    TriageSettings, triage_with,
};
use l2d_decide::{ScorerKind, triage};

mod calibration;
mod lists;
mod partition;
mod repeats_and_memory;
mod scorers;
mod shared;
use shared::*;

// ---------------------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------------------

const GIB: u64 = 1024 * 1024 * 1024;
const MIB: u64 = 1024 * 1024;
const REVISION: &str = "0123456789abcdef0123456789abcdef01234567";
const OTHER_REVISION: &str = "fedcba9876543210fedcba9876543210fedcba98";

/// A budget with a fixed free-memory reading, so the tests do not depend on the host.
fn budget_of(limit: Option<u64>, batch_rows: Option<u64>) -> MemoryBudget {
    let settings = MemorySettings {
        memory_limit_bytes: limit,
        max_batch_rows: batch_rows,
        ..MemorySettings::default()
    };
    MemoryBudget::observe_with(&settings, || Ok(8 * GIB)).expect("the budget is usable")
}

fn budget() -> MemoryBudget {
    budget_of(None, None)
}

type Log<'a> = (&'a str, Label, Option<&'a str>);

fn logs_of(rows: &[Log<'_>]) -> LogsFrame {
    let records: Vec<LogRecord> = rows
        .iter()
        .enumerate()
        .map(|(index, (text, label, group))| LogRecord {
            text: (*text).to_owned(),
            label: *label,
            group: group.map(str::to_owned),
            first_position: index as u64 + 1,
            occurrences: index as u32 % 3 + 1,
        })
        .collect();
    LogsFrame::from_records(&records).expect("the records make a logs frame")
}

/// How a scripted scorer breaks the contract of the scores frame.
#[derive(Debug, Clone, Copy, PartialEq)]
enum Break {
    OneRowShort,
    OtherText,
    OtherName,
    RatioAboveOne,
    RatioNotANumber,
    NullRatioNotAbstained,
    NoAbstainedColumn,
    RatioAsDouble,
    EvidenceInBytes,
    EvidenceColumnNotStated,
    Fails,
}

/// A scorer that gives each text the ratio it was told to, or abstains on it.
struct Scripted {
    kind: ScorerKind,
    revision: String,
    ratios: BTreeMap<String, Option<f32>>,
    /// The number of rows of every batch it was asked to score.
    batches: Vec<usize>,
    broken: Option<Break>,
    cost: ScoringCost,
}

impl Scripted {
    fn new(kind: ScorerKind, ratios: &[(&str, Option<f32>)]) -> Self {
        Self {
            kind,
            revision: REVISION.into(),
            ratios: ratios
                .iter()
                .map(|(text, ratio)| ((*text).to_owned(), *ratio))
                .collect(),
            batches: Vec::new(),
            broken: None,
            cost: ScoringCost {
                fixed_bytes: 1_000,
                row_bytes: 100,
                evidence_row_bytes: 4,
                evidence_columns: 1,
            },
        }
    }

    fn baseline(ratios: &[(&str, Option<f32>)]) -> Self {
        Self::new(ScorerKind::Baseline, ratios)
    }

    fn broken(mut self, how: Break) -> Self {
        self.broken = Some(how);
        self
    }
}

/// One row of a triage frame.
#[derive(Debug, Clone, PartialEq)]
struct Row {
    text: String,
    scorer: String,
    ratio: Option<f32>,
    abstained: bool,
    list: String,
    rank: Option<u32>,
    scored_down_by: Option<String>,
    abstain_reason: Option<String>,
    label_set: Option<String>,
    p_good: Option<f32>,
    p_bad: Option<f32>,
    good_stratum: Option<String>,
    bad_stratum: Option<String>,
}

fn texts_of(frame: &DataFrame) -> Vec<String> {
    frame
        .column("text")
        .unwrap()
        .str()
        .unwrap()
        .iter()
        .map(|text| text.expect("no text is null").to_owned())
        .collect()
}

fn plain(primary: ScorerKind, review_budget: Option<u64>) -> TriageSettings<'static> {
    TriageSettings {
        primary,
        review_budget,
        calibration: None,
    }
}

fn calibrated(
    calibrator: &ConformalCalibrator,
    error_rate: f32,
    review_budget: Option<u64>,
) -> TriageSettings<'_> {
    TriageSettings {
        primary: ScorerKind::Baseline,
        review_budget,
        calibration: Some(TriageCalibration {
            calibrator,
            error_rate,
        }),
    }
}

fn run(
    logs: &LogsFrame,
    scorer: &mut dyn Scorer,
    settings: &TriageSettings<'_>,
) -> Result<TriageResult, TriageError> {
    triage_with(logs, &mut [scorer], settings, &mut budget())
}

/// What triage must give for one log, computed directly.
#[derive(Debug, Clone, PartialEq)]
struct Expected {
    list: &'static str,
    rank: Option<u32>,
    scored_down_by: Option<&'static str>,
    abstain_reason: Option<&'static str>,
    label_set: Option<&'static str>,
}

/// The placement of logs with these ratios (`None`: the scorer abstained) and groups,
/// worked out the plain way: place by label set where there is a calibration, order the
/// candidates for review by ratio with a stable sort, cut at the budget.
fn expected(
    ratios: &[Option<f32>],
    groups: &[Option<&str>],
    calibration: Option<(&ConformalCalibrator, f32)>,
    review_budget: Option<u64>,
) -> Vec<Expected> {
    let mut placed: Vec<Expected> = Vec::new();
    let mut candidates: Vec<(usize, f32)> = Vec::new();
    for (row, ratio) in ratios.iter().enumerate() {
        let mut one = Expected {
            list: "abstained",
            rank: None,
            scored_down_by: None,
            abstain_reason: None,
            label_set: None,
        };
        match (ratio, calibration) {
            (None, _) => one.abstain_reason = Some("scorer_abstained"),
            (Some(ratio), None) => candidates.push((row, *ratio)),
            (Some(ratio), Some((calibrator, error_rate))) => {
                let set = calibrator
                    .predict(*ratio, groups[row], error_rate)
                    .expect("the error rate is supported")
                    .set;
                one.label_set = Some(set.as_str());
                match set {
                    LabelSet::Bad => candidates.push((row, *ratio)),
                    LabelSet::Good => {
                        one.list = "scored_down";
                        one.scored_down_by = Some("calibration");
                    }
                    LabelSet::Both => one.abstain_reason = Some("uncertain"),
                    LabelSet::Neither => one.abstain_reason = Some("unlike_calibration"),
                }
            }
        }
        placed.push(one);
    }
    // Stable: equal ratios stay in the order of the logs frame.
    candidates.sort_by(|a, b| b.1.partial_cmp(&a.1).expect("ratios are numbers"));
    for (place, (row, _)) in candidates.iter().enumerate() {
        let rank = place as u64 + 1;
        let one = &mut placed[*row];
        one.rank = Some(rank as u32);
        if review_budget.is_none_or(|budget| rank <= budget) {
            one.list = "review";
        } else {
            one.list = "scored_down";
            one.scored_down_by = Some("budget_only");
        }
    }
    placed
}

fn assert_placed(found: &[Row], wanted: &[Expected]) {
    assert_eq!(found.len(), wanted.len(), "one row per log");
    for (row, (found, wanted)) in found.iter().zip(wanted).enumerate() {
        let got = Expected {
            list: match found.list.as_str() {
                "review" => "review",
                "scored_down" => "scored_down",
                "abstained" => "abstained",
                other => panic!("row {row}: the list '{other}' is none of the three"),
            },
            rank: found.rank,
            scored_down_by: found.scored_down_by.as_deref().map(|by| match by {
                "calibration" => "calibration",
                "budget_only" => "budget_only",
                other => panic!("row {row}: scored down by '{other}'"),
            }),
            abstain_reason: found.abstain_reason.as_deref().map(|reason| match reason {
                "scorer_abstained" => "scorer_abstained",
                "uncertain" => "uncertain",
                "unlike_calibration" => "unlike_calibration",
                other => panic!("row {row}: abstained because '{other}'"),
            }),
            label_set: found.label_set.as_deref().map(|set| match set {
                "good" => "good",
                "bad" => "bad",
                "both" => "both",
                "neither" => "neither",
                other => panic!("row {row}: the label set '{other}'"),
            }),
        };
        assert_eq!(&got, wanted, "row {row} ({found:?})");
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

    fn unit(&mut self) -> f64 {
        (self.next() >> 11) as f64 / (1u64 << 53) as f64
    }

    fn below(&mut self, limit: u64) -> u64 {
        self.next() % limit
    }

    /// A ratio around `centre`, on a grid of 1/64 so that ties are frequent.
    fn ratio(&mut self, centre: f64, spread: f64) -> f32 {
        let sum: f64 = (0..12).map(|_| self.unit()).sum::<f64>() - 6.0;
        let value = (centre + spread * sum).clamp(0.0, 1.0);
        ((value * 64.0).round() / 64.0) as f32
    }
}

const GROUPS: [&str; 3] = ["/a", "/b", "/c"];

/// `count` logs with drawn ratios, groups (the three calibrated ones, one the
/// calibration has never seen, and none) and, with `abstain_every`, abstentions.
struct Population {
    texts: Vec<String>,
    groups: Vec<Option<&'static str>>,
    ratios: Vec<Option<f32>>,
}

impl Population {
    fn draw(seed: u64, count: usize, abstain_every: Option<u64>) -> Self {
        let mut draws = Draws(seed);
        let mut population = Self {
            texts: Vec::new(),
            groups: Vec::new(),
            ratios: Vec::new(),
        };
        for index in 0..count {
            population.texts.push(format!("GET /log/{seed}/{index}"));
            population.groups.push(match draws.below(5) {
                0 => Some(GROUPS[0]),
                1 => Some(GROUPS[1]),
                2 => Some(GROUPS[2]),
                3 => Some("/never-calibrated"),
                _ => None,
            });
            let centre = if draws.below(2) == 0 { 0.3 } else { 0.7 };
            let ratio = draws.ratio(centre, 0.2);
            let abstains = abstain_every.is_some_and(|every| draws.below(every) == 0);
            population.ratios.push((!abstains).then_some(ratio));
        }
        population
    }

    fn logs(&self) -> LogsFrame {
        let rows: Vec<Log<'_>> = self
            .texts
            .iter()
            .zip(&self.groups)
            .map(|(text, group)| (text.as_str(), Label::Unknown, *group))
            .collect();
        logs_of(&rows)
    }

    fn scorer(&self) -> Scripted {
        let ratios: Vec<(&str, Option<f32>)> = self
            .texts
            .iter()
            .zip(&self.ratios)
            .map(|(text, ratio)| (text.as_str(), *ratio))
            .collect();
        Scripted::baseline(&ratios)
    }
}
