//! `l2d triage`: rank logs for review, score down the rest, and list what cannot be
//! decided (requirements 6.4 to 6.6, 11.6, 11.7, 11.9).
//!
//! The logs come from a file (`--input`) and are scored by a saved baseline scorer.
//! With a calibration every log gets the set of labels that cannot be ruled out at the
//! error rate, and the set decides the list. `--store` and the neighbour scorer need an
//! encoder and are refused until there is one.
//!
//! # Output and memory
//!
//! The three lists are printed row by row from the triage frame, through the row
//! numbers triage keeps for each list (`TriageResult::rows`); no list is made into a
//! frame of its own, so the output takes no second copy of the result. While it prints,
//! the command holds in its memory budget what triage held while it ran: the result at
//! 256 bytes per log and the calibration, once. The text output shows at most `--limit`
//! rows per list (20 unless given); the JSON output has every row unless `--limit` is
//! given.
//!
//! # The JSON row
//!
//! Every row of `review`, `scored_down` and `abstained` has the same keys, whatever the
//! input: the logs columns, the triage columns (`null` where a column does not apply),
//! `ratios` (an object with the ratio of every scorer beside the primary one, by kind)
//! and `evidence` (an object with the primary scorer's evidence columns; for the
//! baseline `no_features`). `evidence_columns` at the top names the keys of `evidence`.
//! For an input without logs triage does not ask the scorer for anything, so the three
//! lists are empty and `evidence_columns` is empty: there is no row whose shape could
//! differ.

mod columns;
mod lists;

use columns::Columns;
use lists::{json, text};

use std::io::{self, Write};

use clap::{Args, ValueEnum};
use l2d_core::polars::prelude::{
    AnyValue, BooleanChunked, Column, DataFrame, DataType, Float32Chunked, IdxSize, PolarsError,
    StringChunked, UInt32Chunked, UInt64Chunked,
};
use l2d_core::{L2dError, LogsFrame};
use l2d_decide::triage::{
    TRIAGE_ABSTAIN_REASON, TRIAGE_ABSTAINED, TRIAGE_BAD_STRATUM, TRIAGE_GOOD_STRATUM,
    TRIAGE_LABEL_SET, TRIAGE_LIST, TRIAGE_P_BAD, TRIAGE_P_GOOD, TRIAGE_RANK, TRIAGE_RATIO,
    TRIAGE_RATIO_PREFIX, TRIAGE_SCORED_DOWN_BY, TRIAGE_SCORER,
};
use l2d_decide::{
    ListUse, Scorer, ScorerKind, TriageCalibration, TriageList, TriageResult, TriageSettings,
    triage_with,
};
use serde::Serialize;
use serde_json::{Map, Value};

use super::common::{
    Context, DEFAULT_TEXT_LIMIT, InputArgs, InputReport, MemoryReport, Operation, ScorerReport,
    TEXT_CHARS, error_rate, find_model, load_calibration, load_scorer, longest_text, model_name,
    read_input, require_output, required, store_not_available,
};
use crate::output::{JsonOut, output_failed, shown_text};

/// The scorer that ranks.
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum PrimaryChoice {
    /// The baseline scorer given with --baseline
    Baseline,
    /// Not available yet: the neighbour scorer of a store needs an encoder
    Neighbour,
}

/// The options of `l2d triage`.
#[derive(Debug, Clone, Args)]
pub struct TriageArgs {
    #[command(flatten)]
    pub mark: super::analyst_triage::MarkTriageArgs,
    #[command(flatten)]
    pub input: InputArgs,

    /// The saved baseline scorer: its name, or its directory name <name>-<revision>
    #[arg(long, value_name = "NAME")]
    pub baseline: Option<String>,

    /// Not available yet: triage of a store needs an encoder
    #[arg(long, value_name = "NAME")]
    pub store: Option<String>,

    /// A saved calibration of the scorer: its name, or <name>-<revision>
    #[arg(long, value_name = "NAME")]
    pub calibration: Option<String>,

    /// The error rate of the label sets, with --calibration: above 0, below 1
    /// [default: 0.05]
    #[arg(long, value_name = "RATE", value_parser = error_rate)]
    pub error_rate: Option<f32>,

    /// The review budget: how many logs go to review; the rest of the ranked logs is
    /// scored down [default: no budget]
    #[arg(long, value_name = "N")]
    pub budget: Option<u64>,

    /// The scorer that ranks the logs
    #[arg(long, value_enum, value_name = "SCORER", default_value_t = PrimaryChoice::Baseline)]
    pub primary: PrimaryChoice,

    /// Most rows printed per list [default: 20 in the text output, all in JSON]
    #[arg(long, value_name = "N")]
    pub limit: Option<u64>,
}

/// One log of a list: an element of `review`, `scored_down` or `abstained` in the JSON
/// output (module documentation, "The JSON row").
#[derive(Debug, Serialize)]
struct Row<'a> {
    /// The row of the log in the input, from 0, in order of first occurrence.
    row: u64,
    text: &'a str,
    label: &'a str,
    group: Option<&'a str>,
    first_position: u64,
    occurrences: u32,
    /// The scorer that produced the ratio (requirement 6.6).
    scorer: &'a str,
    ratio: Option<f32>,
    abstained: bool,
    list: &'a str,
    rank: Option<u32>,
    scored_down_by: Option<&'a str>,
    abstain_reason: Option<&'a str>,
    label_set: Option<&'a str>,
    p_good: Option<f32>,
    p_bad: Option<f32>,
    good_stratum: Option<&'a str>,
    bad_stratum: Option<&'a str>,
    ratios: Map<String, Value>,
    evidence: Map<String, Value>,
    #[serde(skip)]
    no_features: bool,
}

fn optional(value: Option<f32>) -> String {
    value.map_or_else(|| "-".to_string(), |value| format!("{value:.4}"))
}

impl Row<'_> {
    /// The row on one line of the text output; `why` is the list's own column.
    fn write_text(&self, out: &mut impl Write, why: Option<&str>) -> io::Result<()> {
        let rank = self
            .rank
            .map_or_else(|| "-".to_string(), |rank| rank.to_string());
        let lists = match (self.good_stratum, self.bad_stratum) {
            (Some(good), Some(bad)) => format!("{good}/{bad}"),
            _ => "-".to_string(),
        };
        write!(
            out,
            "  {rank:>7}  {:>6}  {:<7}  {:>7}  {:>6}  {lists:<13}  ",
            optional(self.ratio),
            self.label_set.unwrap_or("-"),
            optional(self.p_good),
            optional(self.p_bad),
        )?;
        if let Some(why) = why {
            write!(out, "{why:<27}  ")?;
        }
        writeln!(
            out,
            "{}{}",
            if self.no_features {
                "[no features] "
            } else {
                ""
            },
            shown_text(self.text, TEXT_CHARS)
        )
    }
}

#[derive(Debug, Clone, Serialize)]
struct ScorerJson {
    #[serde(flatten)]
    scorer: ScorerReport,
    /// Whether this scorer ranked the logs.
    primary: bool,
}

#[derive(Debug, Clone, Serialize)]
struct ListsJson {
    good: ListUse,
    bad: ListUse,
}

#[derive(Debug, Clone, Serialize)]
struct SetsJson {
    good: u64,
    bad: u64,
    both: u64,
    neither: u64,
}

/// The `calibration` object of the JSON output.
#[derive(Debug, Clone, Serialize)]
struct CalibrationJson {
    name: String,
    revision: String,
    error_rate: f32,
    /// Requirement 11.9.
    note: &'static str,
    /// Per label, how many logs were judged on their group's own list and how many on
    /// the pooled list.
    lists: ListsJson,
    /// How many logs got each label set.
    sets: SetsJson,
}

/// The `counts` object of the JSON output.
#[derive(Debug, Clone, Serialize)]
struct CountsJson {
    logs: u64,
    review: u64,
    scored_down: u64,
    scored_down_by_calibration: u64,
    scored_down_by_budget: u64,
    abstained: u64,
    scorer_abstained: u64,
    uncertain: u64,
    unlike_calibration: u64,
    /// Logs the baseline has no features for: they share one constant ratio.
    no_features: u64,
}

/// Everything of the output but the rows.
struct Head<'a> {
    scorer: ScorerJson,
    review_budget: Option<u64>,
    calibration: Option<CalibrationJson>,
    counts: CountsJson,
    evidence_columns: Vec<&'a str>,
    input: InputReport<'a>,
    memory: MemoryReport,
    /// Most rows printed per list.
    limit: u64,
}

/// Runs `l2d triage`.
pub fn run(context: &Context, args: &TriageArgs) -> Result<(), L2dError> {
    if let Some(marks) = &args.mark.mark_set {
        return super::analyst_triage::run(context, args, marks);
    }
    if args.mark.history.supplied() || args.mark.profile.profile_dir.is_some() {
        return Err(L2dError::InvalidInput {
            detail: "history and profile options require --mark-set".into(),
        });
    }
    args.mark.archive.refuse_for_other_input(&[])?;
    if args.store.is_some() {
        return Err(store_not_available("triage"));
    }
    if args.primary == PrimaryChoice::Neighbour {
        return Err(L2dError::Refused {
            reason: "the neighbour scorer is not available yet: it scores against a store, \
                     and there is no encoder to fill one before tasks 2.8 and 2.9; \
                     `--primary baseline` is the scorer there is"
                .into(),
        });
    }
    let given = required(
        "--baseline",
        &args.baseline,
        "the saved scorer to rank with",
    )?;
    if args.error_rate.is_some() && args.calibration.is_none() {
        return Err(L2dError::InvalidInput {
            detail: "`--error-rate` needs `--calibration`: without a calibration the logs are \
                     ranked by ratio and no error rate applies"
                .into(),
        });
    }
    let paths = context.paths()?;
    let mut budget = context.budget()?;
    let scorer_directory = find_model(
        &paths.baselines_dir(),
        "--baseline",
        "baseline scorer",
        given,
    )?;
    let calibration_directory = args
        .calibration
        .as_deref()
        .map(|given| {
            find_model(
                &paths.calibrations_dir(),
                "--calibration",
                "calibration",
                given,
            )
        })
        .transpose()?;

    let input = read_input(&paths, &args.input, &mut budget)?;
    let input_report = InputReport::of(&input.logs, &input.summary, input.adapter, &budget)?;
    let mut scorer = load_scorer(&paths, &scorer_directory, &mut budget)?;
    let scorer_report = ScorerReport::of(&scorer, &scorer_directory);
    // The calibration is loaded but not held here: triage holds it while it runs.
    let calibrator = calibration_directory
        .as_deref()
        .map(|directory| load_calibration(&paths, directory, &budget))
        .transpose()?;

    let settings = TriageSettings {
        primary: ScorerKind::Baseline,
        review_budget: args.budget,
        calibration: calibrator.as_ref().map(|calibrator| TriageCalibration {
            calibrator,
            error_rate: args
                .error_rate
                .unwrap_or(l2d_decide::conformal::DEFAULT_ERROR_RATE),
        }),
    };
    let held_before = budget.held_bytes();
    let result = {
        let scorers: &mut [&mut dyn Scorer] = &mut [&mut scorer];
        triage_with(&input.logs, scorers, &settings, &mut budget)?
    };
    // From here on the command holds what triage held: the result and the calibration.
    budget.hold(held_before.saturating_add(result.held_bytes()));
    require_output(&budget, longest_text(&input.logs))?;

    let columns = Columns::of(result.frame())?;
    let counts = result.counts();
    let head = Head {
        scorer: ScorerJson {
            scorer: scorer_report,
            primary: true,
        },
        review_budget: result.review_budget(),
        calibration: result.calibration().map(|used| CalibrationJson {
            name: calibration_directory
                .as_deref()
                .map(model_name)
                .unwrap_or_default(),
            revision: used.revision.clone(),
            error_rate: used.error_rate,
            note: used.note,
            lists: ListsJson {
                good: used.good,
                bad: used.bad,
            },
            sets: SetsJson {
                good: used.set_good,
                bad: used.set_bad,
                both: used.set_both,
                neither: used.set_neither,
            },
        }),
        counts: CountsJson {
            logs: counts.logs,
            review: counts.review,
            scored_down: counts.scored_down(),
            scored_down_by_calibration: counts.scored_down_by_calibration,
            scored_down_by_budget: counts.scored_down_by_budget,
            abstained: counts.abstained(),
            scorer_abstained: counts.scorer_abstained,
            uncertain: counts.uncertain,
            unlike_calibration: counts.unlike_calibration,
            no_features: columns.no_features_count(),
        },
        evidence_columns: columns.evidence_names(),
        input: input_report,
        memory: context.memory_report(
            &budget,
            vec![
                Operation::batches("read", input.summary.records, input.plan.clone()),
                Operation::batches("triage", counts.logs, result.plan().clone()),
            ],
        ),
        limit: match (args.limit, context.json) {
            (Some(limit), _) => limit,
            (None, true) => u64::MAX,
            (None, false) => DEFAULT_TEXT_LIMIT,
        },
    };

    let out = io::BufWriter::new(io::stdout().lock());
    let written = if context.json {
        json(out, &head, &result, &columns)
    } else {
        text(out, &head, &result, &columns)
    };
    written.map_err(output_failed)
}
