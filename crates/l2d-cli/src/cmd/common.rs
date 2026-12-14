//! What the wired commands share: the project and its locations, the memory budget and
//! its report, reading an input, finding and loading saved models.

mod input;
mod input_report;
mod memory_report;
mod models;
#[cfg(test)]
mod tests;

pub(super) use input::record_bytes;
pub use input::{
    AdapterChoice, ArchiveArgs, AtOnceDefault, Input, InputArgs, archive_input, read_input,
};
pub use input_report::{InputReport, LabelCounts};
pub use memory_report::{MemoryReport, Operation};
pub use models::{
    ScorerReport, check_name, find_model, load_calibration, load_scorer, model_name, required,
};

use std::collections::HashSet;
use std::io::{self, Write};
use std::path::{Component, Path, PathBuf};

use clap::{Args, ValueEnum};
use l2d_baseline::BaselineScorer;
use l2d_baseline::scorer::MAX_NAME_BYTES;
use l2d_core::input::PARSE_COST;
use l2d_core::memory::PROCESS_BASELINE_BYTES;
use l2d_core::polars::prelude::Column;
use l2d_core::types::SHORT_REVISION_LEN;
use l2d_core::zip_input::{DEFAULT_MAX_RECORD_BYTES, MAX_ENTRIES_AT_ONCE, MAX_RECORD_BYTES};
use l2d_core::{
    BatchPlan, Csic2010Adapter, InputAdapter, InputSummary, L2dError, LabelledAdapter,
    LabelledFormat, LinesAdapter, LogsFrame, MemoryBudget, MemorySettings, ProjectPaths,
    SkippedRecord, ZipInputSettings,
};
use l2d_decide::ConformalCalibrator;
use serde::Serialize;

use crate::output::human_bytes;

/// Rows of a list shown in the text output when `--limit` is not given.
pub const DEFAULT_TEXT_LIMIT: u64 = 20;
/// Characters of a log text shown on one line of the text output.
pub const TEXT_CHARS: usize = 120;
/// Memory a command asks for while it prints, beside the longest text: the output
/// buffer and the row being written.
pub const OUTPUT_BYTES: u64 = 256 * 1024;
/// Memory per byte of the longest text while a row is printed: the text in the row
/// being written, its escaped form, and the output buffer growing to hold it.
pub const OUTPUT_TEXT_FACTOR: u64 = 8;
/// The least a memory limit must leave for the rows of a batch of a read, beside the
/// fixed memory of the batch: below it not even a small input can be read.
const SMALLEST_BATCH_ROOM_BYTES: u64 = 256 * 1024;
/// Memory per row while the labels and group keys of an input are counted.
const SUMMARY_ROW_BYTES: u64 = 64;

/// What the analyst set for every command: the project, the output form, the memory.
#[derive(Debug, Clone)]
pub struct Context {
    /// `--json`.
    pub json: bool,
    /// `--project`: the directory that holds `models/`, `data/` and the rest.
    pub project: PathBuf,
    /// `--batch-rows`, `--memory-limit`, `--memory-share`, `--reserve-share`.
    pub memory: MemorySettings,
    /// Whether `--memory-share` was typed.
    pub memory_share_given: bool,
    /// Whether `--reserve-share` was typed.
    pub reserve_share_given: bool,
}

fn invalid(detail: impl Into<String>) -> L2dError {
    L2dError::InvalidInput {
        detail: detail.into(),
    }
}

fn refused(reason: impl Into<String>) -> L2dError {
    L2dError::Refused {
        reason: reason.into(),
    }
}

/// The path without the `\\?\` prefix that making a path absolute puts before a drive
/// letter on Windows; other paths are returned as they are.
fn plain(path: PathBuf) -> PathBuf {
    match path.to_str() {
        Some(text) if text.starts_with(r"\\?\") && !text.starts_with(r"\\?\UNC\") => {
            PathBuf::from(&text[4..])
        }
        _ => path,
    }
}

impl Context {
    /// The project's locations, with the root made absolute and free of `..` (the
    /// scorer and the calibration refuse a model directory written with `..`).
    pub fn paths(&self) -> Result<ProjectPaths, L2dError> {
        std::fs::canonicalize(&self.project)
            .map(|root| ProjectPaths::new(plain(root)))
            .map_err(|_| L2dError::Missing {
                item: "project directory (`--project`)".into(),
                expected_at: self.project.clone(),
            })
    }

    /// Observes the free memory and derives the limit and the reserve (requirement
    /// 12.1). Every command calls this before it reads anything, so that an option
    /// value that cannot be honoured is reported first.
    pub fn budget(&self) -> Result<MemoryBudget, L2dError> {
        if self.memory_share_given && self.memory.memory_limit_bytes.is_some() {
            return Err(invalid(
                "`--memory-share` cannot be used with `--memory-limit`: the limit is either \
                 a share of the free memory or the size given",
            ));
        }
        let limit_given = self.memory.memory_limit_bytes.is_some();
        let shares = self.shares()?;
        let settings = MemorySettings {
            free_share: shares.limit,
            reserve_share: shares.reserve,
            ..self.memory.clone()
        };
        // The reserve is judged first, on a reading of its own, so that a reserve that
        // leaves nothing is named as such whatever it does to the limit.
        let free = l2d_core::memory::free_physical_memory()?;
        check_reserve(
            free,
            (free as f64 * f64::from(shares.reserve)) as u64,
            shares.reserve,
            self.reserve_share_given,
        )?;
        // A share the analyst typed (or one lowered because of what was typed) that
        // gives a limit the tool cannot work with is an option value that cannot be
        // honoured (exit 2), like a typed limit; with the default share it is the host
        // that is short (exit 4).
        let typed = self.memory_share_given || shares.limit_adjusted;
        let budget = MemoryBudget::observe(&settings).map_err(|error| match error {
            L2dError::Refused { reason } if typed => invalid(format!(
                "a limit share of {} ({}) cannot be honoured: {reason}",
                shares.limit,
                if shares.limit_adjusted {
                    "what `--reserve-share` leaves of 1"
                } else {
                    "`--memory-share`"
                }
            )),
            other => other,
        })?;
        check_reserve(
            budget.free_bytes(),
            budget.reserve_bytes(),
            shares.reserve,
            self.reserve_share_given,
        )?;
        check_room_for_a_batch(&budget, limit_given || typed)?;
        Ok(budget)
    }

    /// The shares in force (owner decision after the review of task 1.11). A limit
    /// share and a reserve share above 1 together would make the tool fall below its
    /// reserve, and halve its batches, before it has used its limit. So when one share
    /// was typed and the default of the other does not fit beside it, the other is
    /// lowered to what is left of 1, and the output says so; when both were typed and
    /// add up to more than 1 it is an analyst error. With `--memory-limit` the limit
    /// is not a share and nothing is adjusted.
    pub fn shares(&self) -> Result<Shares, L2dError> {
        let (limit, reserve) = (self.memory.free_share, self.memory.reserve_share);
        let mut shares = Shares {
            limit,
            reserve,
            limit_adjusted: false,
            reserve_adjusted: false,
        };
        let fits = f64::from(limit) + f64::from(reserve) <= 1.0 + 1e-6;
        if fits || self.memory.memory_limit_bytes.is_some() {
            return Ok(shares);
        }
        // What is left of 1 beside a typed share, to six decimals and never nothing.
        let rest = |typed: f32| (((1.0 - f64::from(typed)) * 1e6).round() / 1e6).max(1e-6) as f32;
        match (self.memory_share_given, self.reserve_share_given) {
            (true, true) => check_shares(limit, reserve)?,
            (true, false) => {
                shares.reserve = rest(limit);
                shares.reserve_adjusted = true;
            }
            (false, true) => {
                shares.limit = rest(reserve);
                shares.limit_adjusted = true;
            }
            (false, false) => {}
        }
        Ok(shares)
    }

    /// The memory report of a finished command (requirements 12.3, 12.8).
    pub fn memory_report(&self, budget: &MemoryBudget, operations: Vec<Operation>) -> MemoryReport {
        let limit_set = self.memory.memory_limit_bytes.is_some();
        // The budget was observed with these shares, so they cannot fail here.
        let shares = self.shares().unwrap_or(Shares {
            limit: self.memory.free_share,
            reserve: self.memory.reserve_share,
            limit_adjusted: false,
            reserve_adjusted: false,
        });
        MemoryReport {
            free_bytes: budget.free_bytes(),
            limit_bytes: budget.limit_bytes(),
            counted_peak_bytes: budget.usage().report().counted_peak_bytes,
            spilled: budget.usage().report().spilled,
            reserve_bytes: budget.reserve_bytes(),
            limit_share: (!limit_set).then_some(shares.limit),
            limit_share_adjusted: shares.limit_adjusted,
            reserve_share: shares.reserve,
            reserve_share_adjusted: shares.reserve_adjusted,
            limit_set_by_analyst: limit_set,
            operations,
        }
    }
}

/// Refuses a reserve that leaves no usable memory: the tool halves its batches while
/// the free memory is below the reserve, so a reserve that leaves no more free memory
/// than the tool itself needs before it reads anything leaves nothing to work with.
/// An analyst's `--reserve-share` is an option value that cannot be honoured (exit 2);
/// with the default share the host has too little free memory (exit 4).
pub fn check_reserve(
    free_bytes: u64,
    reserve_bytes: u64,
    reserve_share: f32,
    given: bool,
) -> Result<(), L2dError> {
    let left = free_bytes.saturating_sub(reserve_bytes);
    if left > PROCESS_BASELINE_BYTES {
        return Ok(());
    }
    let detail = format!(
        "a reserve of {} (`--reserve-share` {reserve_share} of the {} of free memory) leaves \
         {}, which is not above the {} the tool itself needs before it reads anything",
        human_bytes(reserve_bytes),
        human_bytes(free_bytes),
        human_bytes(left),
        human_bytes(PROCESS_BASELINE_BYTES),
    );
    Err(if given {
        invalid(detail)
    } else {
        refused(detail)
    })
}

/// The limit share and the reserve share in force, and whether one was lowered to fit
/// beside the other ([`Context::shares`]).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Shares {
    pub limit: f32,
    pub reserve: f32,
    pub limit_adjusted: bool,
    pub reserve_adjusted: bool,
}

/// Refuses shares that add up to more than 1 (exit 2; for two shares the analyst
/// typed): the tool halves its batches as soon as the free memory is below the
/// reserve, so with a limit share and a reserve share above 1 together that happens
/// before the tool has used its limit, and the limit could never be reached at the
/// full batch size. The defaults (0.5 and 0.25) add up to 0.75.
pub fn check_shares(limit_share: f32, reserve_share: f32) -> Result<(), L2dError> {
    if f64::from(limit_share) + f64::from(reserve_share) <= 1.0 + 1e-6 {
        return Ok(());
    }
    Err(invalid(format!(
        "`--memory-share` {limit_share} and `--reserve-share` {reserve_share} add up to more \
         than 1: the tool would fall below its reserve, and halve its batches, before it has \
         used its memory limit, so the limit could never be reached; with `--memory-share` \
         {limit_share} type a `--reserve-share` of at most {}, or with `--reserve-share` \
         {reserve_share} a `--memory-share` of at most {}, or type one of the two alone and \
         the other is set to what is left of 1",
        ((1.0 - f64::from(limit_share)) * 1e6).round() / 1e6,
        ((1.0 - f64::from(reserve_share)) * 1e6).round() / 1e6,
    )))
}

/// Refuses a memory limit that leaves nothing for a batch of a read: without this the
/// read itself refuses with a message about a record "larger than 1 B" (task 1.15).
fn check_room_for_a_batch(budget: &MemoryBudget, limit_given: bool) -> Result<(), L2dError> {
    let needed = PARSE_COST.batch_bytes + SMALLEST_BATCH_ROOM_BYTES;
    if budget.usable_bytes() >= needed {
        return Ok(());
    }
    let detail = format!(
        "the memory limit of {} ({} bytes) leaves nothing for a batch: {} is kept for the \
         tool itself, reading takes {} per batch before its first row, and the rows of a \
         batch need at least {}; a limit of {} or more can read a small input",
        human_bytes(budget.limit_bytes()),
        budget.limit_bytes(),
        human_bytes(PROCESS_BASELINE_BYTES),
        human_bytes(PARSE_COST.batch_bytes),
        human_bytes(SMALLEST_BATCH_ROOM_BYTES),
        human_bytes(PROCESS_BASELINE_BYTES + needed),
    );
    Err(if limit_given {
        invalid(detail)
    } else {
        refused(detail)
    })
}

/// Whether `directory` is `<name>-<12 hexadecimal digits>`.
fn is_revision_of(directory: &str, name: &str) -> bool {
    directory
        .strip_prefix(name)
        .and_then(|rest| rest.strip_prefix('-'))
        .is_some_and(|revision| {
            revision.len() == SHORT_REVISION_LEN
                && revision.bytes().all(|byte| byte.is_ascii_hexdigit())
        })
}

/// The settings of a baseline scorer.
#[derive(Debug, Clone, Serialize)]
pub struct SettingsReport {
    pub buckets: u32,
    pub ngram_max: u8,
    pub routing: &'static str,
    pub l2: f64,
    pub max_iter: u32,
    pub tolerance: f64,
}

/// The longest text of a logs frame, in bytes.
pub fn longest_text(logs: &LogsFrame) -> u64 {
    logs.frame()
        .column(LogsFrame::TEXT)
        .and_then(Column::str)
        .map(|texts| {
            texts
                .iter()
                .flatten()
                .map(|text| text.len() as u64)
                .max()
                .unwrap_or(0)
        })
        .unwrap_or(0)
}

/// What printing rows with texts of up to `longest` bytes takes, in bytes.
pub fn output_bytes(longest: u64) -> u64 {
    OUTPUT_BYTES.saturating_add(longest.saturating_mul(OUTPUT_TEXT_FACTOR))
}

/// Asks `budget` for what printing rows with texts of up to `longest` bytes takes.
pub fn require_output(budget: &MemoryBudget, longest: u64) -> Result<(), L2dError> {
    budget.require_whole(output_bytes(longest), "printing the result")
}

/// Reads an error rate as the analyst types it: a number above 0 and below 1.
pub fn error_rate(text: &str) -> Result<f32, String> {
    match text.trim().parse::<f32>() {
        Ok(rate) if rate > 0.0 && rate < 1.0 => Ok(rate),
        _ => Err("the error rate must be a number above 0 and below 1, for example 0.05".into()),
    }
}

/// The refusal for `--store` on commands that will take a store once there is an
/// encoder to fill it.
pub fn store_not_available(command: &str) -> L2dError {
    refused(format!(
        "`l2d {command} --store` is not available yet: a store holds vectors, and there is \
         no encoder to make them before tasks 2.8 and 2.9; give the logs as a file with \
         `--input`"
    ))
}
