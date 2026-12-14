//! `l2d baseline score` on a zip archive (requirements 13.11 and 13.12, task 1.17).
//!
//! The archive is read entry by entry in batches ([`ZipInput`]); every batch's new
//! texts are scored and written at once as a Parquet part, so neither the logs nor the
//! ratios of an archive are in memory as a whole. Standard output shows the first rows
//! and says where the parts are.
//!
//! # The work directory
//!
//! `--work-dir DIR`, or `<project>/work/baseline-score-<UTC time>/` when it is not
//! given. The directory must be empty or absent; the run creates it and writes nothing
//! outside it. The free space of its volume is compared with an estimate of what the
//! run needs, and the run is refused when it is less:
//!
//! - before anything is read, for the parts: the bytes the selected entries take in the
//!   archive (text compressed by zstd in place of deflate), plus 16 bytes per 64 bytes
//!   of unpacked text for the numbers of a row; and for the key file of the occurrence
//!   counts, written from the first batch, the most it can take under the memory limit
//!   (16 bytes per slot of 21 the limit holds; a bound, review round 2 of task 1.20);
//! - when the set of distinct texts is frozen and the read goes on on disk (task 1.20,
//!   remediation), for deduplication on disk, what [`super::archive_run`] states (the
//!   unpacked bytes of the selected entries, and the 32 bytes of a row on disk for as
//!   many rows as records of 6 bytes would make of them), with the estimate of the
//!   parts again beside it. A run that stays in memory takes this check not at all.
//!
//! The directory, the checks and the deduplication on disk are shared with `l2d
//! ingest` ([`super::archive_run`]). A run that is refused before it wrote a part
//! removes the directory again when it made it. The `disk_free_bytes` and
//! `disk_estimated_bytes` of the output are those of the last check taken.
//!
//! # A failure after the first row
//!
//! A run can be refused long after its first row (a partition of deduplication on disk
//! whose keys do not fit, too little free disk at the freeze). With `--json` the
//! document that was begun is then ended as
//! a whole document with `"incomplete":true`, and the error envelope follows on the
//! next line. The parts written until then stay, without a manifest.
//!
//! # What is written
//!
//! - `scores-NNNNNN.parquet`, one part per batch that has new texts: `row` (from 0, in
//!   order of first occurrence), `entry` (the index of the entry in the archive's
//!   directory, which is its index in the manifest's `input.entries`), `line` (1-based,
//!   in that entry), `text`, `ratio`, `no_features`. One row per distinct log.
//! - `occurrences-NNNNNN.parquet`, written after the last entry: `row` and
//!   `occurrences`, how often the log of that row occurred in the archive. The count is
//!   only known at the end, which is why it is not a column of the scores.
//! - `manifest.json`, written last: the scorer, the archive with its hash, every entry
//!   with its record count or the reason it was not read (requirement 13.13), and per
//!   table its columns, rows, parts (file, rows, bytes, SHA-256) and `rows_sha256`.
//!   A directory without a manifest holds a run that did not end.
//!
//! The manifest and the parts hold no time and no host figure: the same archive,
//! scorer, options and batch size give the same bytes. Another batch size (or a memory
//! limit that moves the deduplication to disk) cuts the same rows into other parts:
//! the files differ, `rows_sha256` of each table does not.
//!
//! # Memory
//!
//! Held beside the archive for the whole run and counted by the archive's reader: the
//! loaded scorer, hashing a text of the maximum record length, and printing one. A
//! batch's frame, its scores and the encoding of its part live between two batches,
//! in the memory the batch itself was allowed (six times its text and 500 bytes a row),
//! which is free by then.

mod parts;

use parts::write_scores;

use std::io::{self, Write};
use std::path::Path;

use l2d_baseline::scorer::{BaselineScorer, SCORER_KIND, SCORES_NO_FEATURES, SCORES_RATIO};
use l2d_core::parts::{PartTable, PartWriter, write_manifest};
use l2d_core::polars::prelude::{Column, DataFrame, PolarsError};
use l2d_core::{
    ArchivePosition, ArchiveSummary, EntryReport, L2dError, LogsFrame, MemoryBudget, ZipInput,
    ZipInputSettings, most_key_file_bytes,
};
use serde::Serialize;

use super::archive_run::{ArchiveRun, DedupReport};
use super::baseline::ScoreArgs;
use super::common::{
    AtOnceDefault, Context, DEFAULT_TEXT_LIMIT, MemoryReport, Operation, ScorerReport, TEXT_CHARS,
    find_model, load_scorer, output_bytes, required,
};
use super::ingest::{ArchiveReport, archive_report_text, fail_when_damaged};
use crate::output::{JsonOut, human_bytes, output_failed, shown_text};

/// The numbers of a row in a part, per this many bytes of unpacked text: an entry of
/// short lines has more rows than its packed size suggests.
const NUMBERS_PER_TEXT_BYTES: u64 = 4;
/// The least the parts are estimated at.
const SMALLEST_PARTS_BYTES: u64 = 1024 * 1024;

/// Where the rows of the command go.
enum ScoreOut<W: Write> {
    Json(JsonOut<W>),
    Text(W),
}

/// Scores the archive at `archive` into result parts.
pub fn score(context: &Context, args: &ScoreArgs, archive: &Path) -> Result<(), L2dError> {
    let given = required(
        "--baseline",
        &args.baseline,
        "the saved scorer to score with",
    )?;
    let paths = context.paths()?;
    let mut budget = context.budget()?;
    let guard = l2d_core::resource::ResourceGuard::tracked(
        "archive scoring",
        l2d_core::resource::busy_choice(),
        budget.usage(),
    )?;
    let directory = find_model(
        &paths.baselines_dir(),
        "--baseline",
        "baseline scorer",
        given,
    )?;
    let scorer = load_scorer(&paths, &directory, &mut budget)?;
    let report = ScorerReport::of(&scorer, &directory);

    // One entry at a time unless asked: more were measured no faster here (task 1.19).
    let settings = args.archive.settings(AtOnceDefault::One);
    let mut input = ZipInput::open(archive, &settings, &budget)?;

    // What the run holds beside the archive: the scorer, hashing the longest text an
    // entry can give, and printing it.
    let fixed = scorer
        .scoring_bytes(settings.max_record_bytes)
        .saturating_add(output_bytes(settings.max_record_bytes));
    budget.require_whole(fixed, "scoring and printing the ratios")?;
    input.hold_beside(budget.held_bytes().saturating_add(fixed));

    // The work directory, and the room on its disk (module documentation).
    let selected = input.selected_bytes();
    let parts_estimate = SMALLEST_PARTS_BYTES
        .saturating_add(selected.packed)
        .saturating_add(selected.unpacked / NUMBERS_PER_TEXT_BYTES);
    let run = ArchiveRun::prepare(
        context,
        input,
        "baseline-score-<UTC time>",
        args.work_dir.as_deref(),
        parts_estimate,
        most_key_file_bytes(budget.limit_bytes()),
    )?;

    let limit = args.limit.unwrap_or(DEFAULT_TEXT_LIMIT);
    let stdout = io::BufWriter::new(io::stdout().lock());
    let mut out = if context.json {
        let mut json = JsonOut::begin(stdout).map_err(output_failed)?;
        (|| {
            json.field("command", "baseline score")?;
            json.field("scorer", &report)?;
            json.begin_list("scores")
        })()
        .map_err(output_failed)?;
        ScoreOut::Json(json)
    } else {
        let mut text = stdout;
        (|| {
            writeln!(
                text,
                "scorer: {} {} (revision {})",
                report.kind, report.name, report.revision
            )?;
            writeln!(
                text,
                "ratios of the distinct texts of {}, in input order (0 looks good, 1 looks \
                 bad); all of them go to the result parts",
                archive.display()
            )?;
            writeln!(text, "   ratio  text")
        })()
        .map_err(output_failed)?;
        ScoreOut::Text(text)
    };

    let scoring = Scoring {
        scorer: &scorer,
        report: &report,
        settings: &settings,
        limit,
    };
    let outcome = write_scores(context, &scoring, run, &mut budget, &mut out);
    // A run that failed after its first row still ends the document it began.
    let ended = match (out, &outcome) {
        (ScoreOut::Json(json), Ok(_)) => json.end(),
        (ScoreOut::Json(json), Err(_)) => json.cut_off(),
        (ScoreOut::Text(mut out), _) => out.flush(),
    };
    let summary = outcome?;
    ended.map_err(output_failed)?;
    guard.finish()?;
    fail_when_damaged(&summary, archive)
}

/// What scoring an archive is done with.
struct Scoring<'a> {
    scorer: &'a BaselineScorer,
    report: &'a ScorerReport,
    settings: &'a ZipInputSettings,
    /// Most rows printed.
    limit: u64,
}
