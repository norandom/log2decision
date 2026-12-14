//! `l2d ingest`: read and summarize an input (requirements 1.1 to 1.4, 1.6), or a zip
//! archive of inputs (requirement 13).
//!
//! Nothing is kept: the command shows what a later command would read.
//!
//! # Archives
//!
//! A zip archive is read entry by entry, in batches that are counted and let go, so an
//! archive larger than the memory is summarized within the memory limit. The report
//! names every entry: read with its records, or not read with the reason. Entry names
//! are data from the archive; in the text output they are shown on one line with
//! control characters escaped.
//!
//! When the distinct texts of an archive outgrow the memory limit, they are
//! deduplicated on disk, as `l2d baseline score` does it and with the same code
//! ([`super::archive_run`]; task 1.20): the counts are those of a read in memory.
//! The disk is used only then (remediation of task 1.20): while the set fits, the
//! command makes no directory, looks at no disk, holds nothing more and prints what
//! it printed before task 1.20. When the set is frozen, the temporary files go to
//! `--work-dir DIR`, or to `<project>/work/ingest-<UTC time>-<process id>/` when it is
//! not given, which is made then; the free space of its volume is checked then against
//! an estimate, and a refusal there ends the command during the read (exit code 4, the
//! records read until then in the message, no report). A directory given with
//! `--work-dir` must be empty or absent, which is checked before the read. When the
//! command ends, however it ends, its files are gone, and so is every directory it
//! made; a directory that was there before stays, empty as it was. The output says
//! when the disk was used (`work` in JSON, two lines of the text output).
//!
//! The text output counts the entries that match no pattern and the directories and
//! lists the others; the JSON output lists every entry. In JSON a skipped record
//! carries `entry` and `line`, which are the fields to use, and the packed `position`
//! as a number, which exceeds 2^53 from entry index 8,192 on.
//!
//! A read of the archive file that fails (the disk, not the data) ends the command with
//! exit code 5 and no report.
//!
//! When an entry is damaged the command still prints the whole report, with the
//! records of the other entries, and then fails with exit code 2 (requirement 13.6).
//! With `--json` standard output then holds two lines: the report, and the error
//! envelope on the last line.

mod archive;

pub(crate) use archive::{ArchiveReport, archive_report_text, fail_when_damaged};

use std::io::{self, Write};
use std::path::{Path, PathBuf};

use clap::Args;
use l2d_core::{ArchiveSummary, EntryReport, EntrySkip, L2dError, ZipInput};
use serde::{Serialize, Serializer};

use super::archive_run::{DedupReport, spill_when_needed};
use super::common::{
    ArchiveArgs, AtOnceDefault, Context, DEFAULT_TEXT_LIMIT, InputArgs, InputReport, LabelCounts,
    MemoryReport, Operation, TEXT_CHARS, archive_input, read_input,
};
use crate::output::{JsonOut, output_failed, shown_text};

/// The options of `l2d ingest`.
#[derive(Debug, Clone, Args)]
pub struct IngestArgs {
    #[command(flatten)]
    pub input: InputArgs,

    /// Most skipped records listed in the text output [default: 20]; JSON lists all.
    /// For a zip archive also the most entries listed
    #[arg(long, value_name = "N")]
    pub limit: Option<u64>,

    #[command(flatten)]
    pub archive: ArchiveArgs,

    /// zip: the directory for the temporary files of deduplication on disk; it must
    /// be empty or absent, and is removed again when the command made it
    /// [default: work/ingest-<UTC time>-<process id>/ below the project]
    #[arg(long, value_name = "DIR")]
    pub work_dir: Option<PathBuf>,
}

/// Runs `l2d ingest`.
pub fn run(context: &Context, args: &IngestArgs) -> Result<(), L2dError> {
    let paths = context.paths()?;
    let mut budget = context.budget()?;
    if let Some(archive) = archive_input(&paths, &args.input)? {
        return run_archive(context, args, &archive);
    }
    args.archive
        .refuse_for_other_input(&[("--work-dir", args.work_dir.is_some())])?;
    let input = read_input(&paths, &args.input, &mut budget)?;
    let report = InputReport::of(&input.logs, &input.summary, input.adapter, &budget)?;
    let memory = context.memory_report(
        &budget,
        vec![Operation::batches(
            "read",
            input.summary.records,
            input.plan,
        )],
    );

    let out = io::stdout().lock();
    let written = if context.json {
        json(out, &report, &memory)
    } else {
        text(
            out,
            &report,
            &memory,
            args.limit.unwrap_or(DEFAULT_TEXT_LIMIT),
        )
    };
    written.map_err(output_failed)
}

fn json(out: impl Write, input: &impl Serialize, memory: &MemoryReport) -> io::Result<()> {
    let mut json = JsonOut::begin(io::BufWriter::new(out))?;
    json.field("command", "ingest")?;
    json.field("input", input)?;
    json.field("memory", memory)?;
    json.end()
}

fn text(
    out: impl Write,
    input: &InputReport<'_>,
    memory: &MemoryReport,
    limit: u64,
) -> io::Result<()> {
    let mut out = io::BufWriter::new(out);
    input.write_text(&mut out, limit)?;
    memory.write_text(&mut out)?;
    out.flush()
}

// --- Zip archives --------------------------------------------------------------------------

/// Where the temporary files of a read that went on on disk were: the `work` object of
/// the JSON output, which a read in memory does not have. The directory is gone again
/// when the command made it.
#[derive(Debug, Serialize)]
struct WorkReport {
    directory: String,
    deduplication: DedupReport,
    /// Free disk space of the directory's volume when the set was frozen, and what
    /// the read was estimated to need there.
    disk_free_bytes: u64,
    disk_estimated_bytes: u64,
}

/// Reads the archive at `archive` to its end and prints its report.
fn run_archive(context: &Context, args: &IngestArgs, archive: &Path) -> Result<(), L2dError> {
    let mut budget = context.budget()?;
    let mut input = ZipInput::open(
        archive,
        &args.archive.settings(AtOnceDefault::WhenTheyFit),
        &budget,
    )?;
    // Nothing is kept in the directory, so its name need not be told from the time
    // alone: with the process id two runs in one second do not meet.
    let name = format!("ingest-<UTC time>-{}", std::process::id());
    spill_when_needed(context, &mut input, &name, args.work_dir.as_deref())?;
    for batch in input.batches(&mut budget) {
        // Only the summary is wanted: the rows of a batch are let go at once.
        batch?;
    }
    let plan = input
        .batch_plan()
        .cloned()
        .ok_or_else(|| L2dError::Runtime {
            detail: "the archive was read without a batch plan".into(),
        })?;
    let work = match (input.disk_dedup(), input.freeze_disk()) {
        (Some(dedup), Some(disk)) => Some(WorkReport {
            directory: disk.directory.to_string_lossy().into_owned(),
            deduplication: DedupReport::of(Some(dedup), 0),
            disk_free_bytes: disk.free_bytes,
            disk_estimated_bytes: disk.estimated_bytes,
        }),
        _ => None,
    };
    let at_once = input.entries_at_once();
    // Nothing is kept: the files and what the run made of its directory go now.
    let summary = input.finish();
    let report = ArchiveReport::of(&summary);
    let memory = context.memory_report(
        &budget,
        vec![Operation::batches("read", summary.input.records, plan).with_entries_at_once(at_once)],
    );

    let out = io::stdout().lock();
    let written = if context.json {
        archive_json(out, &report, work.as_ref(), &memory)
    } else {
        archive_text(
            out,
            &report,
            work.as_ref(),
            &memory,
            args.limit.unwrap_or(DEFAULT_TEXT_LIMIT),
        )
    };
    written.map_err(output_failed)?;
    fail_when_damaged(&summary, archive)
}

fn archive_json(
    out: impl Write,
    input: &ArchiveReport<'_>,
    work: Option<&WorkReport>,
    memory: &MemoryReport,
) -> io::Result<()> {
    let mut json = JsonOut::begin(io::BufWriter::new(out))?;
    json.field("command", "ingest")?;
    json.field("input", input)?;
    // A read in memory is reported as before task 1.20.
    if let Some(work) = work {
        json.field("work", work)?;
    }
    json.field("memory", memory)?;
    json.end()
}

/// The text form of an archive's report, and the memory report.
fn archive_text(
    out: impl Write,
    report: &ArchiveReport<'_>,
    work: Option<&WorkReport>,
    memory: &MemoryReport,
    limit: u64,
) -> io::Result<()> {
    let mut out = io::BufWriter::new(out);
    archive_report_text(&mut out, report, limit)?;
    // A read that stayed in memory is reported as before task 1.20.
    if let Some(work) = work {
        work.deduplication
            .write_text(&mut out, work.disk_free_bytes, work.disk_estimated_bytes)?;
    }
    memory.write_text(&mut out)?;
    out.flush()
}
