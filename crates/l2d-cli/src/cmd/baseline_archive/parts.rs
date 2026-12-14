//! Write scores, occurrence parts and the
//! manifest, and report their contents.

use super::{
    ArchivePosition, ArchiveReport, ArchiveRun, ArchiveSummary, Column, Context, DataFrame,
    DedupReport, EntryReport, L2dError, LogsFrame, MemoryBudget, MemoryReport, Operation,
    PartTable, PartWriter, PolarsError, SCORER_KIND, SCORES_NO_FEATURES, SCORES_RATIO, ScoreOut,
    Scoring, Serialize, TEXT_CHARS, Write, archive_report_text, human_bytes, io, output_failed,
    shown_text, write_manifest,
};

const SCORES_TABLE: &str = "scores";
const OCCURRENCES_TABLE: &str = "occurrences";

fn polars(error: PolarsError) -> L2dError {
    L2dError::Runtime {
        detail: format!("writing the scores failed: {error}"),
    }
}

/// One scored log of an archive: an element of `scores` in the JSON output.
#[derive(Debug, Serialize)]
struct ArchiveScoreRow<'a> {
    /// The row of the log in the parts, from 0, in order of first occurrence.
    row: u64,
    /// The path of the entry the log was first seen in, and the line in it.
    entry: &'a str,
    line: u64,
    text: &'a str,
    scorer: &'static str,
    ratio: f32,
    abstained: bool,
    no_features: bool,
}

/// What a table of the run is on disk: an element of `parts.tables` in the output.
#[derive(Debug, Serialize)]
struct TableReport<'a> {
    name: &'a str,
    rows: u64,
    /// How many part files.
    parts: u64,
    bytes: u64,
    rows_sha256: &'a str,
}

/// Where the parts are (requirement 13.11): the `parts` object of the output.
#[derive(Debug, Serialize)]
struct PartsReport<'a> {
    directory: String,
    manifest: String,
    rows: u64,
    bytes: u64,
    tables: Vec<TableReport<'a>>,
    deduplication: DedupReport,
    /// Free disk space of the work directory's volume before the run, and what the
    /// run was estimated to need.
    disk_free_bytes: u64,
    disk_estimated_bytes: u64,
}

/// The archive as the manifest records it (requirement 13.13).
#[derive(Serialize)]
struct ManifestInput<'a> {
    source_path: &'a str,
    content_sha256: &'a str,
    records: u64,
    distinct_texts: u64,
    skipped_count: u64,
    entries_total: u64,
    entries_read: u64,
    /// Every entry in directory order; a row's `entry` is an index into this list.
    entries: &'a [EntryReport],
}

#[derive(Serialize)]
struct ManifestScorer<'a> {
    kind: &'a str,
    name: &'a str,
    revision: &'a str,
}

#[derive(Serialize)]
struct ManifestSettings<'a> {
    entries: &'a [String],
    max_record_bytes: u64,
}

/// `manifest.json` of a run.
#[derive(Serialize)]
struct Manifest<'a> {
    format: &'static str,
    version: u32,
    command: &'static str,
    scorer: ManifestScorer<'a>,
    settings: ManifestSettings<'a>,
    input: ManifestInput<'a>,
    /// The rows of the scores table: the distinct logs of the archive.
    rows: u64,
    tables: [&'a PartTable; 2],
}
/// Reads the archive of `run`, scores every new text, writes the parts and the
/// manifest, and prints the rows and the report of the run to `out`, which the caller
/// began and ends. Returns the summary of the archive.
pub(super) fn write_scores<W: Write>(
    context: &Context,
    scoring: &Scoring<'_>,
    mut run: ArchiveRun,
    budget: &mut MemoryBudget,
    out: &mut ScoreOut<W>,
) -> Result<ArchiveSummary, L2dError> {
    let Scoring {
        scorer,
        report,
        settings,
        limit,
    } = *scoring;
    let mut scores_out = PartWriter::new(run.work(), SCORES_TABLE)?;
    let mut rows: u64 = 0;
    let mut no_features: u64 = 0;
    let mut batches = run.input.batches(budget);
    while let Some(batch) = batches.next() {
        let logs: LogsFrame = batch?;
        let scores = scorer.score(&logs)?;
        let frame = logs.frame();
        let size = frame.height();
        let positions = frame
            .column(LogsFrame::FIRST_POSITION)
            .and_then(Column::u64)
            .map_err(polars)?;
        let (mut entries, mut lines) = (Vec::with_capacity(size), Vec::with_capacity(size));
        for position in positions.iter() {
            let at = ArchivePosition::unpack(position.unwrap_or(0));
            entries.push(at.entry);
            lines.push(at.line);
        }
        let ratio = scores.column(SCORES_RATIO).map_err(polars)?.clone();
        let flags = scores.column(SCORES_NO_FEATURES).map_err(polars)?.clone();
        no_features += u64::from(flags.bool().map_err(polars)?.sum().unwrap_or(0));
        if rows < limit {
            let texts = frame
                .column(LogsFrame::TEXT)
                .and_then(Column::str)
                .map_err(polars)?;
            let ratios = ratio.f32().map_err(polars)?;
            let flagged = flags.bool().map_err(polars)?;
            for index in 0..size.min((limit - rows) as usize) {
                let text = texts.get(index).unwrap_or_default();
                let ratio = ratios.get(index).unwrap_or(f32::NAN);
                let flagged = flagged.get(index).unwrap_or(false);
                let written = match &mut *out {
                    ScoreOut::Json(json) => json.element(&ArchiveScoreRow {
                        row: rows + index as u64,
                        entry: batches.entry_path(entries[index]).unwrap_or_default(),
                        line: lines[index],
                        text,
                        scorer: SCORER_KIND,
                        ratio,
                        abstained: false,
                        no_features: flagged,
                    }),
                    ScoreOut::Text(out) => writeln!(
                        out,
                        "  {ratio:.4}  {}{}",
                        if flagged { "[no features] " } else { "" },
                        shown_text(text, TEXT_CHARS)
                    ),
                };
                written.map_err(output_failed)?;
            }
        }
        let mut part = DataFrame::new(vec![
            Column::new(
                "row".into(),
                (rows..rows + size as u64).collect::<Vec<u64>>(),
            ),
            Column::new("entry".into(), entries),
            Column::new("line".into(), lines),
            frame.column(LogsFrame::TEXT).map_err(polars)?.clone(),
            ratio,
            flags,
        ])
        .map_err(polars)?;
        scores_out.write(&mut part)?;
        rows += size as u64;
    }
    drop(batches);

    // The occurrence counts over the archive, known now.
    let mut occurrences_out = PartWriter::new(run.work(), OCCURRENCES_TABLE)?;
    let mut counted: u64 = 0;
    for chunk in run.input.occurrence_counts() {
        let counts = chunk?;
        let size = counts.len() as u64;
        let mut part = DataFrame::new(vec![
            Column::new(
                "row".into(),
                (counted..counted + size).collect::<Vec<u64>>(),
            ),
            Column::new("occurrences".into(), counts),
        ])
        .map_err(polars)?;
        occurrences_out.write(&mut part)?;
        counted += size;
    }
    if counted != rows {
        return Err(L2dError::Runtime {
            detail: format!("{rows} rows were scored, and {counted} occurrence counts were read"),
        });
    }

    let plan = run
        .input
        .batch_plan()
        .cloned()
        .ok_or_else(|| L2dError::Runtime {
            detail: "the archive was read without a batch plan".into(),
        })?;
    let dedup = run.input.disk_dedup();
    let at_once = run.input.entries_at_once();
    let (disk_free, disk_estimated) = run.disk_check();
    // The directory holds the parts from here on, so it stays when `dir` is let go.
    let (summary, dir) = run.finish();
    let work = dir.work();
    let (scores_table, occurrences_table) = (scores_out.finish(), occurrences_out.finish());
    let archive_report = ArchiveReport::of(&summary);
    let source_path = summary.input.source_path.to_string_lossy();
    let manifest_path = write_manifest(
        work,
        &Manifest {
            format: "l2d-result-parts",
            version: 1,
            command: "baseline score",
            scorer: ManifestScorer {
                kind: report.kind,
                name: &report.name,
                revision: &report.revision,
            },
            settings: ManifestSettings {
                entries: &settings.entries,
                max_record_bytes: settings.max_record_bytes,
            },
            input: ManifestInput {
                source_path: &source_path,
                content_sha256: &summary.input.content_sha256,
                records: summary.input.records,
                distinct_texts: summary.input.distinct_texts,
                skipped_count: summary.input.skipped.len() as u64,
                entries_total: summary.entries.len() as u64,
                entries_read: summary.read().count() as u64,
                entries: &summary.entries,
            },
            rows,
            tables: [&scores_table, &occurrences_table],
        },
    )?;

    let tables = vec![
        table_report(&scores_table),
        table_report(&occurrences_table),
    ];
    let parts = PartsReport {
        directory: work.path().to_string_lossy().into_owned(),
        manifest: manifest_path.to_string_lossy().into_owned(),
        rows,
        bytes: scores_table.bytes() + occurrences_table.bytes(),
        tables,
        deduplication: DedupReport::of(dedup, summary.input.distinct_texts),
        disk_free_bytes: disk_free,
        disk_estimated_bytes: disk_estimated,
    };
    let memory = context.memory_report(
        budget,
        vec![Operation::batches("read", summary.input.records, plan).with_entries_at_once(at_once)],
    );

    let omitted = rows.saturating_sub(limit);
    let written = match &mut *out {
        ScoreOut::Json(json) => (|| {
            json.end_list()?;
            json.field("scored", &rows)?;
            json.field("rows_omitted", &omitted)?;
            json.field("no_features", &no_features)?;
            json.field("input", &archive_report)?;
            json.field("parts", &parts)?;
            json.field("memory", &memory)
        })(),
        ScoreOut::Text(out) => text_report(
            out,
            omitted,
            no_features,
            &archive_report,
            &parts,
            &memory,
            limit,
        ),
    };
    written.map_err(output_failed)?;
    Ok(summary)
}

fn table_report(table: &PartTable) -> TableReport<'_> {
    TableReport {
        name: &table.name,
        rows: table.rows,
        parts: table.parts.len() as u64,
        bytes: table.bytes(),
        rows_sha256: &table.rows_sha256,
    }
}

fn text_report(
    out: &mut impl Write,
    omitted: u64,
    no_features: u64,
    archive: &ArchiveReport<'_>,
    parts: &PartsReport<'_>,
    memory: &MemoryReport,
    limit: u64,
) -> io::Result<()> {
    if omitted > 0 {
        writeln!(
            out,
            "  ... {omitted} more (`--limit` sets how many are shown)"
        )?;
    }
    if no_features > 0 {
        writeln!(
            out,
            "logs with no features: {no_features} (they share one constant ratio)"
        )?;
    }
    archive_report_text(out, archive, limit)?;
    writeln!(out, "result parts: {}", parts.directory)?;
    writeln!(out, "  manifest: {}", parts.manifest)?;
    for table in &parts.tables {
        writeln!(
            out,
            "  {}: {} rows in {} {}, {}",
            table.name,
            table.rows,
            table.parts,
            if table.parts == 1 { "part" } else { "parts" },
            human_bytes(table.bytes)
        )?;
    }
    parts
        .deduplication
        .write_text(out, parts.disk_free_bytes, parts.disk_estimated_bytes)?;
    memory.write_text(out)
}
