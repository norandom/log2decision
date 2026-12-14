//! Search an input and optionally persist its existing, labelled MarkSet contract.
//! Archives are read twice: collect positions, then print borrowed texts. No matching
//! text survives its batch, and the second pass holds a fixed reservation (no reader
//! lag or growing copies). Both passes use the same entry selection and source hash.

mod matching;

use super::discover_store;
pub use matching::run;

use std::io::{self, Write};
use std::path::Path;

use clap::{Args, ValueEnum};
use l2d_core::{
    ArchivePosition, L2dError, Label, LogsFrame, MarkQuery, MarkSet, MemoryBudget, ProjectPaths,
    ZipInput,
};
use serde::Serialize;

use super::common::{
    self, ArchiveArgs, AtOnceDefault, Context, InputArgs, MemoryReport, Operation,
};
use super::ingest::{ArchiveReport, archive_report_text, fail_when_damaged};
use crate::output::{JsonOut, output_failed, shown_text};

#[derive(Debug, Clone, Copy, ValueEnum)]
pub enum MarkLabel {
    Bad,
    Good,
}

#[derive(Debug, Args)]
pub struct MarkArgs {
    #[command(flatten)]
    pub input: InputArgs,
    #[command(flatten)]
    pub archive: ArchiveArgs,
    /// Search original logs in this store, identified by their stable record IDs
    #[arg(long, conflicts_with = "input")]
    pub store: Option<String>,
    /// Select these original positions in a file or archive
    #[arg(long = "position", conflicts_with_all=["phrase","regex","store"])]
    pub positions: Vec<u64>,
    /// Match this literal, case-sensitive substring
    #[arg(long, required_unless_present_any = ["regex","positions"], conflicts_with = "regex")]
    pub phrase: Option<String>,
    /// Match this regular expression (use (?i) for case-insensitive matching)
    #[arg(long, required_unless_present_any = ["phrase","positions"])]
    pub regex: Option<String>,
    /// Analyst label saved with the marks; dataset labels do not choose matches
    #[arg(long, value_enum, default_value = "bad")]
    pub label: MarkLabel,
    /// Save as marks/<NAME>.json in the project
    #[arg(long)]
    pub name: Option<String>,
}

#[derive(Serialize)]
struct Match<'a> {
    first_position: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    entry: Option<&'a str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    line: Option<u64>,
    text: &'a str,
}

fn rows<'a>(
    logs: &LogsFrame,
    marks: &MarkSet,
    out: &mut MarkOut<impl Write>,
    locate: impl Fn(u64) -> Option<(&'a str, u64)>,
) -> Result<(), L2dError> {
    let frame = logs.frame();
    let failed = |error| L2dError::Runtime {
        detail: format!("reading marked rows failed: {error}"),
    };
    let positions = frame
        .column(LogsFrame::FIRST_POSITION)
        .and_then(|column| column.u64())
        .map_err(failed)?;
    let texts = frame
        .column(LogsFrame::TEXT)
        .and_then(|column| column.str())
        .map_err(failed)?;
    for (position, text) in positions.into_no_null_iter().zip(texts.into_no_null_iter()) {
        if marks.is_selected(position) {
            let location = locate(position);
            out.row(&Match {
                first_position: position,
                entry: location.map(|p| p.0),
                line: location.map(|p| p.1),
                text,
            })?;
        }
    }
    Ok(())
}

enum MarkOut<W: Write> {
    Json(JsonOut<W>),
    Text(W),
}
impl<W: Write> MarkOut<W> {
    fn begin(out: W, json: bool) -> Result<Self, L2dError> {
        if json {
            let mut out = JsonOut::begin(out).map_err(output_failed)?;
            out.field("command", "mark").map_err(output_failed)?;
            out.begin_list("matches").map_err(output_failed)?;
            Ok(Self::Json(out))
        } else {
            Ok(Self::Text(out))
        }
    }
    fn row(&mut self, row: &Match<'_>) -> Result<(), L2dError> {
        match self {
            Self::Json(out) => out.element(row),
            Self::Text(out) => match (row.entry, row.line) {
                (Some(entry), Some(line)) => writeln!(
                    out,
                    "{}:{line}  {}",
                    shown_text(entry, 120),
                    shown_text(row.text, 120)
                ),
                _ => writeln!(out, "{}  {}", row.first_position, shown_text(row.text, 120)),
            },
        }
        .map_err(output_failed)
    }
    fn store_row(&mut self, id: &str, text: &str) -> Result<(), L2dError> {
        #[derive(Serialize)]
        struct StoreMatch<'a> {
            id: &'a str,
            text: &'a str,
        }
        match self {
            Self::Json(out) => out.element(&StoreMatch { id, text }),
            Self::Text(out) => writeln!(out, "{}  {}", id, shown_text(text, 120)),
        }
        .map_err(output_failed)
    }
    fn cut_off(self) -> Result<(), L2dError> {
        match self {
            Self::Json(out) => out.cut_off(),
            Self::Text(mut out) => out.flush(),
        }
        .map_err(output_failed)
    }
    fn finish(
        self,
        marks: &MarkSet,
        saved: Option<&Path>,
        input: &impl Serialize,
        memory: &MemoryReport,
    ) -> Result<(), L2dError> {
        (|| match self {
            Self::Json(mut out) => {
                out.end_list()?;
                out.field("count", &marks.count())?;
                out.field("label", &marks.label())?;
                out.field("query", marks.query())?;
                out.field("source", marks.source())?;
                out.field("saved", &saved)?;
                out.field("input", input)?;
                out.field("memory", memory)?;
                out.end()
            }
            Self::Text(mut out) => {
                writeln!(
                    out,
                    "{} distinct texts marked {}",
                    marks.count(),
                    marks.label().as_str()
                )?;
                if let Some(saved) = saved {
                    writeln!(out, "saved: {}", shown_text(&saved.to_string_lossy(), 240))?;
                }
                memory.write_text(&mut out)?;
                out.flush()
            }
        })()
        .map_err(output_failed)
    }
}
