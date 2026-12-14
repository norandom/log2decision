//! Count and report the labels, groups and
//! skipped records of an input.

use super::{
    Column, HashSet, InputSummary, L2dError, LogsFrame, MemoryBudget, SUMMARY_ROW_BYTES, Serialize,
    SkippedRecord, TEXT_CHARS, Write, io,
};

/// How many distinct texts carry each label.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize)]
pub struct LabelCounts {
    pub good: u64,
    pub bad: u64,
    pub unknown: u64,
}

/// What a command reports about the input it read (requirements 1.4, 1.6): the `input`
/// object of the JSON output.
#[derive(Debug, Clone, Serialize)]
pub struct InputReport<'a> {
    pub source_path: String,
    pub adapter: &'static str,
    /// Records read, the skipped ones included. For CSV these are data rows, not lines
    /// of the file.
    pub records: u64,
    pub distinct_texts: u64,
    pub content_sha256: String,
    /// Distinct texts that occurred with both labels and are therefore `unknown`.
    pub label_conflicts: u64,
    pub skipped_count: u64,
    /// Every skipped record with its position and the reason (the summary's own list,
    /// not a copy).
    pub skipped: &'a [SkippedRecord],
    /// Distinct texts per label.
    pub labels: LabelCounts,
    /// Distinct group keys.
    pub group_keys: u64,
}

impl<'a> InputReport<'a> {
    /// Counts the labels and the group keys of the logs read by `adapter` and takes
    /// over their summary.
    pub fn of(
        logs: &LogsFrame,
        summary: &'a InputSummary,
        adapter: &'static str,
        budget: &MemoryBudget,
    ) -> Result<Self, L2dError> {
        budget.require_whole(
            (logs.len() as u64).saturating_mul(SUMMARY_ROW_BYTES),
            "summarizing the input",
        )?;
        let failed = |error: &dyn std::fmt::Display| L2dError::Runtime {
            detail: format!("summarizing the input failed: {error}"),
        };
        let frame = logs.frame();
        let labels = frame
            .column(LogsFrame::LABEL)
            .and_then(Column::str)
            .map_err(|error| failed(&error))?;
        let mut counts = LabelCounts::default();
        for label in labels.iter().flatten() {
            match label {
                "good" => counts.good += 1,
                "bad" => counts.bad += 1,
                _ => counts.unknown += 1,
            }
        }
        let groups = frame
            .column(LogsFrame::GROUP)
            .and_then(Column::str)
            .map_err(|error| failed(&error))?;
        let group_keys = groups.iter().flatten().collect::<HashSet<&str>>().len() as u64;
        Ok(Self {
            source_path: summary.source_path.to_string_lossy().into_owned(),
            adapter,
            records: summary.records,
            distinct_texts: summary.distinct_texts,
            content_sha256: summary.content_sha256.clone(),
            label_conflicts: summary.label_conflicts,
            skipped_count: summary.skipped.len() as u64,
            skipped: &summary.skipped,
            labels: counts,
            group_keys,
        })
    }

    /// The text form; at most `limit` skipped records are listed.
    pub fn write_text(&self, out: &mut impl Write, limit: u64) -> io::Result<()> {
        writeln!(out, "input: {}", self.source_path)?;
        writeln!(out, "  adapter: {}", self.adapter)?;
        writeln!(
            out,
            "  records read: {} ({} skipped)",
            self.records, self.skipped_count
        )?;
        writeln!(
            out,
            "  distinct texts: {} ({} good, {} bad, {} unknown)",
            self.distinct_texts, self.labels.good, self.labels.bad, self.labels.unknown
        )?;
        writeln!(
            out,
            "  texts with conflicting labels: {}",
            self.label_conflicts
        )?;
        writeln!(out, "  group keys: {}", self.group_keys)?;
        writeln!(out, "  content SHA-256: {}", self.content_sha256)?;
        if self.skipped_count > 0 {
            writeln!(out, "  skipped records: {}", self.skipped_count)?;
            for skipped in self.skipped.iter().take(limit as usize) {
                writeln!(
                    out,
                    "    position {}: {}",
                    skipped.position,
                    crate::output::shown_text(&skipped.reason, 2 * TEXT_CHARS)
                )?;
            }
            if self.skipped_count > limit {
                writeln!(out, "    ... {} more", self.skipped_count - limit)?;
            }
        }
        Ok(())
    }
}
