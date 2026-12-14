//! Describe archive entries, skipped records and
//! damaged input in command reports.

use super::{
    ArchiveSummary, EntryReport, EntrySkip, L2dError, LabelCounts, Path, Serialize, Serializer,
    TEXT_CHARS, Write, io, shown_text,
};

/// Requirement 13.6: the records of the other entries are reported, and then the
/// command fails when an entry is damaged.
pub(crate) fn fail_when_damaged(summary: &ArchiveSummary, archive: &Path) -> Result<(), L2dError> {
    let mut damaged = summary.damaged();
    match damaged.next() {
        None => Ok(()),
        Some(first) => Err(L2dError::InvalidInput {
            detail: format!(
                "{} of the {} entries of {} are damaged; the first is `{}` ({}). The report \
                 above holds the records of the other entries",
                1 + damaged.count(),
                summary.entries.len(),
                archive.display(),
                shown_text(&first.path, TEXT_CHARS),
                first
                    .skipped
                    .as_ref()
                    .map_or_else(String::new, |skip| shown_text(
                        &skip.to_string(),
                        2 * TEXT_CHARS
                    )),
            ),
        }),
    }
}

/// The reasons an entry is not read, as they are counted in the report, in the order
/// they are shown.
const SKIP_KINDS: [&str; 9] = [
    "no_pattern_match",
    "not_text",
    "nested_archive",
    "encrypted",
    "unsupported_method",
    "directory",
    "link",
    "damaged",
    "not_reached",
];

fn skip_kind(skip: &EntrySkip) -> usize {
    match skip {
        EntrySkip::NoPatternMatch => 0,
        EntrySkip::NotText => 1,
        EntrySkip::NestedArchive => 2,
        EntrySkip::Encrypted => 3,
        EntrySkip::UnsupportedMethod(_) => 4,
        EntrySkip::Directory => 5,
        EntrySkip::Link => 6,
        EntrySkip::Damaged(_) => 7,
        EntrySkip::NotReached => 8,
    }
}

/// How many entries were not read, by reason: the `entries_not_read` object.
#[derive(Debug, Clone, Copy, Default)]
struct SkipCounts([u64; SKIP_KINDS.len()]);

impl Serialize for SkipCounts {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.collect_map(SKIP_KINDS.iter().zip(&self.0))
    }
}

/// One skipped record of an archive in the JSON output.
#[derive(Serialize)]
struct SkippedInEntry<'a> {
    /// The packed position, as in the logs frame: a number, like the positions of the
    /// other commands. From entry index 8,192 on it is above 2^53 and a reader that
    /// keeps numbers as doubles does not hold it exactly: `entry` and `line` are the
    /// fields to use.
    position: u64,
    entry: &'a str,
    line: u64,
    reason: &'a str,
}

/// The skipped records of an archive: written one by one, never as a list in memory.
struct SkippedRecords<'a>(&'a ArchiveSummary);

impl SkippedRecords<'_> {
    fn iter(&self) -> impl Iterator<Item = SkippedInEntry<'_>> {
        self.0.input.skipped.iter().map(|record| {
            let (entry, line) = self.0.locate(record.position).unwrap_or(("", 0));
            SkippedInEntry {
                position: record.position,
                entry,
                line,
                reason: &record.reason,
            }
        })
    }
}

impl Serialize for SkippedRecords<'_> {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.collect_seq(self.iter())
    }
}

/// What `l2d ingest` reports about an archive (requirements 13.3 and 13.13): the
/// `input` object of the JSON output. It has the fields of an ordinary input and, on
/// top, the entries.
#[derive(Serialize)]
pub(crate) struct ArchiveReport<'a> {
    source_path: String,
    adapter: &'static str,
    /// Records read from all entries, the skipped ones included.
    records: u64,
    distinct_texts: u64,
    /// The SHA-256 of the archive file.
    content_sha256: &'a str,
    label_conflicts: u64,
    skipped_count: u64,
    /// Every skipped record with its entry, its line and the reason.
    skipped: SkippedRecords<'a>,
    /// Distinct texts per label; the records of an archive carry no label.
    labels: LabelCounts,
    group_keys: u64,
    /// Entries in the archive's directory.
    entries_total: u64,
    /// Entries read to their end.
    entries_read: u64,
    /// Entries not read, by reason.
    entries_not_read: SkipCounts,
    /// Every entry in directory order: its path, the records read from it, and the
    /// reason it was not read (`null` when it was).
    entries: &'a [EntryReport],
}

impl<'a> ArchiveReport<'a> {
    pub(crate) fn of(summary: &'a ArchiveSummary) -> Self {
        let mut not_read = SkipCounts::default();
        for skip in summary
            .entries
            .iter()
            .filter_map(|entry| entry.skipped.as_ref())
        {
            not_read.0[skip_kind(skip)] += 1;
        }
        Self {
            source_path: summary.input.source_path.to_string_lossy().into_owned(),
            adapter: "zip",
            records: summary.input.records,
            distinct_texts: summary.input.distinct_texts,
            content_sha256: &summary.input.content_sha256,
            label_conflicts: summary.input.label_conflicts,
            skipped_count: summary.input.skipped.len() as u64,
            skipped: SkippedRecords(summary),
            labels: LabelCounts {
                unknown: summary.input.distinct_texts,
                ..LabelCounts::default()
            },
            group_keys: 0,
            entries_total: summary.entries.len() as u64,
            entries_read: summary.read().count() as u64,
            entries_not_read: not_read,
            entries: &summary.entries,
        }
    }
}

/// How a reason is called in the text output.
fn skip_words(kind: usize) -> &'static str {
    [
        "matching no entry pattern",
        "not text",
        "nested archives",
        "encrypted",
        "with an unsupported compression method",
        "directories",
        "symbolic links",
        "damaged",
        "not reached",
    ][kind]
}
/// The text form of an archive's report; at most `limit` entries read, entries not
/// read and skipped records are listed. Entries that match no pattern and directories
/// are counted, not listed.
pub(crate) fn archive_report_text(
    out: &mut dyn Write,
    report: &ArchiveReport<'_>,
    limit: u64,
) -> io::Result<()> {
    let listed = limit as usize;
    let more = |out: &mut dyn Write, count: u64| match count.saturating_sub(limit) {
        0 => Ok(()),
        rest => writeln!(out, "    ... {rest} more"),
    };
    let name = |path: &str| shown_text(path, 2 * TEXT_CHARS);

    writeln!(out, "input: {}", report.source_path)?;
    writeln!(out, "  adapter: {}", report.adapter)?;
    writeln!(
        out,
        "  records read: {} ({} skipped)",
        report.records, report.skipped_count
    )?;
    writeln!(
        out,
        "  distinct texts: {} ({} good, {} bad, {} unknown)",
        report.distinct_texts, report.labels.good, report.labels.bad, report.labels.unknown
    )?;
    writeln!(out, "  content SHA-256: {}", report.content_sha256)?;
    let not_read = report.entries_total - report.entries_read;
    writeln!(
        out,
        "  entries: {} in the archive, {} read, {not_read} not read",
        report.entries_total, report.entries_read
    )?;
    if not_read > 0 {
        let counts: Vec<String> = (report.entries_not_read.0.iter().enumerate())
            .filter(|(_, count)| **count > 0)
            .map(|(kind, count)| format!("{count} {}", skip_words(kind)))
            .collect();
        writeln!(out, "    not read: {}", counts.join(", "))?;
    }
    if report.entries_read > 0 {
        writeln!(out, "  entries read: {}", report.entries_read)?;
        let read = report
            .entries
            .iter()
            .filter(|entry| entry.skipped.is_none());
        for entry in read.take(listed) {
            writeln!(out, "    {}: {} records", name(&entry.path), entry.records)?;
        }
        more(&mut *out, report.entries_read)?;
    }
    let reported = |entry: &&EntryReport| {
        !matches!(
            entry.skipped,
            None | Some(EntrySkip::NoPatternMatch | EntrySkip::Directory)
        )
    };
    let reported_count = report.entries.iter().filter(reported).count() as u64;
    if reported_count > 0 {
        writeln!(out, "  entries not read: {reported_count}")?;
        for entry in report.entries.iter().filter(reported).take(listed) {
            let reason = entry.skipped.as_ref().map(ToString::to_string);
            write!(
                out,
                "    {}: {}",
                name(&entry.path),
                shown_text(&reason.unwrap_or_default(), 2 * TEXT_CHARS)
            )?;
            match entry.records {
                0 => writeln!(out)?,
                records => writeln!(out, " ({records} records were read before that)")?,
            }
        }
        more(&mut *out, reported_count)?;
    }
    if report.skipped_count > 0 {
        writeln!(out, "  skipped records: {}", report.skipped_count)?;
        for record in report.skipped.iter().take(listed) {
            writeln!(
                out,
                "    {} line {}: {}",
                name(record.entry),
                record.line,
                shown_text(record.reason, 2 * TEXT_CHARS)
            )?;
        }
        more(&mut *out, report.skipped_count)?;
    }
    Ok(())
}
