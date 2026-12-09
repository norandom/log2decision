//! Reading the logs of a mark set's input or store (`read_logs`): the view of one log
//! as its reader hands it out (`LogView`), its side under a mark set (`MarkSide`), the
//! sink that takes the logs (`LogSink`), and what the mark set holds (`marks_bytes`).

use l2d_core::input::PARSE_BATCH_BYTES;
use l2d_core::marks::{MARKED_ID_BYTES, MarkSet};
use l2d_core::memory::{PROCESS_BASELINE_BYTES, exact};
use l2d_core::polars::prelude::{Column, DataFrame, PolarsError};
use l2d_core::{
    ArchivePosition, ArchiveSummary, InputSummary, L2dError, LogsFrame, MemoryBudget, ZipInput,
};

use super::RedactionInput;

/// What the mark set holds of its logs, in bytes.
pub(crate) fn marks_bytes(marks: &MarkSet) -> u64 {
    8 * (marks.positions().len() + marks.deselected().len()) as u64
        + MARKED_ID_BYTES * (marks.id_count() + marks.deselected_id_count()) as u64
}

fn frame_failed(doing: &str, error: &PolarsError) -> L2dError {
    L2dError::Runtime {
        detail: format!("{doing} failed: {error}"),
    }
}

/// One log as a reader of the input hands it out (task 1.23 reads the same way).
pub(crate) struct LogView<'a> {
    pub text: &'a str,
    /// The first position in an input; `None` for a store.
    pub position: Option<u64>,
    /// The id of a stored log; `None` for an input.
    pub id: Option<&'a str>,
    /// The group key the adapter gave the log (a file's `group` column).
    pub group: Option<&'a str>,
    /// The path of the archive entry the log was first read from.
    pub entry: Option<&'a str>,
    /// How often the text occurred (1 for a stored log).
    pub occurrences: u32,
    /// The store's sequence number of the log; `None` for an input.
    pub seq: Option<i64>,
}

/// What a mark set says of one log.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum MarkSide {
    /// Marked and not de-selected.
    Marked,
    /// Marked and de-selected: kept out of fitting and out of the proposals (16.3).
    Deselected,
    /// Not marked.
    Unmarked,
}

impl MarkSide {
    pub(crate) fn of(marks: &MarkSet, view: &LogView<'_>) -> Result<Self, L2dError> {
        Ok(match (view.position, view.id) {
            (Some(position), _) => {
                if marks.is_selected(position) {
                    MarkSide::Marked
                } else if marks.deselected().binary_search(&position).is_ok() {
                    MarkSide::Deselected
                } else {
                    MarkSide::Unmarked
                }
            }
            (None, Some(id)) => {
                if marks.is_selected_id(id)? {
                    MarkSide::Marked
                } else if marks.is_deselected_id(id)? {
                    MarkSide::Deselected
                } else {
                    MarkSide::Unmarked
                }
            }
            (None, None) => MarkSide::Unmarked,
        })
    }
}

/// Takes the logs a reader hands out.
pub(crate) trait LogSink {
    /// One log, in the input's order.
    fn log(&mut self, view: &LogView<'_>) -> Result<(), L2dError>;

    /// What the sink holds beside the batches now. Asked before the first batch and after
    /// every batch: an archive sizes its next batch with it, a store cuts it.
    fn beside(&mut self) -> u64;

    /// What a store is asked to charge for each row of a batch beside its own share,
    /// for what the sink keeps of the row (`MarkStore::text_batches`); 0 by default.
    fn per_row(&self) -> u64 {
        0
    }

    /// Told once an archive is open and checked, before the sink is asked what it holds
    /// beside the batches: the longest entry path of its directory and the most bytes a
    /// record may have. Nothing by default.
    fn archive_opened(&mut self, _longest_entry_path: u64, _max_record_bytes: u64) {}
}

/// Hands the logs of one logs frame (a file's, or a batch of an archive) to `sink`.
/// `entry_of` names the archive entry of a position.
fn frame_logs<'e>(
    frame: &DataFrame,
    sink: &mut dyn LogSink,
    entry_of: &dyn Fn(u64) -> Option<&'e str>,
) -> Result<(), L2dError> {
    let doing = "reading the logs of a batch";
    let column = |name: &str| {
        frame
            .column(name)
            .map_err(|error| frame_failed(doing, &error))
    };
    let texts = column(LogsFrame::TEXT)?
        .str()
        .map_err(|error| frame_failed(doing, &error))?;
    let positions = column(LogsFrame::FIRST_POSITION)?
        .u64()
        .map_err(|error| frame_failed(doing, &error))?;
    let groups = column(LogsFrame::GROUP)?
        .str()
        .map_err(|error| frame_failed(doing, &error))?;
    let occurrences = column(LogsFrame::OCCURRENCES)?
        .u32()
        .map_err(|error| frame_failed(doing, &error))?;
    for (((text, position), group), occurrences) in texts
        .into_no_null_iter()
        .zip(positions.into_no_null_iter())
        .zip(groups.iter())
        .zip(occurrences.into_no_null_iter())
    {
        sink.log(&LogView {
            text,
            position: Some(position),
            id: None,
            group,
            entry: entry_of(position),
            occurrences,
            seq: None,
        })?;
    }
    Ok(())
}

/// Hands every log of `input` to `sink`, in the input's order. `operation` names what
/// reads in a refusal; `held` is what the caller held before (an archive's reader sets
/// what is held itself, so it goes beside it). For an archive the archive is opened and
/// checked against the mark set first, and its summary returned.
pub(crate) fn read_logs(
    operation: &str,
    marks: &MarkSet,
    input: &RedactionInput<'_>,
    held: u64,
    budget: &mut MemoryBudget,
    sink: &mut dyn LogSink,
) -> Result<Option<ArchiveSummary>, L2dError> {
    let doing = "reading the logs of a batch";
    match input {
        RedactionInput::File { logs, .. } => {
            frame_logs(logs.frame(), sink, &|_| None)?;
            Ok(None)
        }
        RedactionInput::Archive { path, settings } => {
            let name = marks.name();
            let mut archive = ZipInput::open(path, settings, budget)?;
            let summary = InputSummary {
                source_path: path.to_path_buf(),
                records: 0,
                distinct_texts: 0,
                content_sha256: archive.content_sha256().to_string(),
                skipped: Vec::new(),
                label_conflicts: 0,
            };
            marks.require_archive(&summary, settings)?;
            sink.archive_opened(archive.longest_entry_path(), settings.max_record_bytes);
            let beside = held + sink.beside();
            archive.hold_beside(beside);
            let needed = archive.held_bytes() + PARSE_BATCH_BYTES;
            if needed > budget.usable_bytes() {
                return Err(L2dError::Refused {
                    reason: format!(
                        "{operation} for the mark set `{name}` needs {} before the first \
                         batch: {} beside the archive (what the operation and the mark set \
                         hold, room it keeps for what it takes of a batch, and what was held \
                         before), {} that the archive holds once its \
                         directory is read, and {} for the fixed memory of a batch; but the \
                         memory limit of {} leaves {} beside the {} kept for the tool itself; \
                         nothing was read",
                        exact(needed),
                        exact(beside),
                        exact(archive.held_bytes() - beside),
                        exact(PARSE_BATCH_BYTES),
                        exact(budget.limit_bytes()),
                        exact(budget.usable_bytes()),
                        exact(PROCESS_BASELINE_BYTES)
                    ),
                });
            }
            {
                let mut batches = archive.batches(budget);
                while let Some(batch) = batches.next() {
                    let batch = batch.map_err(|error| match error {
                        L2dError::Refused { reason } => L2dError::Refused {
                            reason: format!(
                                "{operation} for the mark set `{name}` holds {} beside the \
                                 archive (what the operation and the mark set hold, room it keeps \
                                 for what it takes of a batch, and what was held before): \
                                 {reason}",
                                exact(held + sink.beside())
                            ),
                        },
                        other => other,
                    })?;
                    let entries = &batches;
                    frame_logs(batch.frame(), sink, &|position| {
                        entries.entry_path(ArchivePosition::unpack(position).entry)
                    })?;
                    batches.hold_beside(held + sink.beside());
                }
            }
            Ok(Some(archive.finish()))
        }
        RedactionInput::Store(store) => {
            let beside = sink.beside();
            store.text_batches(beside, sink.per_row(), budget, &mut |batch| {
                let seqs = batch
                    .column("seq")
                    .and_then(Column::i64)
                    .map_err(|error| frame_failed(doing, &error))?;
                let ids = batch
                    .column("id")
                    .and_then(Column::str)
                    .map_err(|error| frame_failed(doing, &error))?;
                let texts = batch
                    .column(LogsFrame::TEXT)
                    .and_then(Column::str)
                    .map_err(|error| frame_failed(doing, &error))?;
                for ((seq, id), text) in seqs
                    .into_no_null_iter()
                    .zip(ids.into_no_null_iter())
                    .zip(texts.into_no_null_iter())
                {
                    sink.log(&LogView {
                        text,
                        position: None,
                        id: Some(id),
                        group: None,
                        entry: None,
                        occurrences: 1,
                        seq: Some(seq),
                    })?;
                }
                Ok(sink.beside())
            })?;
            Ok(None)
        }
    }
}
