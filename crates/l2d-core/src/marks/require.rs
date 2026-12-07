//! The checks that an input or a store is the one a mark set was made on, and the
//! marked rows of a batch of that input.

use polars::prelude::{BooleanChunked, Column, NewChunkedArray};

use crate::error::L2dError;
use crate::input::frame_error;
use crate::memory::MemoryBudget;
use crate::types::{InputSummary, LogsFrame};
use crate::zip_input::ZipInputSettings;

use super::{InputInterpretation, MarkSet, MarkStore, MarkedSource};

impl MarkSet {
    /// Verify original bytes and the effective position/text/group/count mapping.
    pub fn require_file(
        &self,
        summary: &InputSummary,
        logs: &LogsFrame,
        budget: &MemoryBudget,
    ) -> Result<(), L2dError> {
        self.require_input(summary, None)?;
        self.input()
            .expect("validated input")
            .require_interpretation(&InputInterpretation::file(logs,budget)?)
            .map_err(|error| {
                let present = logs.frame()
                    .column(LogsFrame::FIRST_POSITION).expect("checked frame")
                    .u64().expect("position")
                    .into_no_null_iter()
                    .filter(|pos| self.is_selected(*pos))
                    .count();
                L2dError::Refused {
                    reason: format!(
                        "could not verify {} marked logs in `{}`: {present} selected positions present; {error}",
                        self.selected_count(), self.name()
                    )
                }
            })
    }

    /// The archive bytes, entry patterns and line limit determine the history.
    pub fn require_archive(
        &self,
        summary: &InputSummary,
        settings: &ZipInputSettings,
    ) -> Result<(), L2dError> {
        self.require_input(summary, Some(&settings.entries))?;
        self.input()
            .expect("validated input")
            .require_interpretation(&InputInterpretation::archive(settings))
    }

    /// Checks that `summary` is of the input the mark set was made on, read the same
    /// way: the same content hash, and for an archive the same entry patterns
    /// (`archive_entries`: the patterns it is read with now, `None` for a file).
    /// [`L2dError::Refused`] naming both otherwise: the positions of the mark set name
    /// other logs, or none, in another input, and in the same archive read with other
    /// patterns (the patterns decide which entries are read, so which logs are unmarked
    /// and where a text is first seen). Refused as well for a mark set of a store.
    pub fn require_input(
        &self,
        summary: &InputSummary,
        archive_entries: Option<&[String]>,
    ) -> Result<(), L2dError> {
        let input = match &self.source {
            MarkedSource::Input(input) => input,
            MarkedSource::Store(store) => {
                return Err(L2dError::Refused {
                    reason: format!(
                        "the mark set `{}` was made on the store {}, not on an input; its \
                         logs are named by their ids there and cannot be applied to the \
                         input {}",
                        self.name,
                        store.name,
                        summary.source_path.display()
                    ),
                });
            }
        };
        let read_as = |entries: Option<&[String]>| match entries {
            None => "a file".to_string(),
            Some([]) => "an archive with every entry".to_string(),
            Some(patterns) => format!("an archive with the entry patterns {}", patterns.join(", ")),
        };
        if summary.content_sha256 == input.content_sha256
            && input.archive_entries.as_deref() != archive_entries
        {
            return Err(L2dError::Refused {
                reason: format!(
                    "the mark set `{}` was made on {} read as {}; it is read now as {}, so \
                     its positions may name other logs; read it as before, or mark it again",
                    self.name,
                    input.path,
                    read_as(input.archive_entries.as_deref()),
                    read_as(archive_entries)
                ),
            });
        }
        if summary.content_sha256 == input.content_sha256 {
            return Ok(());
        }
        Err(L2dError::Refused {
            reason: format!(
                "the mark set `{}` was made on the input {} with the content hash {}; the \
                 input {} has the content hash {}, so its positions may name other logs; \
                 mark that input again",
                self.name,
                input.path,
                input.content_sha256,
                summary.source_path.display(),
                summary.content_sha256
            ),
        })
    }

    /// Checks that `store` holds the logs the mark set was made on, by its content hash
    /// (taken now, within `budget`). [`L2dError::Refused`] naming both hashes when the
    /// store's logs changed, and for a mark set of an input.
    pub fn require_store(
        &self,
        store: &dyn MarkStore,
        budget: &mut MemoryBudget,
    ) -> Result<(), L2dError> {
        let marked = match &self.source {
            MarkedSource::Store(marked) => marked,
            MarkedSource::Input(input) => {
                return Err(L2dError::Refused {
                    reason: format!(
                        "the mark set `{}` was made on the input {}, not on a store; its \
                         logs are named by their positions there and cannot be applied to \
                         the store {}",
                        self.name,
                        input.path,
                        store.store_name()
                    ),
                });
            }
        };
        let now = store.content_sha256(budget)?;
        if now == marked.content_sha256 {
            return Ok(());
        }
        Err(L2dError::Refused {
            reason: format!(
                "the mark set `{}` was made on the store {} when its logs had the content \
                 hash {}; the store {} now has the content hash {}: its logs changed, so \
                 the marks may not cover them; mark the store again",
                self.name,
                marked.name,
                marked.content_sha256,
                store.store_name(),
                now
            ),
        })
    }

    /// The rows of `batch` (a logs frame of the input, or one batch of it) that are
    /// marked and not de-selected, in the batch's order. It does not check the input:
    /// call [`MarkSet::require_input`] first. For a mark set of a store, which names no
    /// position, no row is marked.
    pub fn marked_in(&self, batch: &LogsFrame) -> Result<LogsFrame, L2dError> {
        let failed = |error| frame_error("selecting the marked logs of a batch", &error);
        let frame = batch.frame();
        let positions = frame
            .column(LogsFrame::FIRST_POSITION)
            .and_then(Column::u64)
            .map_err(failed)?;
        let keep: Vec<bool> = positions
            .into_no_null_iter()
            .map(|position| {
                self.positions.binary_search(&position).is_ok()
                    && self.deselected.binary_search(&position).is_err()
            })
            .collect();
        let kept = frame
            .filter(&BooleanChunked::from_slice("marked".into(), &keep))
            .map_err(failed)?;
        LogsFrame::new(kept)
    }
}
