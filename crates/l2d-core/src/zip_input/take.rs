//! Each line into a batch: counted, noted when it is skipped, and observed and handed
//! to the batch when it is a text; an entry closed, a complete batch processed, the
//! last batch and the plan at the end of the read, and the frames of the rows on disk
//! handed out after it.

use crate::error::L2dError;
use crate::input::{PARSE_EXPANSION, PARSE_ROW_BYTES};
use crate::types::{Label, LogsFrame};

use super::{ArchivePosition, Judged, ZipBatches};

impl<'a> ZipBatches<'a> {
    /// Takes the `line`-th line of the entry at `index` as the validation pass of the
    /// lines adapter does: counts the record, notes it when it is skipped, and hands
    /// its text to the batch; the frame of the batch this completes, when it has new
    /// texts. `text` is the line when it is a text; `source_bytes` what it took in the
    /// entry.
    pub(super) fn take(
        &mut self,
        index: usize,
        line: u64,
        judged: Judged,
        text: &[u8],
        source_bytes: u64,
    ) -> Result<Option<LogsFrame>, L2dError> {
        let position = ArchivePosition {
            entry: index as u32,
            line,
        }
        .pack();
        self.input.records += 1;
        self.input.reports[index].records += 1;
        let source_bytes = match judged {
            Judged::TooLong(bytes) => {
                self.input.skip_record(
                    position,
                    format!(
                        "record of {bytes} bytes is longer than the maximum record length of {} \
                         bytes",
                        self.input.max_record_bytes
                    ),
                );
                0
            }
            Judged::Blank => {
                self.input.skip_record(position, "empty line");
                source_bytes
            }
            Judged::NotUtf8 => {
                self.input.skip_record(position, "line is not valid UTF-8");
                source_bytes
            }
            Judged::Text(digest) => {
                if let Some(observer) = self.observer.as_mut() {
                    let text = std::str::from_utf8(text).map_err(|_| L2dError::Runtime {
                        detail: "an accepted record of an archive is not valid UTF-8".into(),
                    })?;
                    observer(position, text)?;
                }
                self.accepted.record(position, digest, Label::Unknown);
                self.accepted.push_raw(text);
                // Polars removes one carriage return before the line feed. A text
                // that itself ends in one gets a second one to lose.
                self.accepted.push_raw(if text.ends_with(b"\r") {
                    b"\r\n"
                } else {
                    b"\n"
                });
                source_bytes
            }
        };
        let Some(batcher) = &mut self.batcher else {
            return Err(L2dError::Runtime {
                detail: "a line of the archive was read after the end of its batches".into(),
            });
        };
        // Reader buffers already reserve the next line, including its expansion.
        // Close before that bounded line can cross the batch's own allowance too;
        // otherwise counting both conservative reservations exceeds the limit.
        let complete = batcher
            .record_with_headroom(
                source_bytes,
                (self.input.max_record_bytes + 2).saturating_mul(PARSE_EXPANSION as u64)
                    + PARSE_ROW_BYTES,
            )
            .map_err(|error| self.input.explained(error, batcher.budget()))?;
        if complete {
            return self.process(false);
        }
        Ok(None)
    }

    /// Closes the entry being read and keeps its line buffer for the next one.
    pub(super) fn close(&mut self) {
        if let Some(entry) = self.current.take() {
            self.input.spare = entry.lines.buffer;
        }
    }

    /// Processes the batch that is complete; the frame of its new texts, if any.
    /// After the `last` batch no room is asked for a next one.
    fn process(&mut self, last: bool) -> Result<Option<LogsFrame>, L2dError> {
        let Some(batcher) = &mut self.batcher else {
            return Ok(None);
        };
        let accepted = std::mem::take(&mut self.accepted);
        let batch = if accepted.is_empty() {
            None
        } else {
            self.input
                .merge(accepted, batcher.budget(), batcher.smallest_batch_bytes())?
        };
        let held = if last {
            self.input.held_bytes()
        } else {
            self.input
                .require_held(batcher.budget(), batcher.smallest_batch_bytes())?
        };
        batcher
            .processed(held)
            .map_err(|error| self.input.explained(error, batcher.budget()))?;
        Ok(batch)
    }

    /// The last, partial batch, and the plan of the read. With rows on disk, their
    /// deduplication, and their first frame when the last batch has no new text.
    pub(super) fn end(&mut self) -> Result<Option<LogsFrame>, L2dError> {
        let Some(batcher) = &mut self.batcher else {
            return Ok(None);
        };
        let last = batcher
            .end()
            .map_err(|error| self.input.explained(error, batcher.budget()))?;
        let batch = if last { self.process(true)? } else { None };
        if let Some(batcher) = self.batcher.take() {
            let (plan, budget) = batcher.finish()?;
            self.input.plan = Some(plan);
            if self.input.frozen() {
                self.merge = self.input.deduplicate_on_disk(budget)?;
                self.budget = Some(budget);
            }
        }
        match batch {
            Some(batch) => Ok(Some(batch)),
            None => self.merged(),
        }
    }

    /// The next frame of the rows on disk; `None` when there are none, or no more.
    pub(super) fn merged(&mut self) -> Result<Option<LogsFrame>, L2dError> {
        match (&mut self.merge, &mut self.budget) {
            (Some(merge), Some(budget)) => self.input.merged_frame(merge, budget),
            _ => Ok(None),
        }
    }
}
