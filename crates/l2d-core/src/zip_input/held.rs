//! What the archive holds and how a read stays within the memory budget: freezing the
//! set when it no longer fits, with the free-disk check of the freeze, and what
//! deduplication on disk holds; the batch plan and the summary at the end of the read;
//! what the readers of the entries take, how many entries are read at once, and
//! starting the reader threads; the growth of the set, the rows the next batch can
//! have, the check of what is held before a batch, and the refusals that name what is
//! held.

use std::path::Path;

use crate::error::L2dError;
use crate::input::{PARSE_BATCH_BYTES, PARSE_ROW_BYTES};
use crate::memory::{BatchPlan, MemoryBudget, PROCESS_BASELINE_BYTES, exact};
use crate::parts::{WorkDir, free_disk_bytes, require_free_in};
use crate::types::InputSummary;
use crate::zip_spill::{SPILL_HELD, Spill};

use super::parallel::reader_bytes;
use super::{
    ArchiveSummary, DEFAULT_ENTRIES_AT_ONCE, FreezeDisk, RECORD_FACTOR, Readers, STREAM_BYTES,
    ZipInput, table_bytes,
};

// Named by intra-doc links only.
#[cfg(doc)]
use super::EntrySkip;

impl ZipInput {
    /// Whether the set in memory takes no new text any more.
    pub(super) fn frozen(&self) -> bool {
        self.spill.as_ref().is_some_and(Spill::frozen)
    }

    /// Whether the read can go on on disk when the set no longer fits: a directory was
    /// named, or will be made, and the set is not frozen yet.
    pub(super) fn can_freeze(&self) -> bool {
        match &self.spill {
            Some(spill) => !spill.frozen(),
            None => self.pending.is_some(),
        }
    }

    /// The most texts the set may take before the read goes on on disk.
    pub(super) fn max_set_texts(&self) -> Option<u64> {
        match (&self.spill, &self.pending) {
            (Some(spill), _) => spill.max_set_texts,
            (None, Some((_, most))) => *most,
            (None, None) => None,
        }
    }

    /// Freezes the set in memory, when a directory for deduplication on disk was
    /// named or is to be made: the directory is made now when it is to be made, with
    /// buffers that fit `room` where they can, and the free-disk check is taken now,
    /// before any row goes to disk.
    pub(super) fn freeze(&mut self, room: u64) -> Result<(), L2dError> {
        if !self.can_freeze() {
            return Ok(());
        }
        if self.spill.is_none()
            && let Some((work_dir, most)) = self.pending.take()
        {
            let work = WorkDir::create(&work_dir)?;
            if let Err(error) = self.check_disk(work.path()) {
                work.remove_created();
                return Err(error);
            }
            self.spill = Some(Spill::create_in(work, most, room)?);
        } else if let Some(spill) = &self.spill {
            let shown = spill.dir().parent().unwrap_or(spill.dir()).to_path_buf();
            self.check_disk(&shown)?;
        }
        if let Some(spill) = &mut self.spill {
            spill.freeze(self.counts.len() as u64);
        }
        Ok(())
    }

    /// The free-disk check of the freeze, when one was asked for: the volume of `dir`.
    fn check_disk(&mut self, dir: &Path) -> Result<(), L2dError> {
        let Some(check) = &self.disk_check else {
            return Ok(());
        };
        let dedup = self.selected_bytes().dedup_disk_bytes();
        let mut needed: Vec<(&str, u64)> = check
            .beside
            .iter()
            .map(|(what, bytes)| (what.as_str(), *bytes))
            .collect();
        needed.push(("deduplication on disk", dedup));
        let free = match check.free_bytes {
            Some(free) => free,
            None => free_disk_bytes(dir)?,
        };
        let progress = format!(
            "the deduplication set of {} distinct texts no longer fits the memory limit, and the \
             read was to go on on disk; stopped after {} records of {} entries",
            self.counts.len(),
            self.records,
            self.next_entry,
        );
        require_free_in(dir, free, &needed, &progress)?;
        let estimated = needed
            .iter()
            .fold(0u64, |sum, (_, bytes)| sum.saturating_add(*bytes));
        self.freeze_disk = Some(FreezeDisk {
            directory: dir.to_path_buf(),
            free_bytes: free,
            estimated_bytes: estimated,
        });
        Ok(())
    }

    pub(super) fn spill_held(&self) -> u64 {
        self.spill.as_ref().map_or(0, Spill::held)
    }

    /// The batch plan of the read, once [`ZipInput::batches`] has been iterated to its
    /// end: what was observed and chosen, and how the batch size moved.
    pub fn batch_plan(&self) -> Option<&BatchPlan> {
        self.plan.as_ref()
    }

    /// The summary of what was read and the report of every entry.
    ///
    /// Before the batches are at their end this is the summary of the records read so
    /// far, and the entries not read to their end are [`EntrySkip::NotReached`].
    pub fn finish(self) -> ArchiveSummary {
        ArchiveSummary {
            input: InputSummary {
                source_path: self.path,
                records: self.records,
                distinct_texts: self.counts.len() as u64
                    + self.spill.as_ref().map_or(0, Spill::spilled_distinct),
                content_sha256: self.content_sha256,
                skipped: self.skipped,
                label_conflicts: 0,
            },
            entries: self.reports,
        }
    }

    /// What the readers of the entries take: of one entry read here, or of
    /// [`ZipInput::entries_at_once`] entries read by reader threads.
    pub(super) fn readers_held(&self) -> u64 {
        self.readers_held_at(self.at_once)
    }

    /// What the readers of `count` entries read at once take. One entry is read on the
    /// calling thread: the readers of the entry, the line buffer and one record in the
    /// batch beyond what the batch was sized for, and the fixed cost of a row. More are
    /// read by as many threads, each of which holds [`reader_bytes`]; the calling
    /// thread then holds no line buffer, and the list of the entries to be opened (4
    /// bytes each) is shared.
    fn readers_held_at(&self, count: usize) -> u64 {
        let record = self.max_record_bytes;
        if count <= 1 {
            return STREAM_BYTES + RECORD_FACTOR * record + PARSE_ROW_BYTES;
        }
        count as u64 * reader_bytes(record)
            + (RECORD_FACTOR - 2) * record
            + PARSE_ROW_BYTES
            + 4 * self.opened_entries
    }

    /// Decides how many entries are read at once, for `opened` entries to be opened
    /// under `budget`: the analyst's number, or [`DEFAULT_ENTRIES_AT_ONCE`] when their
    /// readers take at most an eighth of what the limit leaves and 1 otherwise; never
    /// more than `opened`, and at least 1.
    pub(super) fn choose_at_once(&mut self, opened: u64, budget: &MemoryBudget) {
        self.opened_entries = opened;
        let wanted = match self.wanted_at_once {
            Some(count) => count,
            None if self.readers_held_at(DEFAULT_ENTRIES_AT_ONCE) <= budget.usable_bytes() / 8 => {
                DEFAULT_ENTRIES_AT_ONCE
            }
            None => 1,
        };
        self.at_once = wanted
            .min(usize::try_from(opened).unwrap_or(usize::MAX))
            .max(1);
    }

    /// Starts the reader threads over the entries still to be opened.
    pub(super) fn start_readers(&self) -> Result<Readers, L2dError> {
        let mut opened = Vec::with_capacity(self.opened_entries as usize);
        for index in self.next_entry..self.directory.len() {
            if self
                .selected(&self.directory[index], &self.reports[index].path)
                .is_ok()
            {
                opened.push(index as u32);
            }
        }
        Readers::start(
            &self.file,
            self.file_bytes,
            &self.directory,
            opened,
            self.max_record_bytes,
            self.at_once,
        )
        .map_err(|error| L2dError::Runtime {
            detail: format!(
                "the readers of {} entries of {} could not be started: {error}",
                self.at_once,
                self.path.display()
            ),
        })
    }

    /// The table the set must grow to before it can take `rows` more texts, in bytes;
    /// 0 when they fit as it is.
    pub(super) fn growth_bytes(&self, rows: u64) -> u64 {
        if self.frozen() {
            return 0;
        }
        let wanted = self.counts.len() as u64 + rows;
        if wanted <= self.counts.capacity() as u64 {
            return 0;
        }
        table_bytes(wanted.max(self.counts.capacity() as u64 + 1) as usize)
    }

    /// The most rows the next batch can have within `budget`: the largest batch, or
    /// what the memory left can hold at the fixed cost of a row when that is less.
    fn next_rows(&self, budget: &MemoryBudget) -> u64 {
        let left = budget
            .usable_bytes()
            .saturating_sub(self.held_bytes() + PARSE_BATCH_BYTES);
        budget.max_batch_rows().min(left / PARSE_ROW_BYTES)
    }

    /// What is held with the room for the set's growth by a batch of `rows` rows.
    fn held_with_growth(&self, rows: u64) -> u64 {
        self.held_bytes() + self.growth_bytes(rows)
    }

    /// Checks that what is held, with the room for the set's growth by the next batch,
    /// leaves the fixed memory of a batch, and returns it.
    ///
    /// [`L2dError::Refused`] otherwise, with the memory needed and available
    /// (requirement 13.12).
    pub(super) fn require_held(
        &mut self,
        budget: &MemoryBudget,
        smallest: u64,
    ) -> Result<u64, L2dError> {
        let rows = self.next_rows(budget);
        let mut held = self.held_with_growth(rows);
        if held + PARSE_BATCH_BYTES + smallest > budget.usable_bytes()
            && self.growth_bytes(rows) > 0
        {
            // The set cannot grow for the next batch and leave room for the smallest
            // batch (`smallest` bytes): with a directory for it, the deduplication
            // goes on on disk and the set stays as it is. A directory to be made is
            // made now, between batches, and its buffers are held from now on: what
            // is left beside the smallest batch is the room for them.
            let room = budget
                .usable_bytes()
                .saturating_sub(self.held_bytes() + PARSE_BATCH_BYTES + smallest);
            self.freeze(room)?;
            budget.note_spill();
            held = self.held_with_growth(rows);
        }
        let needed = held + PARSE_BATCH_BYTES;
        if needed <= budget.usable_bytes() {
            self.reserved_held = held;
            return Ok(held);
        }
        Err(L2dError::Refused {
            reason: format!(
                "reading the archive needs {} before its next record: {}, and the fixed \
                 memory of a batch {}; but the memory limit of {} leaves {} beside the {} \
                 kept for the tool itself; stopped after {} records of {} entries",
                exact(needed),
                self.held_parts(rows),
                exact(PARSE_BATCH_BYTES),
                exact(budget.limit_bytes()),
                exact(budget.usable_bytes()),
                exact(PROCESS_BASELINE_BYTES),
                self.records,
                self.next_entry,
            ),
        })
    }

    /// What is held, part by part, for a refusal.
    pub(super) fn held_parts(&self, rows: u64) -> String {
        format!(
            "the deduplication set of {} distinct texts {} (and {} for its next growth), {} \
             skipped records and damaged entries {}, the directory of {} entries {}, {}",
            self.counts.len(),
            exact(table_bytes(self.counts.capacity())),
            exact(self.growth_bytes(rows)),
            self.skipped.len(),
            exact(self.skipped_held),
            self.directory.len(),
            exact(self.directory_held),
            match self.at_once {
                1 => format!(
                    "the readers of one entry with a record of the maximum record length of {} \
                     bytes {}",
                    self.max_record_bytes,
                    exact(self.readers_held()),
                ),
                count => format!(
                    "the readers of {count} entries read at once, each with a record of the \
                     maximum record length of {} bytes, {} (fewer entries at once take less)",
                    self.max_record_bytes,
                    exact(self.readers_held()),
                ),
            },
        ) + &match &self.spill {
            Some(spill) if spill.held() == SPILL_HELD => format!(
                ", the buffers of deduplication on disk and of its occurrence counts {}",
                exact(SPILL_HELD)
            ),
            Some(spill) => format!(
                ", the buffers of deduplication on disk {}",
                exact(spill.held())
            ),
            None => String::new(),
        } + &match self.beside {
            0 => String::new(),
            beside => format!(", held beside the archive {}", exact(beside)),
        }
    }

    /// A refusal of the batcher, with what the archive holds added to it.
    pub(super) fn explained(&self, error: L2dError, budget: &MemoryBudget) -> L2dError {
        let rows = self.next_rows(budget);
        match error {
            L2dError::Refused { reason } => L2dError::Refused {
                reason: format!(
                    "{reason}; held for the archive: {}; {} records of {} entries were read",
                    self.held_parts(rows),
                    self.records,
                    self.next_entry
                ),
            },
            other => other,
        }
    }
}
