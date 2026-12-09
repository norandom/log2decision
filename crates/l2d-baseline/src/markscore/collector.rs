//! Collecting the fitted logs as the reader hands them out: the methods of `Collector`
//! (the struct is in the parent), which give each log its label or leave it out, and
//! the room it keeps for the copies of the batches to come (`Room`).

use l2d_core::input::{PARSE_EXPANSION, PARSE_ROW_BYTES};
use l2d_core::memory::exact;
use l2d_core::{L2dError, Label, LogRecord};

use crate::redact::{LogSink, LogView, MarkSide};
use crate::scorer::text_hash;

use super::{
    BatchRoom, Collector, GroupKeyRule, OPERATION, ROW_BYTES, RedactionInput, STORE_TEXT_FACTOR,
    archive_host,
};

fn opposite(label: Label) -> Label {
    match label {
        Label::Bad => Label::Good,
        Label::Good => Label::Bad,
        Label::Unknown => Label::Unknown,
    }
}

impl Collector<'_> {
    /// For an archive, what the reader was told the fit holds when it sized the batch
    /// being read: the figure given after batch `j - 2` for batch `j`, the first figure
    /// for batches 1 and 2.
    fn reserved(&self) -> Option<u64> {
        if !self.archive || self.besides.is_empty() {
            return None;
        }
        let batch = self.besides.len();
        Some(self.besides[batch.max(2) - 2])
    }

    fn group_key(&self, view: &LogView<'_>) -> Option<String> {
        match self.rule {
            GroupKeyRule::InputGroup => view.group.map(str::to_string),
            GroupKeyRule::ArchiveHost => view.entry.and_then(archive_host).map(str::to_string),
            GroupKeyRule::Pattern { .. } => {
                let regex = self.pattern?;
                let captures = regex.captures(view.text)?;
                captures
                    .get(1)
                    .or_else(|| captures.get(0))
                    .map(|found| found.as_str().to_string())
            }
            GroupKeyRule::None => None,
        }
    }
}

impl LogSink for Collector<'_> {
    fn log(&mut self, view: &LogView<'_>) -> Result<(), L2dError> {
        self.counts.read += 1;
        let primary = MarkSide::of(self.marks, view)?;
        let second = self
            .other
            .map(|other| MarkSide::of(other, view))
            .transpose()?;
        if primary == MarkSide::Marked {
            self.marked_seen += 1;
        }
        if second == Some(MarkSide::Marked) {
            self.other_seen += 1;
        }
        let label = if primary == MarkSide::Deselected || second == Some(MarkSide::Deselected) {
            self.counts.deselected += 1;
            return Ok(());
        } else if primary == MarkSide::Marked && second == Some(MarkSide::Marked) {
            self.counts.conflicting += 1;
            return Ok(());
        } else if primary == MarkSide::Marked {
            self.marks.label()
        } else if second.is_none() || second == Some(MarkSide::Marked) {
            opposite(self.marks.label())
        } else {
            self.counts.not_marked += 1;
            return Ok(());
        };
        let marked = label == self.marks.label();

        if let Some(by_text) = &mut self.by_text {
            // A stored text met before: one row; left out when its logs disagree.
            if let Some(&row) = by_text.get(&text_hash(view.text)) {
                let record = &mut self.rows[row];
                record.occurrences = record.occurrences.saturating_add(view.occurrences);
                if record.label != label && record.label != Label::Unknown {
                    if record.label == self.marks.label() {
                        self.counts.marked -= 1;
                    } else {
                        self.counts.other -= 1;
                    }
                    self.counts.conflicting += 2;
                    record.label = Label::Unknown;
                } else if record.label == Label::Unknown {
                    self.counts.conflicting += 1;
                }
                return Ok(());
            }
            by_text.insert(text_hash(view.text), self.rows.len());
        }
        if marked {
            self.counts.marked += 1;
        } else {
            self.counts.other += 1;
        }
        let group = self.group_key(view);
        self.rows_bytes += view.text.len() as u64
            + group.as_ref().map_or(0, |group| group.len() as u64)
            + ROW_BYTES
            + if self.by_text.is_some() { 48 } else { 0 };
        if let Some(reserved) = self.reserved()
            && self.fixed + self.rows_bytes > reserved
        {
            return Err(L2dError::Refused {
                reason: format!(
                    "{OPERATION} `{}` holds {} after taking {} logs of batch {} of the archive, \
                     more than the {} it held beside the archive when the reader sized that \
                     batch; the room it kept for the copies of a batch was too small; nothing \
                     was fitted",
                    self.marks.name(),
                    exact(self.fixed + self.rows_bytes),
                    self.batch_rows + 1,
                    self.besides.len(),
                    exact(reserved)
                ),
            });
        }
        self.batch_rows += 1;
        if let Some(room) = self.room
            && self.fixed + self.rows_bytes > room
        {
            return Err(L2dError::Refused {
                reason: format!(
                    "{OPERATION} `{}` holds {} for the {} logs it has taken so far and {} \
                     for the mark sets, the rules and a group-key pattern, but the memory \
                     limit leaves {} beside the logs frame of the input; nothing was fitted",
                    self.marks.name(),
                    exact(self.rows_bytes),
                    self.rows.len() + 1,
                    exact(self.fixed),
                    exact(room)
                ),
            });
        }
        self.rows.push(LogRecord {
            text: view.text.to_string(),
            label,
            group,
            first_position: view
                .position
                .or_else(|| view.seq.map(|seq| seq as u64))
                .unwrap_or(0),
            occurrences: view.occurrences,
        });
        Ok(())
    }

    /// The mark sets, rules and pattern, the copies so far, and room for the copies the
    /// next batch can bring: the larger of the most one batch brought and the share of
    /// what is left that a batch cut to the rest can bring ([`copy_share`]). It is asked
    /// before the first batch too, so the first batch is planned with that room.
    // A flaw of the code before the split, kept as it is: the link `copy_share` above
    // names no item, so rustdoc reports it as unresolved, here as it did before.
    fn beside(&mut self) -> u64 {
        if let Some(reserved) = self.reserved() {
            self.batches.push(BatchRoom {
                batch: self.besides.len() as u64,
                rows: self.batch_rows,
                reserved,
                held_after: self.fixed + self.rows_bytes,
            });
        }
        self.batch_rows = 0;
        let held = self.fixed + self.rows_bytes;
        let beside = held
            + self
                .room_rule
                .room(self.base, held, self.besides.last().copied());
        if !self.archive {
            return beside;
        }
        // What the reader was told never shrinks, so a batch sized later than the rule
        // below assumes (after a batch without new texts) has no more room.
        let beside = beside.max(self.besides.last().copied().unwrap_or(0));
        self.besides.push(beside);
        beside
    }

    fn archive_opened(&mut self, longest_entry_path: u64, max_record_bytes: u64) {
        if let Room::Archive {
            group_per_row,
            record_bytes,
            host,
            ..
        } = &mut self.room_rule
        {
            // A host is a part of an entry path.
            if *host {
                *group_per_row = longest_entry_path;
            }
            *record_bytes = max_record_bytes;
        }
    }

    fn per_row(&self) -> u64 {
        self.per_row
    }
}

/// How the collector keeps room for its copies of the batches to come (review rounds 1
/// and 2 of task 1.23). Notation: `base` is what the budget left when the fit began,
/// `H` what the collector holds now (mark sets, rules, pattern and copies), `B_k` the
/// figure it gives the reader after batch `k` (`B_0` before the first), `c` the most
/// copies one batch can bring per byte of the room it was sized in. A batch sized in
/// `room` bytes holds at most `room / PARSE_EXPANSION` bytes of text and
/// `room / PARSE_ROW_BYTES` rows (`ZipInput`'s batch rule, and the rule of its frames
/// from disk), plus the one record that crosses the limit; a store's at most `room / 2`
/// bytes of text. A copy takes its text, a group key as long as the text at most when
/// it comes from a pattern (`text_copies` 2, else 1) or as long as the longest entry
/// path at most when it is an archive host (`group_per_row`), and [`ROW_BYTES`].
#[derive(Debug, Clone, Copy)]
pub(super) enum Room {
    /// A file is not read in batches; its copies are checked against what the limit
    /// leaves beside its frame.
    File,
    /// A store cuts every batch with the figure given after the batch before
    /// (`MarkStore::text_batches`) and is asked the per-row part as `per_row`:
    /// `c = text_copies / 2`, and keeping `R = c / (1 + c) x (base - H)` leaves the next
    /// batch at most `base - H - R`, whose copies take at most `c x (base - H - R) = R`.
    Store { text_copies: f64 },
    /// An archive sizes batch `j` with `B_(j-2)` (`B_0` for batches 1 and 2):
    /// `ZipBatches::hold_beside` reaches the budget when the next batch completes, not
    /// before it is sized. So when batch `k + 2` is copied the collector holds
    /// `H_k + copies(k+1) + copies(k+2)`, and the reader sized batch `k + 2` with `B_k`.
    /// That is within the limit when `R_k = B_k - H_k` covers both batches:
    ///
    /// - batch `k + 1` was sized with `B_(k-1)` (with `B_0` for `k = 0`), so
    ///   `copies(k+1) <= c x (base - B_(k-1)) + one record`;
    /// - batch `k + 2` is sized with `B_k = H_k + R_k`, so
    ///   `copies(k+2) <= c x (base - H_k - R_k) + one record`.
    ///
    /// For `k = 0` both are sized with `B_0`: `R_0 = 2c / (1 + 2c) x (base - H_0)`. For
    /// `k >= 1`: `R_k = c x ((base - B_(k-1)) + (base - H_k)) / (1 + c)`. Each adds two
    /// records' copies (`text_copies x record_bytes + ROW_BYTES + group_per_row`), and
    /// `B_k` never goes below `B_(k-1)` (a batch sized later, after one without new
    /// texts, then has no more room than assumed). The collector checks every batch
    /// against the figure it was sized with and refuses with the figures otherwise
    /// ([`BatchRoom`]).
    Archive {
        text_copies: f64,
        host: bool,
        group_per_row: u64,
        record_bytes: u64,
    },
}

impl Room {
    pub(super) fn of(input: &RedactionInput<'_>, rule: &GroupKeyRule) -> Self {
        let text_copies = if matches!(rule, GroupKeyRule::Pattern { .. }) {
            2.0
        } else {
            1.0
        };
        match input {
            RedactionInput::File { .. } => Room::File,
            RedactionInput::Store(_) => Room::Store { text_copies },
            RedactionInput::Archive { settings, .. } => Room::Archive {
                text_copies,
                host: matches!(rule, GroupKeyRule::ArchiveHost),
                group_per_row: 0,
                record_bytes: settings.max_record_bytes,
            },
        }
    }

    /// The room to keep beside what is held (`held`), with `previous` the figure given
    /// after the batch before (`None` before the first batch).
    fn room(&self, base: u64, held: u64, previous: Option<u64>) -> u64 {
        let free = base.saturating_sub(held) as f64;
        match *self {
            Room::File => 0,
            Room::Store { text_copies } => {
                let c = text_copies / STORE_TEXT_FACTOR;
                (c / (1.0 + c) * free).ceil() as u64
            }
            Room::Archive {
                text_copies,
                group_per_row,
                record_bytes,
                ..
            } => {
                let per_row = (ROW_BYTES + group_per_row) as f64;
                let c = text_copies / PARSE_EXPANSION + per_row / PARSE_ROW_BYTES as f64;
                let record = text_copies * record_bytes as f64 + per_row;
                let room = match previous {
                    None => 2.0 * c / (1.0 + 2.0 * c) * free,
                    Some(previous) => {
                        let sized = base.saturating_sub(previous) as f64;
                        c * (sized + free) / (1.0 + c)
                    }
                };
                (room + 2.0 * record).ceil() as u64
            }
        }
    }
}
