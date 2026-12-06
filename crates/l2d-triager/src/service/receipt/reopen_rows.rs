//! Reopening, after the entry names: the judgments, the tables of every set, the rows
//! and the trailer.

use l2d_core::zip_input::EntryReport;
use l2d_core::{MarkedInput, MarkedSource, MemoryBudget};
use serde_json::Value;

use super::super::allocate::Slot;
use super::super::membership::{State, States};
use super::super::ops::{self, Worker};
use super::super::tables::Scores;
use super::super::wire::{self, Fault};
use super::{
    Described, Job, MAX_JUDGED_LINE_BYTES, MAX_ROW_BYTES, PARSE_FACTOR, ReceiptReader,
    ReopenHeader, ReopenTask, RowFeed, Section, damaged,
};
use crate::scope::{RetainedPush, Scope, ScopeSettings, SourceKind};

/// What the rows of a receipt gave the sets reopened from them: the sets with their
/// judgments and tables, the relation of the retained originals and what the receipt
/// says of their source.
pub(super) struct RetainedRows {
    /// The sets as the header describes them, their judgments read and their tables
    /// filled.
    pub(super) sets: Vec<Described>,
    /// The entries of the retained originals, by entry index.
    pub(super) reports: Vec<EntryReport>,
    /// Whether the tables of the sets are in the work directory.
    pub(super) on_disk: bool,
    /// The slots of the saved work set, by their index in it; none for a candidate.
    pub(super) slots: Vec<(usize, Slot)>,
    /// The archive entries the source was opened with.
    pub(super) entry_patterns: Vec<String>,
    /// The SHA-256 of the source archive, as the receipt states it.
    pub(super) content_sha256: String,
    /// Whether the snapshot the set was saved from was complete.
    pub(super) complete: bool,
    /// The occurrences of the retained originals.
    pub(super) total_occurrences: u64,
    /// The relation of the retained originals.
    pub(super) scope: Scope,
    /// The content digest of the receipt, recomputed.
    pub(super) content_sha256_of: String,
}

impl ReopenHeader {
    /// Reads what follows the entry names through `reader` and closes it: the judgments
    /// into `sets`, the tables of every set and the rows into them and into the
    /// relation, and the trailer.
    pub(super) fn read_rows(
        &self,
        job: &mut Job<'_, '_, ReopenTask>,
        mut reader: ReceiptReader,
        mut sets: Vec<Described>,
        reports: Vec<EntryReport>,
    ) -> Result<RetainedRows, Fault> {
        self.read_judgments(job.worker.budget, &mut reader, &mut sets)?;
        let on_disk = self.make_tables(job.worker, &mut reader, &mut sets)?;
        let mut slots: Vec<(usize, Slot)> = Vec::with_capacity(self.slot_count);

        // The rows: the relation and the tables, one block at a time.
        let config = job.config();
        let settings = ScopeSettings {
            index: config.index,
            free_disk_bytes: config.free_disk_bytes,
            ..ScopeSettings::new(job.worker.fresh_dir("snapshot"))
        };
        let entry_patterns: Vec<String> = self.json()["source"]["entries"]
            .as_array()
            .map(|entries| {
                entries
                    .iter()
                    .filter_map(|entry| entry.as_str().map(str::to_string))
                    .collect()
            })
            .unwrap_or_default();
        let content_sha256 = self.json()["source"]["content_sha256"]
            .as_str()
            .unwrap_or_default()
            .to_string();
        let source = MarkedSource::Input(MarkedInput {
            path: format!("receipt:{}", job.task.receipt),
            content_sha256: content_sha256.clone(),
            archive_entries: Some(entry_patterns.clone()),
            interpretation: None,
        });
        let complete = self.json()["snapshot"]["completeness"]["complete"] == true;
        let line: Vec<u8> = Vec::with_capacity(MAX_ROW_BYTES + 2);
        reader.hold(job.worker.budget);
        let mut feed = RowFeed::new(
            self,
            &mut reader,
            &mut sets,
            &mut slots,
            line,
            job.worker.cancel,
        );
        let scope = Scope::from_retained(
            SourceKind::Archive,
            source,
            complete,
            &settings,
            job.worker.budget,
            &mut |push: RetainedPush<'_>| feed.feed(push),
        )?;
        let total_occurrences = feed.occurrences();
        let read_rows = feed.rows_read();
        // The row line is not needed past the rows.
        drop(feed);
        // The relation is the snapshot's to hold from here on.
        reader.keep(job.worker.budget, scope.held_bytes());
        // The trailer: every digest must be the one recomputed.
        let content_sha256_of = reader.finish(&job.task.receipt, read_rows)?;
        if scope.occurrences() != total_occurrences || scope.originals() != self.rows {
            return Err(damaged("the retained relation does not add up").into());
        }
        Ok(RetainedRows {
            sets,
            reports,
            on_disk,
            slots,
            entry_patterns,
            content_sha256,
            complete,
            total_occurrences,
            scope,
            content_sha256_of,
        })
    }

    /// The judgments of the issued-batch sets, into `sets`: what every judged record's
    /// explanation says, kept as text by record ID, asked for before it is read. A line
    /// is parsed into a value of at most sixteen times its bytes on its way.
    fn read_judgments(
        &self,
        budget: &mut MemoryBudget,
        reader: &mut ReceiptReader,
        sets: &mut [Described],
    ) -> Result<(), Fault> {
        let judged_share = self.judged_bytes
            + self.judged_total * std::mem::size_of::<(u64, Box<str>)>() as u64
            + if self.judged_total > 0 {
                (PARSE_FACTOR + 2) * MAX_JUDGED_LINE_BYTES as u64
            } else {
                0
            };
        reader.admit(
            budget,
            judged_share,
            "keeping the model judgments a receipt retained,",
        )?;
        let counted: u64 = sets
            .iter()
            .filter_map(|set| set.judged.as_ref())
            .map(|judged| judged.run["judged_records"].as_u64().unwrap_or(u64::MAX))
            .fold(0u64, u64::saturating_add);
        if counted != self.judged_total {
            return Err(damaged("the run blocks count other judgments than the preamble").into());
        }
        for set in sets.iter_mut() {
            if let Some(judged) = &mut set.judged {
                let count = judged.run["judged_records"].as_u64().unwrap_or(0);
                judged.records.reserve_exact(count as usize);
            }
        }
        let mut judged_line: Vec<u8> = Vec::new();
        let mut read_bytes = 0u64;
        for _ in 0..self.judged_total {
            if !reader.read_into(Section::Body, &mut judged_line, MAX_JUDGED_LINE_BYTES)? {
                return Err(damaged("it ends within its judgments").into());
            }
            #[derive(serde::Deserialize)]
            #[serde(deny_unknown_fields)]
            struct JudgedLine {
                judged: (usize, String, Value),
            }
            let JudgedLine {
                judged: (at, id, detail),
            } = serde_json::from_slice(&judged_line)
                .map_err(|_| damaged("a judgment line is malformed"))?;
            let position = wire::record_position(&id)
                .ok_or_else(|| damaged("a judgment has no record handle"))?;
            let detail_is_object = detail.is_object();
            let detail = detail.to_string().into_boxed_str();
            read_bytes += detail.len() as u64;
            let records = &mut sets
                .get_mut(at)
                .and_then(|set| set.judged.as_mut())
                .ok_or_else(|| damaged("a judgment names no issued-batch set"))?
                .records;
            if records.last().is_some_and(|(last, _)| *last >= position)
                || records.len() == records.capacity()
                || read_bytes > self.judged_bytes
            {
                return Err(damaged("the judgments are not in order or not as counted").into());
            }
            // The detail is an object, which an evidence read adds the run to.
            if !detail_is_object {
                return Err(damaged("a judgment line is malformed").into());
            }
            records.push((position, detail));
        }
        Ok(())
    }

    /// The tables of every set, in memory when the budget admits them all and in the
    /// work directory otherwise, with a block of each to fill. Returns whether they are
    /// on disk.
    fn make_tables(
        &self,
        worker: &mut Worker<'_>,
        reader: &mut ReceiptReader,
        sets: &mut [Described],
    ) -> Result<bool, Fault> {
        let rows = self.rows;
        let in_memory = self.set_count as u64 * States::bytes_for(rows)
            + self.valued as u64 * Scores::bytes_for(rows);
        let blocks = self.set_count as u64 * States::BLOCK_BYTES as u64
            + self.valued as u64 * Scores::BLOCK_BYTES as u64
            + MAX_ROW_BYTES as u64 * 2
            + (self.slot_count * std::mem::size_of::<(usize, Slot)>()) as u64;
        reader.admit(
            worker.budget,
            blocks,
            "reopening a receipt: a block of every retained set and the slots of its work set,",
        )?;
        let on_disk = ops::tables_on_disk(worker, in_memory);
        if !on_disk {
            reader.keep(worker.budget, in_memory);
        }
        for set in sets.iter_mut() {
            let (states, scores) = if on_disk {
                let dir = ops::set_dir(
                    worker,
                    States::bytes_for(rows)
                        + if set.values.is_some() {
                            Scores::bytes_for(rows)
                        } else {
                            0
                        },
                    "placing the tables of a reopened set on disk",
                )?;
                (
                    States::on_disk(&dir, rows)?,
                    match set.values {
                        Some(_) => Some(Scores::on_disk(&dir, rows)?),
                        None => None,
                    },
                )
            } else {
                (
                    States::in_memory(rows, State::Out),
                    set.values.map(|_| Scores::in_memory(rows)),
                )
            };
            set.states = Some(states);
            set.scores = scores;
            set.code_block = vec![0u8; States::BLOCK_BYTES];
            if set.values.is_some() {
                set.value_block = vec![0u8; Scores::BLOCK_BYTES];
            }
        }
        Ok(on_disk)
    }
}
