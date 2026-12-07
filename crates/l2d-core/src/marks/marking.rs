//! Marking: a mark set of reviewed selection members, and marking the logs of a file
//! the caller has read, of an archive read batch by batch, and of a store, within the
//! memory budget, with the refusal of an archive's read while positions are held.

use std::path::Path;

use polars::prelude::Column;

use crate::error::L2dError;
use crate::input::{PARSE_BATCH_BYTES, frame_error};
use crate::mark_ids::{Builder as IdBuilder, Ids, WORK_BYTES as ID_WORK_BYTES};
use crate::memory::{MemoryBudget, PROCESS_BASELINE_BYTES, exact};
use crate::types::{InputSummary, Label, LogsFrame};
use crate::zip_input::{ArchiveSummary, ZipBatches, ZipInput, ZipInputSettings};

use super::matcher::{Collected, Matcher, positions_refused, query_refused};
use super::{
    InputInterpretation, MARKED_ID_BYTES, MarkQuery, MarkSet, MarkStore, MarkedInput, MarkedSource,
    MarkedStore, check_label, check_name,
};

// Named by intra-doc links only.
#[cfg(doc)]
use super::MAX_NAME_BYTES;

impl MarkSet {
    pub(crate) fn from_reviewed_selection(
        name: &str,
        label: Label,
        query: MarkQuery,
        source: MarkedSource,
        positions: Vec<u64>,
        ids: Vec<String>,
    ) -> Result<Self, L2dError> {
        check_name(name)?;
        check_label(label)?;
        Ok(Self {
            name: name.into(),
            label,
            query,
            source,
            positions,
            ids: Ids::Memory(ids),
            deselected: Vec::new(),
            deselected_ids: Ids::default(),
            redactions: Vec::new(),
        })
    }

    /// Marks the logs of a file the caller has read (`logs` and `summary` from an input
    /// adapter) by `query`, as the mark set `name` with `label`.
    ///
    /// The frame is the caller's and counted as held in `budget`; marking holds the
    /// query and the marked positions on top and is refused, with the figures, when they
    /// do not fit what `budget` leaves ([`L2dError::Refused`]).
    ///
    /// [`L2dError::InvalidInput`]: a name that is not 1 to [`MAX_NAME_BYTES`] letters,
    /// digits, `.`, `_` or `-` (not starting with a dot), a label other than bad or
    /// good, an empty phrase or pattern, a pattern that does not compile, no positions,
    /// or positions that name no log of the input.
    pub fn mark(
        name: &str,
        label: Label,
        query: MarkQuery,
        logs: &LogsFrame,
        summary: &InputSummary,
        budget: &MemoryBudget,
    ) -> Result<Self, L2dError> {
        check_name(name)?;
        check_label(label)?;
        let interpretation = InputInterpretation::file(logs, budget)?;
        let fixed = Matcher::check(&query)?;
        let left = budget.left_bytes();
        if fixed > left {
            return Err(query_refused(name, fixed, left, budget));
        }
        let mut matcher = Matcher::new(&query)?;
        let mut collected = Collected::new(left - fixed);
        collected
            .take(&mut matcher, logs)?
            .map_err(|needed| positions_refused(name, &collected, needed, fixed, left, budget))?;
        matcher.require_all_found()?;
        drop(matcher);
        let positions = collected.into_sorted().map_err(|(collected, needed)| {
            positions_refused(name, &collected, needed, fixed, left, budget)
        })?;
        Ok(Self::of_positions(
            name,
            label,
            query,
            MarkedInput {
                path: MarkedInput::source_location(&summary.source_path)?,
                content_sha256: summary.content_sha256.clone(),
                archive_entries: None,
                interpretation: Some(interpretation),
            },
            positions,
        ))
    }

    /// Marks the logs of the archive at `path` by `query`, reading it in batches within
    /// `budget` with `settings`, as the mark set `name` with `label`. Returns the mark
    /// set and the archive's summary (with its entry reports, damaged entries among
    /// them, for the caller to report).
    ///
    /// The archive is never held as a whole: each batch is marked and let go. The
    /// deduplication of the archive stays in memory (no work directory is used); an
    /// archive whose distinct texts do not fit is refused as its read is
    /// (requirement 13.12). Errors as [`MarkSet::mark`] and as [`ZipInput::open`] and
    /// [`ZipInput::batches`]; a refusal of the read while positions are held says so.
    pub fn mark_archive(
        name: &str,
        label: Label,
        query: MarkQuery,
        path: &Path,
        settings: &ZipInputSettings,
        budget: &mut MemoryBudget,
    ) -> Result<(Self, ArchiveSummary), L2dError> {
        check_name(name)?;
        check_label(label)?;
        let fixed = Matcher::check(&query)?;
        let left = budget.left_bytes();
        if fixed > left {
            return Err(query_refused(name, fixed, left, budget));
        }
        // The archive is opened (its directory read and counted) and the query's share
        // put beside it before the query is built: a regular expression is compiled
        // only when it fits with the directory and the fixed memory of a batch.
        let max_rows = budget.max_batch_rows();
        let mut input = ZipInput::open(path, settings, budget)?;
        let mut collected = Collected::new(0);
        let mut beside = fixed + collected.reserve_for(max_rows);
        input.hold_beside(beside);
        let needed = input.held_bytes() + PARSE_BATCH_BYTES;
        if needed > budget.usable_bytes() {
            return Err(L2dError::Refused {
                reason: format!(
                    "marking `{name}` needs {} before it builds its query: {} for the query, \
                     {} for the positions of a first batch, {} that the archive holds once its \
                     directory is read, and {} for the fixed memory of a batch; but the memory \
                     limit of {} leaves {} beside the {} kept for the tool itself; nothing was \
                     marked",
                    exact(needed),
                    exact(fixed),
                    exact(beside - fixed),
                    exact(input.held_bytes() - beside),
                    exact(PARSE_BATCH_BYTES),
                    exact(budget.limit_bytes()),
                    exact(budget.usable_bytes()),
                    exact(PROCESS_BASELINE_BYTES)
                ),
            });
        }
        let mut matcher = Matcher::new(&query)?;
        {
            let mut batches: ZipBatches<'_> = input.batches(budget);
            while let Some(batch) = batches.next() {
                let batch = batch.map_err(|error| read_refused(error, name, &collected, beside))?;
                collected
                    .take(&mut matcher, &batch)?
                    .map_err(|needed| L2dError::Refused {
                        reason: format!(
                            "marking `{name}` took more marked positions from one batch of \
                             the archive than it had kept room for: {} needed, {} kept; \
                             nothing was saved",
                            exact(needed),
                            exact(collected.room)
                        ),
                    })?;
                drop(batch);
                beside = fixed + collected.reserve_for(max_rows);
                batches.hold_beside(beside);
            }
        }
        matcher.require_all_found()?;
        // The positions are copied into one sorted list while the archive is still
        // held: what the archive holds besides them stays counted.
        let archive_held = input.held_bytes().saturating_sub(beside);
        let usable = budget.usable_bytes();
        collected.room = usable.saturating_sub(archive_held + fixed);
        let positions = collected.into_sorted().map_err(|(collected, needed)| {
            positions_refused(
                name,
                &collected,
                needed,
                fixed,
                usable.saturating_sub(archive_held),
                budget,
            )
        })?;
        drop(matcher);
        let summary = input.finish();
        let set = Self::of_positions(
            name,
            label,
            query,
            MarkedInput {
                path: MarkedInput::source_location(path)?,
                content_sha256: summary.input.content_sha256.clone(),
                archive_entries: Some(settings.entries.clone()),
                interpretation: Some(InputInterpretation::archive(settings)),
            },
            positions,
        );
        Ok((set, summary))
    }

    /// Marks the logs of `store` by `query` (a phrase through its text index, a regular
    /// expression over its logs read in batches), as the mark set `name` with `label`.
    /// The logs are named by their ids, and the store's content hash is taken first.
    ///
    /// Errors as [`MarkSet::mark`]; positions are [`L2dError::InvalidInput`] here (they
    /// name the logs of an input). What the store refuses for memory, it refuses with
    /// the figures; the budget holds afterwards what it held before.
    pub fn mark_store(
        name: &str,
        label: Label,
        query: MarkQuery,
        store: &dyn MarkStore,
        budget: &mut MemoryBudget,
    ) -> Result<Self, L2dError> {
        check_name(name)?;
        check_label(label)?;
        if let MarkQuery::Positions { .. } = query {
            return Err(L2dError::InvalidInput {
                detail: format!(
                    "the logs of the store {} are marked by a phrase or a regular expression; \
                     positions name the logs of an input",
                    store.store_name()
                ),
            });
        }
        let fixed = Matcher::check(&query)?;
        let left = budget.left_bytes();
        if fixed > left {
            return Err(query_refused(name, fixed, left, budget));
        }
        let content_sha256 = store.content_sha256(budget)?;
        let held = budget.held_bytes();
        budget.hold(held + fixed);
        let marked = Self::store_ids(name, &query, store, budget);
        budget.hold(held);
        let ids = marked?;
        if ids.spilled() {
            budget.note_spill();
        }
        // The hash and the marks are read in two transactions: the hash is taken again,
        // with the ids held, and a store whose logs changed in between is refused.
        budget.hold(held + fixed + ids.held());
        let after = store.content_sha256(budget);
        budget.hold(held);
        let after = after?;
        if after != content_sha256 {
            return Err(L2dError::Refused {
                reason: format!(
                    "the store {} changed while `{name}` was marked: its content hash was {} \
                     before and is {} after; nothing was saved; mark it again",
                    store.store_name(),
                    content_sha256,
                    after
                ),
            });
        }
        Ok(Self {
            name: name.to_string(),
            label,
            query,
            source: MarkedSource::Store(MarkedStore {
                name: store.store_name().to_string(),
                content_sha256,
            }),
            positions: Vec::new(),
            deselected: Vec::new(),
            ids,
            deselected_ids: Ids::default(),
            redactions: Vec::new(),
        })
    }

    /// The ids of the logs of `store` that `query` marks, with the query's share held.
    fn store_ids(
        name: &str,
        query: &MarkQuery,
        store: &dyn MarkStore,
        budget: &mut MemoryBudget,
    ) -> Result<Ids, L2dError> {
        let cap = (budget.left_bytes() / 4).clamp(MARKED_ID_BYTES, 16 * 1024 * 1024);
        budget.require_whole(cap + ID_WORK_BYTES, &format!("collecting IDs for `{name}`"))?;
        let before = budget.held_bytes();
        budget.hold(before + cap + ID_WORK_BYTES);
        let result = (|| {
            let mut ids = IdBuilder::new(cap);
            match query {
                MarkQuery::Phrase { phrase } => {
                    let mut failure = None;
                    store.phrase_ids(phrase, 0, budget, &mut |id| {
                        if failure.is_none() {
                            failure = ids.push(id).err();
                        }
                    })?;
                    if let Some(error) = failure {
                        return Err(error);
                    }
                }
                MarkQuery::Regex { .. } => {
                    let mut matcher = Matcher::new(query)?;
                    let failed = |error| frame_error("marking the logs of a batch", &error);
                    store
                        .text_batches(0, 0, budget, &mut |batch| {
                            let found = batch.column("id").and_then(Column::str).map_err(failed)?;
                            let texts = batch
                                .column(LogsFrame::TEXT)
                                .and_then(Column::str)
                                .map_err(failed)?;
                            for (id, text) in
                                found.into_no_null_iter().zip(texts.into_no_null_iter())
                            {
                                if matcher.matches(0, text) {
                                    ids.push(id)?;
                                }
                            }
                            Ok(0)
                        })
                        .map_err(|error| match error {
                            L2dError::Refused { reason } => L2dError::Refused {
                                reason: format!("marking `{name}`: {reason}; nothing was saved"),
                            },
                            other => other,
                        })?;
                }
                MarkQuery::Positions { .. } | MarkQuery::ReviewedSelection { .. } => {}
            }
            ids.finish()
        })();
        budget.hold(before);
        result
    }

    fn of_positions(
        name: &str,
        label: Label,
        query: MarkQuery,
        input: MarkedInput,
        positions: Vec<u64>,
    ) -> Self {
        Self {
            name: name.to_string(),
            label,
            query,
            source: MarkedSource::Input(input),
            positions,
            deselected: Vec::new(),
            ids: Ids::default(),
            deselected_ids: Ids::default(),
            redactions: Vec::new(),
        }
    }
}

/// A refusal of the archive's read, with the marked positions named.
fn read_refused(error: L2dError, name: &str, collected: &Collected, beside: u64) -> L2dError {
    match error {
        L2dError::Refused { reason } => L2dError::Refused {
            reason: format!(
                "marking `{name}` holds beside the archive {} for its query and the marked \
                 positions of {} logs, with room for the next batch's: {reason}; nothing was \
                 saved",
                exact(beside),
                collected.len,
            ),
        },
        other => other,
    }
}
