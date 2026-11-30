//! Opening a scope: over a file, selected archive entries or a store, and from a
//! retained relation.

use std::path::Path;

use l2d_core::input::content_sha256;
use l2d_core::marks::InputInterpretation;
use l2d_core::patterns::PatternStore;
use l2d_core::resource::{ResourceGuard, busy_choice};
use l2d_core::{
    ArchiveSummary, FreezeDiskCheck, InputAdapter, InputSummary, L2dError, MarkedInput,
    MarkedSource, MarkedStore, MemoryBudget, ZipInput, ZipInputSettings,
};
use l2d_store::Store;

use super::index::{Index, Spool, Work};

use super::{
    BINDING_VERSION, RetainedPush, SCOPE_FIXED_BYTES, Scope, ScopeBinding, ScopeCompleteness,
    ScopeSettings, SourceKind, archive_summary_bytes, completeness, finish, hash_file,
    input_summary_bytes, refused, spool_logs, spool_stored,
};

impl Scope {
    fn new(
        kind: SourceKind,
        source: MarkedSource,
        policy_id_source: Option<String>,
        completeness: ScopeCompleteness,
        index: Index,
    ) -> Result<Self, L2dError> {
        let binding = ScopeBinding {
            version: BINDING_VERSION,
            source,
            policy_id_source,
            relation: index.digest().to_string(),
            originals: index.rows(),
            occurrences: index.occurrences(),
        };
        let failed = |error: serde_json::Error| L2dError::Runtime {
            detail: format!("describing a triager scope failed: {error}"),
        };
        let bytes = serde_json::to_vec(&binding).map_err(failed)?;
        let described = serde_json::to_vec(&completeness).map_err(failed)?;
        // The strings of the binding and of the reasons, with the room strings and
        // lists may have beyond their content.
        let retained = 4 * (bytes.len() + described.len()) as u64 + 1024;
        Ok(Self {
            handle: format!("scope-{}", content_sha256(&bytes)),
            binding,
            kind,
            completeness,
            dedup: None,
            archive_readers: None,
            selected: None,
            retained,
            index,
        })
    }

    /// Opens a scope over the file at `path` as `adapter` reads it.
    ///
    /// The file is read as every plain-file read is: its deduplicated rows are in
    /// memory as a whole while the relation is written, counted in `budget`, and let
    /// go before the relation is placed. The interpretation bound is the digest of
    /// those rows, so other column choices are another scope.
    ///
    /// Also returns the reader's summary with every skipped record. It is counted in
    /// `budget` while the scope is opened, so the relation is placed in the memory
    /// that is left beside it. From the return on it is the caller's to hold, beside
    /// [`Scope::held_bytes`]: [`input_summary_bytes`] says what it takes.
    ///
    /// [`L2dError::Refused`] when the read, the fixed share of the scope or the disk
    /// space does not fit, with the figures; nothing is left in the work directory.
    pub fn open_file(
        path: &Path,
        adapter: &impl InputAdapter,
        settings: &ScopeSettings,
        budget: &mut MemoryBudget,
    ) -> Result<(Self, InputSummary), L2dError> {
        let guard =
            ResourceGuard::tracked("triager scope over a file", busy_choice(), budget.usage())?;
        let before = budget.held_bytes();
        let result = (|| {
            let (logs, summary, _) = adapter.read_with(path, budget)?;
            let rows = logs.frame().estimated_size() as u64;
            // The summary lives on beside the scope: it stays counted from here on,
            // also while the relation is placed.
            let beside = SCOPE_FIXED_BYTES.saturating_add(input_summary_bytes(&summary));
            budget.hold(before.saturating_add(rows));
            budget.require_whole(
                beside,
                "opening a triager scope over a file, with the read's summary of skipped records,",
            )?;
            budget.hold(before.saturating_add(rows).saturating_add(beside));
            let interpretation = InputInterpretation::file(&logs, budget)?;
            let id_source = summary.source_path.to_string_lossy().into_owned();
            let work = Work::create(&settings.work_dir, settings.free_disk_bytes)?;
            let mut spool = Spool::create(work)?;
            spool_logs(&mut spool, &logs, &id_source, true)?;
            drop(logs);
            budget.hold(before.saturating_add(beside));
            let index = spool.finish(settings.index, budget)?;
            let completeness = completeness(&index, &summary, &[])?;
            let source = MarkedSource::Input(MarkedInput {
                path: MarkedInput::source_location(path)?,
                content_sha256: summary.content_sha256.clone(),
                archive_entries: None,
                interpretation: Some(interpretation),
            });
            let scope = Self::new(
                SourceKind::File,
                source,
                Some(id_source),
                completeness,
                index,
            )?;
            Ok((scope, summary))
        })();
        budget.hold(before);
        finish(guard, result)
    }

    /// Opens a scope over the entries of the archive at `path` that `zip` selects.
    ///
    /// The archive is streamed with the existing reader in its batches; the scope
    /// holds only its fixed share beside it, so no batch is kept. Deduplication goes
    /// on on disk in the work directory when its set no longer fits the memory, and
    /// the exact occurrence counts over the whole archive are read from there. The
    /// archive is hashed again afterwards: one that changed meanwhile is refused.
    ///
    /// Also returns the reader's summary with every entry and skipped record. It is
    /// counted in `budget` from the end of the read on, so the relation is placed in
    /// the memory that is left beside it. From the return on it is the caller's to
    /// hold, beside [`Scope::held_bytes`]: [`archive_summary_bytes`] says what it
    /// takes.
    ///
    /// [`L2dError::Refused`] as the archive read, and when the fixed share or the disk
    /// space does not fit, with the figures; nothing is left in the work directory.
    pub fn open_archive(
        path: &Path,
        zip: &ZipInputSettings,
        settings: &ScopeSettings,
        budget: &mut MemoryBudget,
    ) -> Result<(Self, ArchiveSummary), L2dError> {
        Self::open_archive_watched(path, zip, settings, budget, &mut |_| Ok(()))
    }

    /// [`Scope::open_archive`] with `watch` called after every batch with the rows
    /// read so far: for a caller that reports progress or ends the read early. An
    /// error of `watch` ends the open as any other error does, with nothing left in
    /// the work directory.
    pub fn open_archive_watched(
        path: &Path,
        zip: &ZipInputSettings,
        settings: &ScopeSettings,
        budget: &mut MemoryBudget,
        watch: &mut dyn FnMut(u64) -> Result<(), L2dError>,
    ) -> Result<(Self, ArchiveSummary), L2dError> {
        let guard = ResourceGuard::tracked(
            "triager scope over an archive",
            busy_choice(),
            budget.usage(),
        )?;
        let before = budget.held_bytes();
        let result = (|| {
            budget.require_whole(SCOPE_FIXED_BYTES, "opening a triager scope over an archive")?;
            let held = before.saturating_add(SCOPE_FIXED_BYTES);
            budget.hold(held);
            // Before the archive, so that the archive's own directory is removed first.
            let work = Work::create(&settings.work_dir, settings.free_disk_bytes)?;
            let mut spool = Spool::create(work)?;
            let mut input = ZipInput::open(path, zip, budget)?;
            // The share is constant, so no batch is sized without it.
            input.hold_beside(held);
            input.spill_into(&spool.work().join("dedup"), settings.dedup_set_texts)?;
            input.check_disk_at_freeze(FreezeDiskCheck {
                beside: Vec::new(),
                free_bytes: settings.free_disk_bytes,
            });
            let id_source = input.path().to_string_lossy().into_owned();
            let selected = input.selected_bytes();
            let mut rows = 0u64;
            for batch in input.batches(budget) {
                let batch = batch?;
                spool_logs(&mut spool, &batch, &id_source, false)?;
                rows += batch.len() as u64;
                watch(rows)?;
            }
            for chunk in input.occurrence_counts() {
                for count in chunk? {
                    spool.count(count)?;
                }
            }
            let dedup = input.disk_dedup();
            let readers = input.entries_at_once();
            let summary = input.finish();
            // The reader's own count of the summary ended with the reader, and the
            // summary lives on beside the scope: it stays counted from here on, also
            // while the relation is placed.
            budget.hold(held);
            let kept = archive_summary_bytes(&summary);
            budget.require_whole(
                kept,
                "keeping the summary of an archive read, its skipped records and entries, \
                 beside a triager scope",
            )?;
            budget.hold(held.saturating_add(kept));
            if hash_file(path)? != summary.input.content_sha256 {
                return Err(refused(format!(
                    "the archive {} changed while the scope was opened; open it again",
                    path.display()
                )));
            }
            if summary.input.source_path.to_string_lossy() != id_source {
                return Err(L2dError::Runtime {
                    detail: "the archive reports another path than it was opened at".into(),
                });
            }
            let index = spool.finish(settings.index, budget)?;
            let completeness = completeness(&index, &summary.input, &summary.entries)?;
            let source = MarkedSource::Input(MarkedInput {
                path: MarkedInput::source_location(path)?,
                content_sha256: summary.input.content_sha256.clone(),
                archive_entries: Some(zip.entries.clone()),
                interpretation: Some(InputInterpretation::archive(zip)),
            });
            let mut scope = Self::new(
                SourceKind::Archive,
                source,
                Some(id_source),
                completeness,
                index,
            )?;
            scope.dedup = dedup;
            scope.archive_readers = Some(readers);
            scope.selected = Some(selected);
            Ok((scope, summary))
        })();
        budget.hold(before);
        finish(guard, result)
    }

    /// Opens a scope over the logs of `store` as they are now.
    ///
    /// The store is read in its batches of row, ID and occurrence count; nothing is
    /// kept per row. The read generation is compared before and after: a store another
    /// connection wrote to meanwhile is refused, never mixed. The stored labels are
    /// not read: they are no substitute for a saved mark set.
    ///
    /// [`L2dError::Refused`] as the store read, and when the fixed share or the disk
    /// space does not fit, with the figures; nothing is left in the work directory.
    pub fn open_store(
        store: &Store,
        settings: &ScopeSettings,
        budget: &mut MemoryBudget,
    ) -> Result<Self, L2dError> {
        let guard =
            ResourceGuard::tracked("triager scope over a store", busy_choice(), budget.usage())?;
        let before = budget.held_bytes();
        let result = (|| {
            budget.require_whole(SCOPE_FIXED_BYTES, "opening a triager scope over a store")?;
            let held = before.saturating_add(SCOPE_FIXED_BYTES);
            budget.hold(held);
            let generation = store.read_generation()?;
            let content = store.content_sha256_with(budget)?;
            let work = Work::create(&settings.work_dir, settings.free_disk_bytes)?;
            let mut spool = Spool::create(work)?;
            // The fixed share is held in the budget, and nothing is taken per row.
            store.pattern_batches(0, 0, budget, &mut |frame| {
                spool_stored(&mut spool, frame)?;
                Ok(0)
            })?;
            budget.hold(held);
            if store.read_generation()? != generation {
                return Err(refused(format!(
                    "the store {} changed while the scope was opened; no scope over mixed \
                     generations is kept, open it again",
                    store.name()
                )));
            }
            let index = spool.finish(settings.index, budget)?;
            let completeness = ScopeCompleteness {
                complete: true,
                records_scanned: index.occurrences(),
                occurrences: index.occurrences(),
                originals: index.rows(),
                skipped_records: 0,
                entries_read: 0,
                entries_incomplete: 0,
                entries_unsupported: 0,
                entries_excluded: 0,
                reasons: Vec::new(),
            };
            let source = MarkedSource::Store(MarkedStore {
                name: store.name().to_string(),
                content_sha256: content,
            });
            Self::new(SourceKind::Store, source, None, completeness, index)
        })();
        budget.hold(before);
        finish(guard, result)
    }

    /// A scope over originals a saved receipt retained, without its source: `feed`
    /// gives every retained original, by record ID ascending, to the pusher it is
    /// handed (its record ID, its native identity and its occurrences). The relation is
    /// built as for an open source, in memory when `settings` and `budget` allow it and
    /// on disk otherwise; `source` and `completeness` are what the receipt states, and
    /// the handle binds them with the retained relation.
    ///
    /// [`L2dError::Refused`] when the fixed share or the disk space does not fit, with
    /// the figures; nothing is left in the work directory.
    pub(crate) fn from_retained(
        kind: SourceKind,
        source: MarkedSource,
        complete: bool,
        settings: &ScopeSettings,
        budget: &mut MemoryBudget,
        feed: &mut dyn FnMut(RetainedPush<'_>) -> Result<(), L2dError>,
    ) -> Result<Self, L2dError> {
        let before = budget.held_bytes();
        let result = (|| {
            budget.require_whole(
                SCOPE_FIXED_BYTES,
                "opening the originals a receipt retained as a triager scope",
            )?;
            let held = before.saturating_add(SCOPE_FIXED_BYTES);
            budget.hold(held);
            let work = Work::create(&settings.work_dir, settings.free_disk_bytes)?;
            let mut spool = Spool::create(work)?;
            let mut last: Option<u64> = None;
            feed(&mut |position, id, count| {
                if last.is_some_and(|last| position <= last) {
                    return Err(refused(
                        "the originals of the receipt are not in the order of their record IDs; \
                         the receipt is damaged",
                    ));
                }
                last = Some(position);
                spool.push(position, id)?;
                spool.count(count)
            })?;
            budget.hold(held);
            let index = spool.finish(settings.index, budget)?;
            let completeness = ScopeCompleteness {
                complete,
                records_scanned: index.occurrences(),
                occurrences: index.occurrences(),
                originals: index.rows(),
                skipped_records: 0,
                entries_read: 0,
                entries_incomplete: 0,
                entries_unsupported: 0,
                entries_excluded: 0,
                reasons: Vec::new(),
            };
            Self::new(kind, source, None, completeness, index)
        })();
        budget.hold(before);
        result
    }
}
