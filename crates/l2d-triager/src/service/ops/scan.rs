//! Reading a snapshot's source again, batch by batch, within the budget.

use std::sync::atomic::Ordering;

use l2d_core::polars::prelude::Column;
use l2d_core::zip_input::DiskDedup;
use l2d_core::{FreezeDiskCheck, L2dError, LogsFrame, ZipInput};

use super::super::state::Snapshot;
use super::super::wire::cancelled;
use super::{Scratch, Worker, drift, failed};

// --- Reading a snapshot's source again -----------------------------------------------------

/// What one read of a snapshot's source cost.
pub(crate) struct ScanCost {
    pub(super) records: u64,
    pub(super) skipped: u64,
    pub(super) entries_read: u64,
    pub(super) entries_skipped: u64,
    pub(super) distinct: u64,
    pub(super) packed: u64,
    pub(super) unpacked: u64,
    pub(super) dedup: Option<DiskDedup>,
    pub(super) entries_at_once: usize,
}

/// Streams the source of `snapshot` again, as it was opened, and gives every batch of
/// distinct originals to `each`, which says whether to go on.
///
/// `held` is what the caller holds in the budget for the whole read; the reader sizes
/// its batches beside it. The archive must still be the one the snapshot bound, and a
/// read to the end must give the snapshot's records and originals. `None` when `each`
/// ended the read early. Deduplication goes on on disk in a directory of its own,
/// which is removed when the read ends, also when it is cancelled or fails.
pub(crate) fn scan(
    worker: &mut Worker<'_>,
    snapshot: &Snapshot,
    held: u64,
    each: &mut dyn FnMut(&LogsFrame) -> Result<bool, L2dError>,
) -> Result<Option<ScanCost>, L2dError> {
    scan_with(worker, snapshot, held, each, None)
}

/// [`scan`] with `observer` called with the packed position and the text of every
/// accepted occurrence, repeats included, in the order the source is read
/// (`ZipBatches::observe`): for the pass that projects occurrences (task 3.1).
/// What the observer keeps is in `held`.
pub(crate) fn scan_with(
    worker: &mut Worker<'_>,
    snapshot: &Snapshot,
    held: u64,
    each: &mut dyn FnMut(&LogsFrame) -> Result<bool, L2dError>,
    observer: Option<&mut l2d_core::zip_input::Observer<'_>>,
) -> Result<Option<ScanCost>, L2dError> {
    let shared = worker.shared;
    let config = &shared.config;
    worker.check_cancel()?;
    shared
        .activity
        .archive_scans
        .fetch_add(1, Ordering::Relaxed);
    let dir = worker.fresh_dir("job");
    std::fs::create_dir_all(&dir).map_err(|error| L2dError::Runtime {
        detail: format!("creating {} failed: {error}", dir.display()),
    })?;
    // Declared before the archive, so the archive removes its own files first.
    let scratch = Scratch(dir);
    worker.budget.hold(held);
    let mut input = ZipInput::open(&snapshot.path, &snapshot.zip, worker.budget)?;
    if input.content_sha256() != snapshot.content_sha256() {
        if let Some(retained) = &snapshot.retained {
            return Err(L2dError::Refused {
                reason: format!(
                    "the source registered for the receipt `{}` is not the archive the receipt \
                     was saved from: it has the SHA-256 {}, and the receipt binds {}; nothing \
                     of it was used",
                    retained.receipt,
                    input.content_sha256(),
                    snapshot.content_sha256()
                ),
            });
        }
        return Err(L2dError::Refused {
            reason: format!(
                "the archive {} changed since the snapshot was opened: it now has the \
                 SHA-256 {} and the snapshot binds {}; open it again",
                snapshot.path.display(),
                input.content_sha256(),
                snapshot.content_sha256()
            ),
        });
    }
    input.hold_beside(held);
    input.spill_into(&scratch.0.join("dedup"), config.dedup_set_texts)?;
    input.check_disk_at_freeze(FreezeDiskCheck {
        beside: Vec::new(),
        free_bytes: config.free_disk_bytes,
    });
    let selected = input.selected_bytes();
    shared
        .activity
        .bytes_unpacked
        .fetch_add(selected.unpacked, Ordering::Relaxed);
    let mut rows = 0u64;
    let mut ended_early = false;
    {
        let mut batches = input.batches(worker.budget);
        if let Some(observer) = observer {
            batches.observe(observer);
        }
        while let Some(batch) = batches.next() {
            let batch = batch?;
            if worker.cancel.load(Ordering::Relaxed) {
                return Err(cancelled());
            }
            let go_on = each(&batch)?;
            rows += batch.len() as u64;
            worker.progress.batches.fetch_add(1, Ordering::Relaxed);
            worker.progress.rows.store(rows, Ordering::Relaxed);
            worker
                .progress
                .spilled
                .store(batches.disk_dedup().is_some(), Ordering::Relaxed);
            if !go_on {
                ended_early = true;
                break;
            }
        }
    }
    if ended_early {
        drop(input);
        worker.budget.hold(held);
        return Ok(None);
    }
    let dedup = input.disk_dedup();
    let entries_at_once = input.entries_at_once();
    let summary = input.finish();
    worker.budget.hold(held);
    let bound = snapshot.scope.completeness();
    if summary.input.records != bound.records_scanned
        || summary.input.distinct_texts != bound.originals
        || rows != bound.originals
    {
        return Err(drift(format!(
            "the read gave {} records and {rows} originals, and the snapshot holds {} and {}",
            summary.input.records, bound.records_scanned, bound.originals
        )));
    }
    let entries_read = summary.read().count() as u64;
    Ok(Some(ScanCost {
        records: summary.input.records,
        skipped: summary.input.skipped.len() as u64,
        entries_read,
        entries_skipped: summary.entries.len() as u64 - entries_read,
        distinct: summary.input.distinct_texts,
        packed: selected.packed,
        unpacked: selected.unpacked,
        dedup,
        entries_at_once,
    }))
}

/// The texts and first positions of a batch.
pub(crate) fn rows_of(
    logs: &LogsFrame,
) -> Result<impl Iterator<Item = (&str, u64)> + '_, L2dError> {
    let frame = logs.frame();
    let texts = frame
        .column(LogsFrame::TEXT)
        .and_then(Column::str)
        .map_err(failed)?;
    let positions = frame
        .column(LogsFrame::FIRST_POSITION)
        .and_then(Column::u64)
        .map_err(failed)?;
    if texts.null_count() > 0 || positions.null_count() > 0 {
        return Err(failed("a batch holds a null"));
    }
    Ok(texts.into_no_null_iter().zip(positions.into_no_null_iter()))
}
