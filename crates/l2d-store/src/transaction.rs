//! Adding to a store: what an add did (`AddReport`), the share an add holds, an add on
//! its own, and several adds in one database transaction (`Fill`): begun, added to, and
//! committed, or rolled back when it is dropped, giving SQLite's memory back either
//! way.

use l2d_core::polars::prelude::DataFrame;
use l2d_core::{BatchPlan, MemoryBudget, MemorySettings};

use crate::{ADD_FIXED_BYTES, ADD_TEXT_FACTOR, Store, StoreError, VectorOrigin, failed};

// Named by intra-doc links only.
#[cfg(doc)]
use crate::{CACHE_BYTES, MAX_TEXT_BYTES};

/// What an add did.
#[derive(Debug, Clone, PartialEq)]
pub struct AddReport {
    /// The rows of the frame.
    pub rows: u64,
    /// The rows that became new stored logs.
    pub added: u64,
    /// The rows whose id was stored already (before the add, or by an earlier row of the
    /// frame): their occurrences were added to the stored log.
    pub repeated: u64,
    /// What the add held of the budget for as long as it ran, beside the batches:
    /// [`ADD_FIXED_BYTES`] and [`ADD_TEXT_FACTOR`] times `longest_text_bytes`, or times
    /// the bytes of a longer text that an earlier add indexed on the same open store
    /// and whose table the text index still held.
    pub held_bytes: u64,
    /// The bytes of the longest text of the frame.
    pub longest_text_bytes: u64,
    /// The free memory observed, the limit, the bytes per row and the batch sizes used
    /// (requirement 12.3, 12.8).
    pub plan: BatchPlan,
}

impl Store {
    /// What an add of rows whose longest text has `longest_text_bytes` bytes would hold
    /// of the budget for the store itself ([`AddReport::held_bytes`]):
    /// [`ADD_FIXED_BYTES`] and [`ADD_TEXT_FACTOR`] times that text, or times a longer
    /// text that an earlier add indexed on this open store and whose table the text
    /// index still holds. For callers that have to know before they do work that only
    /// the add makes useful (encoding).
    pub fn add_share_bytes(&self, longest_text_bytes: u64) -> u64 {
        ADD_FIXED_BYTES + ADD_TEXT_FACTOR * longest_text_bytes.max(self.indexed_text_bytes)
    }

    /// [`Store::add_with`] under a budget observed now with the default settings.
    ///
    /// That budget is fresh: nothing is held in it, so the frame `rows` itself and
    /// whatever else the caller has in memory are counted nowhere on this path. It is
    /// for callers whose frame is small. A caller that read its logs under a budget, or
    /// holds a frame of any size that matters, passes that budget to
    /// [`Store::add_with`], so that the frame counts against the same limit.
    pub fn add(
        &mut self,
        rows: &DataFrame,
        origin: VectorOrigin<'_>,
    ) -> Result<AddReport, StoreError> {
        let mut budget =
            MemoryBudget::observe(&MemorySettings::default()).map_err(StoreError::Memory)?;
        self.add_with(rows, origin, &mut budget)
    }

    /// Adds the logs of the store rows frame `rows` (see the crate description), whose
    /// vectors are of `origin`: the encoder that produced them and, if they were made by
    /// the AMD runtime, its release.
    ///
    /// - Another identity than the store's is [`StoreError::IdentityMismatch`].
    /// - Another runtime release than the store's, or a release where the store has
    ///   none, or none where it has one, is [`StoreError::ReleaseMismatch`]. Both are
    ///   named, and nothing is written.
    /// - A frame with other columns, or a row with an unknown label, no occurrence, or
    ///   a vector that is not `dimension` finite values, is [`StoreError::InvalidRows`];
    ///   the message names the row, counted from 1.
    /// - A log whose id is stored already has its occurrences added to the stored row;
    ///   nothing else of that row changes. A count beyond 32 bits is
    ///   [`StoreError::Failed`].
    /// - A text longer than [`MAX_TEXT_BYTES`] is [`StoreError::InvalidRows`], naming
    ///   the row and the limit, and so is a text that holds a NUL character.
    /// - When the budget leaves less than the add's own share ([`ADD_FIXED_BYTES`] and
    ///   [`ADD_TEXT_FACTOR`] times the bytes of the longest text of the frame, or of the
    ///   longest text this open store still holds a table for, if that is longer), or
    ///   not enough for the smallest batch, the add is refused ([`StoreError::Memory`])
    ///   with the memory needed and the memory left.
    ///
    /// - When the file no longer describes this open store (another program changed
    ///   its `meta` row: encoder identity, creation time or tool version), the add is [`StoreError::Failed`], naming what the store was opened
    ///   as and what the file says now, and nothing is written. This is read inside the
    ///   add's transaction, before the first row, for every add.
    ///
    /// The frame is written in batches in row order; the free memory is read again
    /// before each batch. The stored rows do not depend on the batches. Whatever the
    /// outcome, the budget holds afterwards what it held before, the store has given
    /// back what the add took of SQLite's memory ([`Store::retained_bytes`]), and after
    /// anything but success the stored rows are as they were.
    ///
    /// The add is a [`Fill`] of one add. A store of format 1 has no place for the flags
    /// `text_longer_than_input` and `empty`: those two of the rows are not kept there.
    pub fn add_with(
        &mut self,
        rows: &DataFrame,
        origin: VectorOrigin<'_>,
        budget: &mut MemoryBudget,
    ) -> Result<AddReport, StoreError> {
        let mut fill = self.begin_fill(origin)?;
        let report = fill.add_with(rows, budget)?;
        fill.commit()?;
        Ok(report)
    }

    /// Begins a fill: one transaction for several adds of vectors of `origin`, which is
    /// checked here as [`Store::add_with`] checks it. See [`Fill`].
    ///
    /// The file must still describe this open store ([`StoreError::Failed`] otherwise,
    /// as for an add); that is read inside the transaction, before anything is written.
    /// Nothing is written by beginning a fill.
    pub fn begin_fill(&mut self, origin: VectorOrigin<'_>) -> Result<Fill<'_>, StoreError> {
        let admission = l2d_core::resource::ResourceGuard::enter(
            "store fill transaction",
            l2d_core::resource::busy_choice(),
        )
        .map_err(StoreError::Memory)?;
        self.require_origin(origin)?;
        self.connection
            .execute_batch("BEGIN")
            .map_err(|error| failed("adding to the store", &self.path, error))?;
        // From here on the transaction is ended by the fill, also when it is dropped.
        let fill = Fill {
            store: self,
            open: true,
            failed: false,
            admission,
        };
        fill.store.require_same_file(&fill.store.connection)?;
        Ok(fill)
    }
}

/// Several adds to one store in one database transaction ([`Store::begin_fill`]): the
/// batches of one encoding run, which are stored together or not at all.
///
/// - [`Fill::add_with`] adds a rows frame as [`Store::add_with`] does. Nothing of it is
///   kept in memory by the fill: each add writes its rows to the transaction.
/// - [`Fill::commit`] makes all of them stored.
/// - A fill that is dropped without a commit (an early return, a failure of whatever
///   produces the vectors) is rolled back: the store, its text index included, is as
///   it was before the fill began. So is a fill of which one add failed: it takes no
///   further add and cannot be committed.
///
/// Whatever the outcome, the end of a fill gives back what its adds took of SQLite's
/// memory ([`Store::retained_bytes`]). While it is open, SQLite keeps that memory
/// between the adds: the caller keeps [`Store::add_share_bytes`] for the longest text
/// of the whole fill held in its budget between the adds (and not during them: an add
/// asks for its own share on top of what the caller holds).
///
/// A long transaction costs no memory per row: SQLite writes changed pages to the
/// file when its page cache ([`CACHE_BYTES`]) is full, and its rollback journal holds
/// the pages of the file as they were before the fill, which for a store that only
/// grows is little. Until the commit the file on disk holds pages of the fill that a
/// rollback, or the next opening after a crash, takes out again.
#[derive(Debug)]
pub struct Fill<'s> {
    store: &'s mut Store,
    /// Whether the transaction is still open.
    open: bool,
    /// Whether an add failed: the fill can then only be dropped.
    failed: bool,
    admission: l2d_core::resource::ResourceGuard,
}

impl Fill<'_> {
    /// The store that is being filled, for what a caller has to ask it between adds
    /// ([`Store::add_share_bytes`], [`Store::name`]). [`Store::len`] counts the rows of
    /// the fill so far with the stored ones. The searches are not for use through
    /// this: each begins a transaction of its own, which SQLite refuses while the
    /// fill's is open.
    pub fn store(&self) -> &Store {
        self.store
    }

    /// Adds the logs of the store rows frame `rows`, whose vectors are of the origin
    /// the fill was begun with: as [`Store::add_with`], inside the fill's transaction.
    ///
    /// After an error nothing of the whole fill will be stored: every later add of
    /// this fill and its commit are [`StoreError::Failed`]. The budget holds
    /// afterwards what it held before.
    pub fn add_with(
        &mut self,
        rows: &DataFrame,
        budget: &mut MemoryBudget,
    ) -> Result<AddReport, StoreError> {
        if self.failed {
            return Err(self.after_failure());
        }
        let accounting = self
            .admission
            .track("store fill add", budget.usage())
            .map_err(StoreError::Memory)?;
        let result = self.store.add_rows(rows, budget);
        let recorded = accounting.finish().map_err(StoreError::Memory);
        self.failed = result.is_err() || recorded.is_err();
        recorded.and(result)
    }

    /// Makes every add of the fill stored, in one step. When the commit fails, or an
    /// add of the fill failed before, the result is [`StoreError::Failed`] and the
    /// fill is rolled back.
    pub fn commit(mut self) -> Result<(), StoreError> {
        if self.failed {
            return Err(self.after_failure());
        }
        self.store
            .connection
            .execute_batch("COMMIT")
            .map_err(|error| failed("adding to the store", &self.store.path, error))?;
        self.open = false;
        Ok(())
    }

    fn after_failure(&self) -> StoreError {
        failed(
            "adding to the store",
            &self.store.path,
            "an earlier add of this fill failed, so nothing of the fill is stored: the fill \
             takes no further rows and is rolled back",
        )
    }
}

impl Drop for Fill<'_> {
    fn drop(&mut self) {
        if self.open {
            // Without a commit nothing of the fill stays. A rollback that fails leaves
            // the transaction to SQLite, which undoes it when the connection closes.
            let _ = self.store.connection.execute_batch("ROLLBACK");
        }
        // SQLite's memory is given back whatever the outcome.
        self.store.release();
    }
}
