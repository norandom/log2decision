//! The operations that make an artifact: opening a snapshot, selecting a set by a
//! score, a filter or a registered membership, and composing a view. They run on the
//! service's worker, one at a time, against the one memory budget.
//!
//! # Memory
//!
//! Every operation asks the budget for all it holds before it allocates, as a constant
//! share that is held for the whole operation, so the archive's batches are sized with
//! it from the first one on and no share grows between batches:
//!
//! - a selection that reads the source: the loaded scorer and what it needs to score
//!   the longest record, or the compiled pattern; the scores of one batch; the kept
//!   candidates of a top-k (24 bytes each); [`SCAN_FIXED_BYTES`]; the run of rows of
//!   the relation its originals are found in; and its tables;
//! - a selection derived from a prepared set, and a view: the blocks it reads and
//!   writes at a time ([`DERIVE_BYTES`], [`COMPOSE_FIXED_BYTES`]) and its tables;
//! - a snapshot: what `Scope::open_archive` asks for.
//!
//! The tables of a set are the states of every original (two bits each) and, for a
//! score, the score of every original (four bytes each). They are kept in memory when
//! the budget admits them beside the rest and the host did not place them on disk
//! (`TablePlacement`), and in files of the work directory otherwise. A table on disk
//! is written and read in blocks through buffers that are part of the share: a
//! selection that reads the source writes its rows to a spool in the order the source
//! hands them out ([`SPOOL_BUFFER_BYTES`]), sorts the spool by row within the memory
//! it asked for (`crate::extsort`) and places it block by block ([`PLACE_BYTES`]).
//!
//! What a committed artifact keeps in memory is held from its commit on, for as long
//! as the service lives. A share that does not fit is refused with the figures.
//!
//! # Reuse
//!
//! A prepared set is not computed twice. The same producer over the same population
//! is the same set. Another rule of a scorer revision whose scores a set keeps for
//! the population is derived from those scores, and the same filter or membership
//! over a part of a snapshot is derived from the set over the whole snapshot: neither
//! reads the source nor scores a row (requirement 6.3).

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};

use l2d_core::{L2dError, MemoryBudget};
use serde_json::Value;

use super::ScorerSource;
use super::membership::States;
use super::state::{Progress, Shared};
use super::tables::Scores;
use super::wire::{self, Fault, cancelled, share};
use crate::extsort::{IO_BYTES, MIN_SORT_BYTES};

// The children keep their paths `super::<module>::...` of the service's modules:
// these imports make them resolve through this module.
use super::{allocate, process, project, state};

mod candidates;
mod compose;
mod cost;
mod listed;
mod membership_file;
mod open;
mod prepared;
mod producer;
mod scan;
mod seal;
mod select;
mod sink;

use candidates::{Best, KEPT_BYTES, Kept};
use membership_file::{MEMBERSHIP_READ_BYTES, hash_membership, read_membership};
use prepared::{derive_from, prepared};
use producer::{Ready, ready_producer};
use sink::Sink;

pub(crate) use compose::{ComposeTask, compose};
pub(crate) use cost::{Commit, Cost, Done};
pub(crate) use listed::{Listed, known_selection, select_listed};
pub(crate) use open::{OpenTask, open};
pub(crate) use producer::{Rule, SelectProducer, SelectTask};
pub(crate) use scan::{ScanCost, rows_of, scan, scan_with};
pub(crate) use seal::{Sealed, TALLY_BYTES, coverage, seal, tally};
pub(crate) use select::select;
pub(crate) use sink::{set_dir, tables_on_disk};

/// What reading a snapshot's source again holds beside the reader and the shares named
/// in the module description: the positions and texts of a batch on their way, the
/// summary the reader ends with, a result on its way out and an excerpt.
pub(crate) const SCAN_FIXED_BYTES: u64 = 1024 * 1024;
/// What composing a view holds beside its tables and the blocks of its operands: the
/// expression, the result and the rows its members are counted from at a time.
pub(crate) const COMPOSE_FIXED_BYTES: u64 = 64 * 1024 + TALLY_BYTES;
/// What an artifact keeps beside its tables and strings: its own structure, its place
/// in the registry and the room strings may have beyond their content.
pub(crate) const ARTIFACT_FIXED_BYTES: u64 = 2 * 1024;
/// The most reasons for what a source left out that an open result lists.
const MAX_REASONS: usize = 24;
/// What deriving a set from a prepared one reads and writes at a time: a block of the
/// population, of the prepared codes, of the new codes and of the prepared scores.
const DERIVE_BYTES: u64 = 3 * States::BLOCK_BYTES as u64 + Scores::BLOCK_BYTES as u64;
/// One spooled row of a selection that goes to disk: its row, its score or the line
/// that named it, and its code.
const SPOOL_RECORD_BYTES: usize = 16;
/// The buffer the spool is written through.
const SPOOL_BUFFER_BYTES: u64 = 64 * 1024;
/// The spooled rows placed at a time, and what placing holds: those rows, a block of
/// codes and a block of scores.
const PLACE_RECORDS: usize = 4_096;
const PLACE_BYTES: u64 = (PLACE_RECORDS * SPOOL_RECORD_BYTES) as u64
    + States::BLOCK_BYTES as u64
    + Scores::BLOCK_BYTES as u64;
/// The most bytes of a line of a membership file, its line end not counted: one
/// object `{"id","state"}` takes 46 at its longest without spaces.
pub(crate) const MAX_MEMBERSHIP_LINE: usize = 128;

/// What an operation works with on the worker.
pub(crate) struct Worker<'a> {
    pub shared: &'a Shared,
    pub budget: &'a mut MemoryBudget,
    pub scorers: &'a dyn ScorerSource,
    pub cancel: &'a AtomicBool,
    pub progress: &'a Progress,
    /// What the service holds between jobs: the adapter's share and every artifact.
    pub base: u64,
    /// The directories made so far, for the names of new ones.
    pub dirs: &'a mut u64,
    /// How long the job waited for the worker and the host before it ran.
    pub queue_ms: u64,
    /// For a job that runs again after it was refused for memory: the committed
    /// tables moved to disk for it ([`super::relocate`]).
    pub moved: Option<super::relocate::Moved>,
}

impl Worker<'_> {
    pub(crate) fn fresh_dir(&mut self, kind: &str) -> PathBuf {
        *self.dirs += 1;
        self.shared
            .config
            .work_root
            .join(format!("{kind}-{}", *self.dirs))
    }

    pub(crate) fn check_cancel(&self) -> Result<(), L2dError> {
        if self.cancel.load(Ordering::Relaxed) {
            return Err(cancelled());
        }
        Ok(())
    }
}

/// A removed directory when the operation that made it ends, however it ends.
pub(crate) struct Scratch(pub PathBuf);

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// A removed file when the operation that made it ends, however it ends.
struct Gone(PathBuf);

impl Drop for Gone {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

fn failed(error: impl std::fmt::Display) -> L2dError {
    L2dError::Runtime {
        detail: format!("reading a batch for a triager set failed: {error}"),
    }
}

fn io_failed(doing: &str, path: &Path, error: &dyn std::fmt::Display) -> L2dError {
    L2dError::Runtime {
        detail: format!("{doing} {} failed: {error}", path.display()),
    }
}

fn drift(detail: impl Into<String>) -> L2dError {
    L2dError::Refused {
        reason: format!(
            "{}; the source no longer reads as the snapshot bound it, open it again",
            detail.into()
        ),
    }
}

pub(crate) fn registry(shared: &Shared) -> std::sync::RwLockReadGuard<'_, super::state::Registry> {
    shared
        .registry
        .read()
        .unwrap_or_else(|held| held.into_inner())
}

pub(crate) fn share_of(part: u64, parent: u64) -> Value {
    share(part, parent)
}

/// An artifact whose result would not fit the response limit is not committed: the
/// result is what every later call about it returns.
pub(crate) fn require_fit(result: &str) -> Result<(), Fault> {
    if wire::transport_bytes(result) > wire::PAYLOAD_TRANSPORT_BYTES {
        return Err(Fault::runtime(
            "the result of this call does not fit the response limit; nothing was committed",
        ));
    }
    Ok(())
}

/// The buffer a sort writes through is the least a spooled selection sorts with.
const _: () = assert!(MIN_SORT_BYTES > IO_BYTES);

#[cfg(test)]
mod tests;
