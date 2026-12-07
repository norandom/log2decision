//! Batches sized to the free memory of the host (requirement 12).
//!
//! # How an operation uses it
//!
//! 1. [`MemoryBudget::observe`] reads the free physical memory once, before anything is
//!    loaded, and derives the memory limit (the analyst's, or a share of the free
//!    memory) and the reserve (a share of the free memory that is left to other
//!    programs).
//! 2. The operation estimates its bytes per row ([`estimate_rows`]: source bytes per row
//!    from a sample of the first rows, times an expansion factor the operation
//!    declares, plus a fixed cost per row: [`BatchCost`]) and asks for a [`BatchPlan`]
//!    with [`MemoryBudget::plan`]. The first batch is the maximum batch size, or what
//!    the limit leaves when that is less.
//! 3. Before every batch the operation calls [`MemoryBudget::next_batch_rows`], which
//!    reads the free memory again, halves the batch below the reserve, doubles it when
//!    the memory has recovered, and records every change in the plan with its cause.
//! 4. An operation that needs all rows at once calls [`MemoryBudget::require_whole`]
//!    with its estimate before it loads anything.
//!
//! [`Batcher`] packages steps 2 and 3 for an operation that walks a source record by
//! record.
//!
//! # What the limit covers
//!
//! The memory limit is for the whole process. [`PROCESS_BASELINE_BYTES`] of it are kept
//! for the tool itself, so a limit that is not above that figure is rejected. What an
//! operation needs between batches ([`MemoryBudget::hold`]: for a read, the peak of
//! keeping and merging the rows and skipped records collected so far, and the fixed
//! cost of a batch) is taken off the rest. A batch may take what is then left.
//!
//! # Refusals
//!
//! A batch is never started when its estimated memory exceeds what is available: the
//! free memory just read, or what is left of the limit when that is less. The batch
//! shrinks until it fits; when the smallest allowed batch does not fit, or what the
//! operation holds alone exceeds the limit, the operation ends with
//! [`L2dError::Refused`], which states the memory needed, the memory available and,
//! mid-run, the rows completed. A refusal is always preferred to exceeding the limit:
//! the estimates are set above what was measured, so an operation may be refused
//! although it would just have fitted.
//!
//! # Free memory
//!
//! The figure is the physical memory the operating system reports as available
//! ([`free_physical_memory`]). The reading is injectable
//! ([`MemoryBudget::observe_with`]), so that tests can let it fall and recover.

mod batcher;
mod budget;
mod plan;
mod sizes;

use serde::{Deserialize, Serialize};

use crate::error::L2dError;

pub use batcher::{BatchCost, Batcher, RecordLimit};
pub use budget::{MemoryBudget, MemoryUsage, MemoryUsageReport};
pub use plan::{BatchCause, BatchChange, BatchPlan};
pub use sizes::{RowEstimate, estimate_rows, exact, free_physical_memory, parse_memory_size};

/// The largest batch when the analyst sets none.
pub const DEFAULT_MAX_BATCH_ROWS: u64 = 65_536;
/// The smallest batch the tool shrinks to. An analyst's batch size below it is its own
/// minimum.
pub const MIN_BATCH_ROWS: u64 = 1_024;
/// The share of the free memory that is the memory limit when the analyst sets none.
pub const DEFAULT_FREE_SHARE: f32 = 0.5;
/// The share of the free memory observed at the start that is kept in reserve.
pub const DEFAULT_RESERVE_SHARE: f32 = 0.25;

/// The share of every memory limit that is kept for the tool itself: program code,
/// stacks, the thread pool of the data layer and its buffers, none of which grows with
/// the data. Measured on the reference host (release build, peak working set of reads
/// whose data is negligible): 9 MiB for one line, 20 to 22 MiB for 1,000,000 lines
/// with 1,000 distinct texts. A limit that is not above this figure cannot be kept and
/// is rejected ([`MemoryBudget::observe`]).
pub const PROCESS_BASELINE_BYTES: u64 = 32 * 1024 * 1024;

/// How many of the first rows are sampled for the bytes per row, at most.
pub const SAMPLE_ROWS: u64 = 256;
/// How many source bytes the sample of the first rows may take, one row excepted.
pub const SAMPLE_BYTES: u64 = 1024 * 1024;

/// What the analyst may set; `None` leaves the choice to the tool.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MemorySettings {
    /// `--memory-limit`: the memory limit in bytes, in place of a share of the free
    /// memory.
    pub memory_limit_bytes: Option<u64>,
    /// `--batch-rows`: the largest batch, in place of [`DEFAULT_MAX_BATCH_ROWS`].
    pub max_batch_rows: Option<u64>,
    /// The share of the free memory used as the limit: above 0, at most 1.
    pub free_share: f32,
    /// The share of the free memory kept in reserve: at least 0, below 1.
    pub reserve_share: f32,
}

impl Default for MemorySettings {
    fn default() -> Self {
        Self {
            memory_limit_bytes: None,
            max_batch_rows: None,
            free_share: DEFAULT_FREE_SHARE,
            reserve_share: DEFAULT_RESERVE_SHARE,
        }
    }
}

impl MemorySettings {
    fn validate(&self) -> Result<(), L2dError> {
        let invalid = |detail: String| Err(L2dError::InvalidInput { detail });
        if self.memory_limit_bytes == Some(0) {
            return invalid("the memory limit must be above zero".into());
        }
        if self.max_batch_rows == Some(0) {
            return invalid("the batch size must be at least one row".into());
        }
        if !(self.free_share > 0.0 && self.free_share <= 1.0) {
            return invalid(format!(
                "the share of free memory used as the limit must be above 0 and at most 1, \
                 not {}",
                self.free_share
            ));
        }
        if !(self.reserve_share >= 0.0 && self.reserve_share < 1.0) {
            return invalid(format!(
                "the share of free memory kept in reserve must be at least 0 and below 1, \
                 not {}",
                self.reserve_share
            ));
        }
        Ok(())
    }
}
