//! The memory budget of an operation: limit and reserve observed before it loads
//! anything, what it holds, the shared usage accounting, and the batch sizes it plans
//! and adjusts.

use std::fmt;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use serde::{Deserialize, Serialize};

use crate::error::L2dError;

use super::plan::{BatchCause, BatchChange, BatchPlan};
use super::sizes::{exact, free_physical_memory};
use super::{DEFAULT_MAX_BATCH_ROWS, MIN_BATCH_ROWS, MemorySettings, PROCESS_BASELINE_BYTES};

/// The memory an operation may use, observed before it loads anything.
///
/// Of the memory limit, [`PROCESS_BASELINE_BYTES`] are kept for the tool itself; what
/// an operation holds between batches ([`MemoryBudget::hold`]) is taken off the rest;
/// a batch may take what is then left ([`MemoryBudget::left_bytes`]).
pub struct MemoryBudget {
    settings: MemorySettings,
    free_bytes: u64,
    limit_bytes: u64,
    reserve_bytes: u64,
    held_bytes: u64,
    usage: MemoryUsage,
    read_free: Box<dyn FnMut() -> Result<u64, L2dError> + Send>,
}

/// Shared accounting handle, retained by the resource gate until the operation ends.
/// Peaks are admitted estimates, not operating-system resident-set measurements.
#[derive(Debug, Clone)]
pub struct MemoryUsage {
    limit: u64,
    peak: Arc<AtomicU64>,
    spilled: Arc<AtomicBool>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MemoryUsageReport {
    pub memory_limit_bytes: u64,
    pub counted_peak_bytes: u64,
    pub spilled: bool,
}

impl MemoryUsage {
    pub fn report(&self) -> MemoryUsageReport {
        MemoryUsageReport {
            memory_limit_bytes: self.limit,
            counted_peak_bytes: self.peak.load(Ordering::Relaxed),
            spilled: self.spilled.load(Ordering::Relaxed),
        }
    }
}

impl fmt::Debug for MemoryBudget {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("MemoryBudget")
            .field("settings", &self.settings)
            .field("free_bytes", &self.free_bytes)
            .field("limit_bytes", &self.limit_bytes)
            .field("reserve_bytes", &self.reserve_bytes)
            .field("held_bytes", &self.held_bytes)
            .finish_non_exhaustive()
    }
}

fn share_of(bytes: u64, share: f32) -> u64 {
    (bytes as f64 * f64::from(share)) as u64
}

impl MemoryBudget {
    /// Reads the free physical memory of the host once and derives limit and reserve.
    ///
    /// Settings out of range are [`L2dError::InvalidInput`], and so is an analyst's
    /// memory limit that is not above [`PROCESS_BASELINE_BYTES`]: the option value
    /// cannot be honoured. When the tool's own limit (a share of the free memory) is
    /// not above it, the host has too little free memory and the operation is
    /// [`L2dError::Refused`].
    pub fn observe(settings: &MemorySettings) -> Result<Self, L2dError> {
        Self::observe_with(settings, free_physical_memory)
    }

    /// Like [`MemoryBudget::observe`], with `read_free` in place of the operating
    /// system's figure. It is called once now and once before every batch.
    pub fn observe_with(
        settings: &MemorySettings,
        mut read_free: impl FnMut() -> Result<u64, L2dError> + Send + 'static,
    ) -> Result<Self, L2dError> {
        settings.validate()?;
        let free_bytes = read_free()?;
        let limit_bytes = match settings.memory_limit_bytes {
            Some(limit) if limit <= PROCESS_BASELINE_BYTES => {
                return Err(L2dError::InvalidInput {
                    detail: format!(
                        "the memory limit of {} is not above the {} the tool itself needs \
                         before it reads anything",
                        exact(limit),
                        exact(PROCESS_BASELINE_BYTES),
                    ),
                });
            }
            Some(limit) => limit,
            None => {
                let limit = share_of(free_bytes, settings.free_share);
                if limit <= PROCESS_BASELINE_BYTES {
                    return Err(L2dError::Refused {
                        reason: format!(
                            "{} of physical memory is free, of which the tool may use {}; \
                             that is not above the {} it needs itself before it reads \
                             anything",
                            exact(free_bytes),
                            exact(limit),
                            exact(PROCESS_BASELINE_BYTES),
                        ),
                    });
                }
                limit
            }
        };
        Ok(Self {
            settings: settings.clone(),
            free_bytes,
            limit_bytes,
            reserve_bytes: share_of(free_bytes, settings.reserve_share),
            held_bytes: 0,
            usage: MemoryUsage {
                limit: limit_bytes,
                peak: Arc::new(AtomicU64::new(PROCESS_BASELINE_BYTES)),
                spilled: Arc::new(AtomicBool::new(false)),
            },
            read_free: Box::new(read_free),
        })
    }

    /// The free physical memory observed at the start.
    pub fn free_bytes(&self) -> u64 {
        self.free_bytes
    }

    /// The memory limit: the analyst's, or the configured share of the free memory.
    pub fn limit_bytes(&self) -> u64 {
        self.limit_bytes
    }

    /// The reserve: free memory below it halves the next batch.
    pub fn reserve_bytes(&self) -> u64 {
        self.reserve_bytes
    }

    /// What the memory limit leaves for data: the limit less
    /// [`PROCESS_BASELINE_BYTES`].
    pub fn usable_bytes(&self) -> u64 {
        self.limit_bytes.saturating_sub(PROCESS_BASELINE_BYTES)
    }

    /// What is left for the next batch or for a whole dataset: the usable memory less
    /// what the operation holds.
    pub fn left_bytes(&self) -> u64 {
        self.usable_bytes().saturating_sub(self.held_bytes)
    }

    /// What the operation has said it holds ([`MemoryBudget::hold`]). An operation that
    /// holds a share of its own on top of the caller's reads this first and puts it
    /// back when it is done; the figure can be more than the limit leaves.
    pub fn held_bytes(&self) -> u64 {
        self.held_bytes
    }

    /// The largest batch: the analyst's, or [`DEFAULT_MAX_BATCH_ROWS`].
    pub fn max_batch_rows(&self) -> u64 {
        self.settings
            .max_batch_rows
            .unwrap_or(DEFAULT_MAX_BATCH_ROWS)
    }

    /// The smallest batch: [`MIN_BATCH_ROWS`], or the largest batch when that is less.
    pub fn min_batch_rows(&self) -> u64 {
        MIN_BATCH_ROWS.min(self.max_batch_rows())
    }

    /// Tells the budget how much memory the operation needs between batches (for a
    /// read: what it takes to keep and to merge the deduplicated rows and the skipped
    /// records so far). It counts against the limit, so the batches shrink as it grows
    /// and the operation is refused when nothing is left for the smallest batch.
    pub fn hold(&mut self, bytes: u64) {
        self.held_bytes = bytes;
        self.count_peak(0);
    }

    pub fn usage(&self) -> MemoryUsage {
        self.usage.clone()
    }

    /// Count a known live batch beside the retained memory. This is accounting only;
    /// callers must still check the budget BEFORE allocating, as before.
    pub fn count_peak(&self, beside: u64) {
        self.usage.peak.fetch_max(
            PROCESS_BASELINE_BYTES
                .saturating_add(self.held_bytes)
                .saturating_add(beside),
            Ordering::Relaxed,
        );
    }

    pub fn note_spill(&self) {
        self.usage.spilled.store(true, Ordering::Relaxed);
    }

    /// [`L2dError::Refused`] when what the operation holds is more than the usable
    /// memory; `rows_done` rows are completed.
    pub fn require_held(&self, rows_done: u64) -> Result<(), L2dError> {
        if self.held_bytes <= self.usable_bytes() {
            return Ok(());
        }
        Err(L2dError::Refused {
            reason: format!(
                "what is held of the rows read so far needs {} to be kept and merged, but \
                 the memory limit of {} leaves {} beside the {} kept for the tool itself; \
                 stopped after {rows_done} rows were completed",
                exact(self.held_bytes),
                exact(self.limit_bytes),
                exact(self.usable_bytes()),
                exact(PROCESS_BASELINE_BYTES),
            ),
        })
    }

    /// The plan for an operation whose rows take `bytes_per_row` bytes each.
    ///
    /// The first batch is the largest batch, or as many rows as fit what is left of the
    /// limit when that is less. [`L2dError::Refused`] when the smallest batch does not
    /// fit.
    ///
    /// A source of fewer rows than the smallest batch is judged by its own rows
    /// (`total_rows_estimate`): three very long records are read when the three fit,
    /// although 1,024 of them would not. The first batch is then below
    /// [`MIN_BATCH_ROWS`] and is not shrunk further.
    pub fn plan(
        &self,
        total_rows_estimate: u64,
        bytes_per_row: u64,
    ) -> Result<BatchPlan, L2dError> {
        let smallest = self.min_batch_rows().min(total_rows_estimate.max(1));
        let left = self.left_bytes();
        let fitting = left.checked_div(bytes_per_row).unwrap_or(u64::MAX);
        if fitting < smallest {
            return Err(L2dError::Refused {
                reason: format!(
                    "the smallest batch of {smallest} rows needs {} at {bytes_per_row} bytes \
                     per row, but {} is left of the memory limit of {} ({} is kept for the \
                     tool itself, {} is held; {} of physical memory was free); none of the \
                     about {total_rows_estimate} rows was loaded",
                    exact(smallest.saturating_mul(bytes_per_row)),
                    exact(left),
                    exact(self.limit_bytes),
                    exact(PROCESS_BASELINE_BYTES),
                    exact(self.held_bytes),
                    exact(self.free_bytes),
                ),
            });
        }
        Ok(BatchPlan {
            free_bytes: self.free_bytes,
            limit_bytes: self.limit_bytes,
            reserve_bytes: self.reserve_bytes,
            bytes_per_row,
            batch_rows: self.max_batch_rows().min(fitting),
            overridden: self.settings.memory_limit_bytes.is_some()
                || self.settings.max_batch_rows.is_some(),
            changes: Vec::new(),
            min_rows_used: 0,
            max_rows_used: 0,
        })
    }

    /// The size of the batch about to start, after `rows_done` rows are completed.
    ///
    /// Reads the free memory again. Below the reserve the batch is halved, down to the
    /// smallest batch; above twice the reserve it is doubled, up to the first batch of
    /// the plan. A batch whose estimated memory exceeds what is available (the free
    /// memory just read, or what is left of the limit when that is less) is halved
    /// until it fits. A change is recorded in the plan with its cause and the figures
    /// that caused it.
    ///
    /// [`L2dError::Refused`] when the smallest batch does not fit; the message states
    /// the memory needed and available and the rows completed.
    pub fn next_batch_rows(
        &mut self,
        plan: &mut BatchPlan,
        rows_done: u64,
    ) -> Result<u64, L2dError> {
        let free = (self.read_free)()?;
        let current = plan.current_rows();
        let largest = plan.batch_rows;
        let smallest = self.min_batch_rows().min(largest);

        let mut rows = current;
        let mut cause = None;
        if free < self.reserve_bytes {
            rows = (rows / 2).max(smallest);
            cause = Some(BatchCause::BelowReserve);
        } else if free > self.reserve_bytes.saturating_mul(2) {
            rows = rows.saturating_mul(2).min(largest);
            cause = Some(BatchCause::Recovered);
        }
        let left = self.left_bytes();
        let available = free.min(left);
        let needed = |rows: u64| rows.saturating_mul(plan.bytes_per_row);
        if needed(rows) > available {
            cause = Some(if left < free {
                BatchCause::LimitLessHeld
            } else {
                BatchCause::FreeTooSmall
            });
            while rows > smallest && needed(rows) > available {
                rows = (rows / 2).max(smallest);
            }
        }
        if needed(rows) > available {
            return Err(L2dError::Refused {
                reason: format!(
                    "the smallest batch of {rows} rows needs {} at {} bytes per row, but only \
                     {} is available (free physical memory {}; {} left of the memory limit \
                     of {}, of which {} is kept for the tool itself and {} is held by the \
                     rows read so far); stopped after {rows_done} rows were completed",
                    exact(needed(rows)),
                    plan.bytes_per_row,
                    exact(available),
                    exact(free),
                    exact(left),
                    exact(self.limit_bytes),
                    exact(PROCESS_BASELINE_BYTES),
                    exact(self.held_bytes),
                ),
            });
        }

        if rows != current
            && let Some(cause) = cause
        {
            plan.changes.push(BatchChange {
                at_row: rows_done,
                from_rows: current,
                to_rows: rows,
                free_bytes: free,
                available_bytes: available,
                cause,
            });
        }
        plan.min_rows_used = match plan.min_rows_used {
            0 => rows,
            used => used.min(rows),
        };
        plan.max_rows_used = plan.max_rows_used.max(rows);
        self.count_peak(needed(rows));
        Ok(rows)
    }

    /// The check of an operation that needs the whole dataset in memory at once.
    ///
    /// [`L2dError::Refused`], stating the estimate and the limit, when
    /// `estimated_bytes` exceeds what is left of the memory limit. Call it before
    /// loading.
    pub fn require_whole(&self, estimated_bytes: u64, operation: &str) -> Result<(), L2dError> {
        let left = self.left_bytes();
        if estimated_bytes <= left {
            self.count_peak(estimated_bytes);
            return Ok(());
        }
        Err(L2dError::Refused {
            reason: format!(
                "{operation} needs the whole dataset in memory at once: estimated {}, but \
                 {} is left of the memory limit of {} ({} is kept for the tool itself, {} is \
                 held; {} of physical memory was free); nothing was loaded",
                exact(estimated_bytes),
                exact(left),
                exact(self.limit_bytes),
                exact(PROCESS_BASELINE_BYTES),
                exact(self.held_bytes),
                exact(self.free_bytes),
            ),
        })
    }
}
