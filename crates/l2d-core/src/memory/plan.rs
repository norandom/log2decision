//! The batch plan: why the batch size changed, each change, and what was observed and
//! chosen, as data and as text.

use std::fmt;

use serde::{Deserialize, Serialize};

use super::sizes::human;

/// Why the batch size changed.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BatchCause {
    /// The free memory had fallen below the reserve: the batch was halved.
    BelowReserve,
    /// The free memory was above twice the reserve again: the batch was doubled.
    Recovered,
    /// The batch would have taken more than the free memory: it was cut until it fits.
    FreeTooSmall,
    /// The batch would have taken more than the memory limit leaves beside what the
    /// tool itself needs and what the operation already holds: it was cut until it fits.
    LimitLessHeld,
}

/// One change of the batch size during an operation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct BatchChange {
    /// How many rows were completed when the size changed.
    pub at_row: u64,
    pub from_rows: u64,
    pub to_rows: u64,
    /// The free memory read before the batch.
    pub free_bytes: u64,
    /// What the batch could take: the free memory, or what was left of the memory
    /// limit when that was less.
    pub available_bytes: u64,
    /// Which of the two figures caused the change, and how.
    pub cause: BatchCause,
}

impl fmt::Display for BatchChange {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "at row {}: {} to {} rows, ",
            self.at_row, self.from_rows, self.to_rows
        )?;
        let free = human(self.free_bytes);
        match self.cause {
            BatchCause::BelowReserve => write!(f, "{free} free is below the reserve"),
            BatchCause::Recovered => write!(f, "{free} free is above twice the reserve"),
            BatchCause::FreeTooSmall => write!(f, "{free} free is less than the batch needs"),
            BatchCause::LimitLessHeld => write!(
                f,
                "{} left of the memory limit beside the rows held ({free} free)",
                human(self.available_bytes)
            ),
        }
    }
}

/// What was observed and chosen for one operation, and how the batch size moved.
///
/// Serializable for the run record ([`crate::RunRecord::record_batch_plan`]); its
/// `Display` form is one line for the analyst.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BatchPlan {
    /// The free physical memory observed before loading.
    pub free_bytes: u64,
    /// The memory limit applied.
    pub limit_bytes: u64,
    /// Free memory below this halves the next batch.
    pub reserve_bytes: u64,
    /// The estimated memory one row takes while it is processed.
    pub bytes_per_row: u64,
    /// The first batch size, which is also the largest the operation grows back to.
    pub batch_rows: u64,
    /// Whether the analyst set the memory limit or the batch size.
    pub overridden: bool,
    /// Every change of the batch size, in order.
    pub changes: Vec<BatchChange>,
    /// The smallest batch size used; 0 as long as no batch was started.
    pub min_rows_used: u64,
    /// The largest batch size used; 0 as long as no batch was started.
    pub max_rows_used: u64,
}

impl BatchPlan {
    /// The batch size in force: the last change, or the first batch.
    pub fn current_rows(&self) -> u64 {
        self.changes
            .last()
            .map_or(self.batch_rows, |change| change.to_rows)
    }
}

impl fmt::Display for BatchPlan {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "free memory {}, memory limit {}, reserve {}, {} bytes per row, batches of {} rows \
             ({})",
            human(self.free_bytes),
            human(self.limit_bytes),
            human(self.reserve_bytes),
            self.bytes_per_row,
            self.batch_rows,
            if self.overridden {
                "limit or batch size set by the analyst"
            } else {
                "chosen from the free memory"
            },
        )?;
        match self.changes.len() {
            0 => write!(f, ", no change of the batch size")?,
            count => {
                write!(f, ", {count} change{} (", if count == 1 { "" } else { "s" })?;
                for (index, change) in self.changes.iter().enumerate() {
                    if index > 0 {
                        write!(f, "; ")?;
                    }
                    write!(f, "{change}")?;
                }
                write!(f, ")")?;
            }
        }
        if self.max_rows_used == 0 {
            write!(f, ", no batch read")
        } else {
            write!(
                f,
                ", smallest {} rows, largest {} rows",
                self.min_rows_used, self.max_rows_used
            )
        }
    }
}
