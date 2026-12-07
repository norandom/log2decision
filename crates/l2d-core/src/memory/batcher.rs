//! Walking a source record by record within the budget: the cost an operation declares
//! for a batch, the largest record allowed, and the batcher that sizes the batches.

use crate::error::L2dError;

use super::budget::MemoryBudget;
use super::plan::BatchPlan;
use super::sizes::{estimate_rows, exact};
use super::{SAMPLE_BYTES, SAMPLE_ROWS};

/// What an operation declares about the memory it needs for one batch.
///
/// The memory of a batch of `n` rows that take `s` source bytes is estimated as
/// `batch_bytes + n * row_bytes + s * expansion`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BatchCost {
    /// Bytes of memory per byte of source.
    pub expansion: f64,
    /// Bytes of memory per row, whatever its length.
    pub row_bytes: u64,
    /// Bytes of memory per batch, whatever its size.
    pub batch_bytes: u64,
}

/// The most one record of a source may take, and the limit it follows from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RecordLimit {
    /// The most source bytes one record may have.
    pub max_bytes: u64,
    /// The memory limit.
    pub limit_bytes: u64,
}

impl RecordLimit {
    /// The refusal for the record at `position` (0: the header row), which is larger
    /// than allowed. Nothing of it is kept.
    pub fn refusal(&self, position: u64) -> L2dError {
        let record = match position {
            0 => "the header row".to_string(),
            position => format!("the record at position {position}"),
        };
        L2dError::Refused {
            reason: format!(
                "{record} is larger than {}, the most one record may take within the memory \
                 limit of {}; stopped after {} records were read",
                exact(self.max_bytes),
                exact(self.limit_bytes),
                position.saturating_sub(1),
            ),
        }
    }
}

/// Cuts a source that is walked record by record into batches (steps 2 and 3 of the
/// module description).
///
/// The first records, at most [`SAMPLE_ROWS`] and about [`SAMPLE_BYTES`], are the
/// sample for the bytes per row; they are part of the first batch. A batch ends when it
/// holds the rows [`MemoryBudget::next_batch_rows`] chose for it, or earlier when its
/// records turn out so much larger than the sample that their estimated memory reaches
/// what the limit leaves. The free memory is read when the first record of a batch
/// arrives, so it is read once for every batch that has rows.
///
/// The fixed memory of a batch ([`BatchCost::batch_bytes`]) is held from the start.
pub struct Batcher<'b> {
    budget: &'b mut MemoryBudget,
    source_bytes: u64,
    cost: BatchCost,
    sample_rows: u64,
    plan: Option<BatchPlan>,
    /// The size chosen for the current batch; 0 before its first record.
    target_rows: u64,
    batch_rows: u64,
    batch_bytes: u64,
    rows_done: u64,
}

impl<'b> Batcher<'b> {
    /// A batcher for a source of `source_bytes` bytes, processed by an operation with
    /// the memory needs `cost`.
    pub fn new(budget: &'b mut MemoryBudget, source_bytes: u64, cost: BatchCost) -> Self {
        let sample_rows = SAMPLE_ROWS.min(budget.max_batch_rows());
        budget.hold(cost.batch_bytes);
        Self {
            budget,
            source_bytes,
            cost,
            sample_rows,
            plan: None,
            target_rows: 0,
            batch_rows: 0,
            batch_bytes: 0,
            rows_done: 0,
        }
    }

    /// The most one record may take: its estimated memory must fit what the limit
    /// leaves.
    pub fn record_limit(&self) -> RecordLimit {
        let left = self.budget.left_bytes().saturating_sub(self.cost.row_bytes);
        RecordLimit {
            max_bytes: ((left as f64 / self.cost.expansion) as u64).max(1),
            limit_bytes: self.budget.limit_bytes(),
        }
    }

    /// The budget the batches are cut within, as it stands now.
    pub fn budget(&self) -> &MemoryBudget {
        self.budget
    }

    /// What the smallest batch is estimated to take, in bytes; 0 before the plan is
    /// made from the first records.
    pub fn smallest_batch_bytes(&self) -> u64 {
        self.plan.as_ref().map_or(0, |plan| {
            self.budget
                .min_batch_rows()
                .min(plan.batch_rows)
                .saturating_mul(plan.bytes_per_row)
        })
    }

    /// The rows of the batches processed so far.
    pub fn rows_done(&self) -> u64 {
        self.rows_done
    }

    /// Notes one record of `source_bytes` bytes, read or skipped, as part of the
    /// current batch. `true` means the batch is complete: process it, then call
    /// [`Batcher::processed`].
    pub fn record(&mut self, source_bytes: u64) -> Result<bool, L2dError> {
        self.record_with_headroom(source_bytes, 0)
    }

    /// Ends a variable-size batch early enough to admit the next worst-case record.
    /// `headroom` is its expanded cost, bounded by the input's configured record limit.
    pub fn record_with_headroom(
        &mut self,
        source_bytes: u64,
        headroom: u64,
    ) -> Result<bool, L2dError> {
        self.batch_rows += 1;
        self.batch_bytes += source_bytes;
        if self.plan.is_none() {
            if self.batch_rows < self.sample_rows && self.batch_bytes < SAMPLE_BYTES {
                return Ok(false);
            }
            self.make_plan()?;
        }
        self.choose_size()?;
        let estimated = self.batch_bytes as f64 * self.cost.expansion
            + (self.batch_rows * self.cost.row_bytes) as f64;
        self.budget.count_peak(estimated.ceil() as u64);
        Ok(self.batch_rows >= self.target_rows
            || estimated >= self.budget.left_bytes().saturating_sub(headroom) as f64)
    }

    /// Notes that the current batch was processed and that the operation now needs
    /// `held_bytes` bytes of memory between batches.
    ///
    /// [`L2dError::Refused`] when that is more than the limit leaves; the message
    /// states the rows completed.
    pub fn processed(&mut self, held_bytes: u64) -> Result<(), L2dError> {
        self.rows_done += self.batch_rows;
        self.batch_rows = 0;
        self.batch_bytes = 0;
        self.target_rows = 0;
        self.budget
            .hold(held_bytes.saturating_add(self.cost.batch_bytes));
        self.budget.require_held(self.rows_done)
    }

    /// Notes the end of the source. `true` means records are left in a last, partial
    /// batch: process it, then call [`Batcher::processed`].
    pub fn end(&mut self) -> Result<bool, L2dError> {
        if self.plan.is_none() {
            self.make_plan()?;
        }
        if self.batch_rows > 0 {
            self.choose_size()?;
        }
        Ok(self.batch_rows > 0)
    }

    /// The plan with the changes recorded during the run.
    pub fn into_plan(mut self) -> Result<BatchPlan, L2dError> {
        if self.plan.is_none() {
            self.make_plan()?;
        }
        self.plan.ok_or_else(|| L2dError::Runtime {
            detail: "the batch plan was not made".into(),
        })
    }

    /// The plan with the changes recorded during the run, and the budget the batches
    /// were cut within: for an operation that goes on within it after its last batch.
    pub fn finish(mut self) -> Result<(BatchPlan, &'b mut MemoryBudget), L2dError> {
        if self.plan.is_none() {
            self.make_plan()?;
        }
        match self.plan.take() {
            Some(plan) => Ok((plan, self.budget)),
            None => Err(L2dError::Runtime {
                detail: "the batch plan was not made".into(),
            }),
        }
    }

    fn make_plan(&mut self) -> Result<(), L2dError> {
        let estimate = estimate_rows(
            self.source_bytes,
            self.batch_bytes,
            self.batch_rows,
            self.cost.expansion,
        );
        let bytes_per_row = match estimate.total_rows {
            0 => 0,
            _ => estimate.bytes_per_row.saturating_add(self.cost.row_bytes),
        };
        self.plan = Some(self.budget.plan(estimate.total_rows, bytes_per_row)?);
        Ok(())
    }

    fn choose_size(&mut self) -> Result<(), L2dError> {
        if self.target_rows == 0
            && let Some(plan) = &mut self.plan
        {
            self.target_rows = self.budget.next_batch_rows(plan, self.rows_done)?;
        }
        Ok(())
    }
}
