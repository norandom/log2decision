//! Describe memory use and batch
//! plans for command reports.

use super::{BatchPlan, Serialize, Write, human_bytes, io};

/// One step of a command and the memory it worked with.
#[derive(Debug, Clone, Serialize)]
pub struct Operation {
    /// `read`, `fit`, `score`, `held_out_check`, `calibrate` or `triage`.
    pub operation: &'static str,
    /// What the step went through: records for `read`, logs otherwise.
    pub rows: u64,
    /// The batches of a step that works in batches: what was observed and chosen, the
    /// changes of the batch size, and the smallest and largest batch size chosen. The
    /// sizes are upper bounds on a batch (`batch_rows`, `min_rows_used`,
    /// `max_rows_used`): an input of fewer rows fills one batch of that many rows at
    /// most, and `rows` says how many there were.
    pub batches: Option<BatchPlan>,
    /// The estimate of a step that needs its whole dataset at once, in bytes.
    pub whole_dataset_bytes: Option<u64>,
    /// For the read of a zip archive: how many entries were read at once (task 1.19).
    /// Not in the output of other steps.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub entries_at_once: Option<usize>,
}

impl Operation {
    pub fn batches(operation: &'static str, rows: u64, plan: BatchPlan) -> Self {
        Self {
            operation,
            rows,
            batches: Some(plan),
            whole_dataset_bytes: None,
            entries_at_once: None,
        }
    }

    pub fn whole(operation: &'static str, rows: u64, bytes: u64) -> Self {
        Self {
            operation,
            rows,
            batches: None,
            whole_dataset_bytes: Some(bytes),
            entries_at_once: None,
        }
    }

    /// The read of a zip archive whose entries were read `count` at once.
    pub fn with_entries_at_once(mut self, count: usize) -> Self {
        self.entries_at_once = Some(count);
        self
    }

    fn label(&self) -> &'static str {
        match self.operation {
            "read" => "reading the input",
            "fit" => "fitting",
            "score" => "scoring",
            "held_out_check" => "held-out check",
            "calibrate" => "calibrating",
            other => other,
        }
    }

    /// What the rows of the step are called.
    fn unit(&self) -> &'static str {
        match self.operation {
            "read" => "records",
            _ => "logs",
        }
    }
}

/// The batches of a step on one line. The batch size is an upper bound, and is worded
/// as one: an input of 64 rows in "batches of at most 65536 rows" is one batch of 64.
fn batches_text(rows: u64, unit: &str, plan: &BatchPlan) -> String {
    let chosen = if plan.overridden {
        "set by the analyst"
    } else {
        "chosen from the free memory"
    };
    let changes = match plan.changes.len() {
        0 => "the batch size did not change".to_string(),
        count => format!(
            "the batch size changed {count} time{} ({}), smallest {} rows, largest {} rows",
            if count == 1 { "" } else { "s" },
            plan.changes
                .iter()
                .map(ToString::to_string)
                .collect::<Vec<_>>()
                .join("; "),
            plan.min_rows_used,
            plan.max_rows_used
        ),
    };
    format!(
        "{rows} {unit} in batches of at most {} rows ({chosen}), estimated {} bytes per row; \
         {changes}",
        plan.batch_rows, plan.bytes_per_row
    )
}

/// What a command reports about memory: the `memory` object of the JSON output.
#[derive(Debug, Clone, Serialize)]
pub struct MemoryReport {
    /// The free physical memory observed before anything was read.
    pub free_bytes: u64,
    /// The memory limit applied.
    pub limit_bytes: u64,
    /// Peak of the conservative estimates counted by the budget, including baseline.
    pub counted_peak_bytes: u64,
    pub spilled: bool,
    /// Free memory below this halves the next batch.
    pub reserve_bytes: u64,
    /// The share of the free memory used as the limit; `null` with `--memory-limit`.
    pub limit_share: Option<f32>,
    /// Whether the limit share was lowered from its default to what `--reserve-share`
    /// leaves of 1.
    pub limit_share_adjusted: bool,
    /// The share of the free memory kept as the reserve.
    pub reserve_share: f32,
    /// Whether the reserve share was lowered from its default to what `--memory-share`
    /// leaves of 1.
    pub reserve_share_adjusted: bool,
    pub limit_set_by_analyst: bool,
    /// The steps of the command, in order.
    pub operations: Vec<Operation>,
}

impl MemoryReport {
    /// The text form: one line for what was observed and applied, one per step.
    pub fn write_text(&self, out: &mut impl Write) -> io::Result<()> {
        let limit = match self.limit_share {
            Some(share) if self.limit_share_adjusted => format!(
                "share {share} of the free memory, lowered from the default {} to what \
                 --reserve-share leaves of 1",
                l2d_core::memory::DEFAULT_FREE_SHARE
            ),
            Some(share) => format!("share {share} of the free memory"),
            None => "set with --memory-limit".to_string(),
        };
        let reserve = if self.reserve_share_adjusted {
            format!(
                "share {}, lowered from the default {} to what --memory-share leaves of 1",
                self.reserve_share,
                l2d_core::memory::DEFAULT_RESERVE_SHARE
            )
        } else {
            format!("share {}", self.reserve_share)
        };
        writeln!(
            out,
            "memory: free memory {}, memory limit {} ({limit}), reserve {} ({reserve})",
            human_bytes(self.free_bytes),
            human_bytes(self.limit_bytes),
            human_bytes(self.reserve_bytes),
        )?;
        for operation in &self.operations {
            match (&operation.batches, operation.whole_dataset_bytes) {
                (Some(plan), _) => writeln!(
                    out,
                    "  {}: {}{}",
                    operation.label(),
                    batches_text(operation.rows, operation.unit(), plan),
                    match operation.entries_at_once {
                        Some(1) => "; one entry read at a time".to_string(),
                        Some(count) => format!("; {count} entries read at once"),
                        None => String::new(),
                    }
                )?,
                (None, Some(bytes)) => writeln!(
                    out,
                    "  {}: the whole dataset at once ({} {}), estimated {} ({bytes} bytes)",
                    operation.label(),
                    operation.rows,
                    operation.unit(),
                    human_bytes(bytes),
                )?,
                (None, None) => {}
            }
        }
        Ok(())
    }
}
