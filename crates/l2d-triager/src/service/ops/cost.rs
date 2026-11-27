//! What an operation costs, what it ends with and what it commits.

use std::sync::Arc;
use std::time::Instant;

use serde_json::{Map, Value, json};

use super::super::state::{Refinement, Run, Set, Snapshot};
use super::{ScanCost, Worker};

/// The counters every job states (performance.md, "For each job report"): what was
/// read, inflated, scored and reused, what went to disk, how long it took and what it
/// was admitted. A counter that does not apply to a job is 0; one that this host
/// cannot observe is null and named in `unavailable`.
///
/// The two memory peaks are the server's, not the job's: `server_counted_peak_bytes`
/// is the highest figure the one budget of the server has admitted since it started,
/// and `server_process_peak_bytes` the peak working set of the process. A job that
/// stays below an earlier job's peak repeats that peak; the limit both are compared
/// with is `memory_limit_bytes`.
pub(crate) struct Cost {
    pub(super) fields: Map<String, Value>,
    started: Instant,
}

impl Cost {
    pub fn new(started: Instant) -> Self {
        let mut fields = Map::new();
        for counter in [
            "archive_scans",
            "bytes_packed",
            "bytes_unpacked",
            "entries_read",
            "entries_skipped",
            "records_scanned",
            "records_skipped",
            "accepted_occurrences",
            "distinct_originals",
            "candidates",
            "output",
            "rows_scored",
            "rows_encoded",
            "genai_rows_submitted",
            "index_rows_read",
            "spilled_bytes",
            "spilled_records",
            "disk_bytes",
            "disk_peak_bytes",
        ] {
            fields.insert(counter.into(), json!(0));
        }
        fields.insert("reused".into(), Value::Null);
        fields.insert("dedup_on_disk".into(), json!(false));
        fields.insert("tables_on_disk".into(), json!(false));
        Self { fields, started }
    }

    pub fn set(&mut self, counter: &str, value: impl Into<Value>) -> &mut Self {
        self.fields.insert(counter.into(), value.into());
        self
    }

    /// What one read of a source cost.
    pub(crate) fn scanned(&mut self, scan: &ScanCost) -> &mut Self {
        self.set("archive_scans", 1)
            .set("bytes_packed", scan.packed)
            .set("bytes_unpacked", scan.unpacked)
            .set("entries_read", scan.entries_read)
            .set("entries_skipped", scan.entries_skipped)
            .set("entries_at_once", scan.entries_at_once)
            .set("records_scanned", scan.records)
            .set("records_skipped", scan.skipped)
            .set("accepted_occurrences", scan.records - scan.skipped)
            .set("distinct_originals", scan.distinct)
            .set("dedup_on_disk", scan.dedup.is_some())
            .set(
                "spilled_bytes",
                scan.dedup.map_or(0, |dedup| dedup.spilled_bytes),
            )
            .set(
                "spilled_records",
                scan.dedup.map_or(0, |dedup| dedup.spilled_records),
            )
    }

    /// The counters with the time, the wait and the memory of the job that ends here.
    pub fn finish(mut self, worker: &Worker<'_>) -> Value {
        let report = worker.shared.usage.report();
        let peak = super::process::peak_bytes();
        self.set("elapsed_ms", self.started.elapsed().as_millis() as u64)
            .set("queue_ms", worker.queue_ms)
            .set("memory_limit_bytes", report.memory_limit_bytes)
            .set("server_counted_peak_bytes", report.counted_peak_bytes)
            .set("server_process_peak_bytes", peak)
            .set(
                "unavailable",
                if peak.is_some() {
                    json!([])
                } else {
                    json!(["server_process_peak_bytes"])
                },
            )
            .set("response_bytes", 0);
        if let Some(moved) = worker.moved {
            // What was moved to disk to make room before the job ran again.
            self.set("moved_to_disk", moved.describe(worker.shared));
        }
        Value::Object(self.fields)
    }
}

/// What an operation ends with.
pub(crate) struct Done {
    /// The result as it is returned and replayed.
    pub result: String,
    pub commit: Option<Commit>,
}

pub(crate) enum Commit {
    Snapshot(Arc<Snapshot>),
    Set(Arc<Set>),
    Refinement(Arc<Refinement>),
    /// A run that issued a batch or took a submission: it is registered under
    /// `handles` (its own when it is new, and that of a new batch), it keeps `grown`
    /// bytes more, and `set` is what was collected from it.
    Run {
        run: Arc<Run>,
        handles: Vec<String>,
        grown: u64,
        set: Option<Arc<Set>>,
    },
    /// A snapshot reopened from a receipt with every set it retained, committed as one.
    Reopened {
        snapshot: Arc<Snapshot>,
        sets: Vec<Arc<Set>>,
    },
    /// An occurrence projection, with the snapshot an open in the same job made.
    Projection {
        snapshot: Option<Arc<Snapshot>>,
        projection: Arc<super::project::Projection>,
    },
}

impl Commit {
    /// What the commit adds to what the service holds between jobs.
    pub fn held(&self) -> u64 {
        match self {
            Commit::Snapshot(snapshot) => snapshot.held,
            Commit::Set(set) => set.held,
            Commit::Refinement(refinement) => refinement.held,
            Commit::Run { grown, set, .. } => {
                grown.saturating_add(set.as_ref().map_or(0, |set| set.held))
            }
            Commit::Reopened { snapshot, sets } => sets
                .iter()
                .fold(snapshot.held, |held, set| held.saturating_add(set.held)),
            Commit::Projection {
                snapshot,
                projection,
            } => snapshot
                .as_ref()
                .map_or(0, |snapshot| snapshot.held)
                .saturating_add(projection.held),
        }
    }

    /// Registers what was made.
    pub fn register(self, registry: &mut super::state::Registry) {
        match self {
            Commit::Snapshot(snapshot) => registry.insert_snapshot(snapshot),
            Commit::Set(set) => registry.insert_set(set),
            Commit::Reopened { snapshot, sets } => {
                registry.insert_snapshot(snapshot);
                for set in sets {
                    registry.insert_set(set);
                }
            }
            Commit::Refinement(refinement) => registry.insert_refinement(refinement),
            Commit::Projection {
                snapshot,
                projection,
            } => {
                if let Some(snapshot) = snapshot {
                    registry.insert_snapshot(snapshot);
                }
                registry.insert_projection(projection);
            }
            Commit::Run {
                run, handles, set, ..
            } => {
                for handle in handles {
                    registry.insert_run(handle, run.clone());
                }
                if let Some(set) = set {
                    registry.insert_set(set);
                }
            }
        }
    }
}
