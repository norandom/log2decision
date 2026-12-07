//! The shared triager operations (triager requirements 1.2, 2.1, 2.3, 4.1 to 4.4, 6.1
//! and 6.2): one service that owns snapshots, named sets, views, jobs and disclosure,
//! with the MCP adapter and the CLI adapter of [`crate::mcp`] in front of it.
//!
//! A client opens a source as a snapshot (`triager_open`), derives named sets from a
//! frozen scorer or a filter (`triager_select`), composes them into candidate views
//! with three-valued set algebra (`triager_compose`), reads counts, regions, pages and
//! the evidence of one record (`triager_inspect`), and follows or cancels long calls
//! (`triager_job`). Every call is [`Service::call`] with the tool's name and its
//! arguments as JSON; the result is JSON within the transport limits of the interface
//! contract.
//!
//! # Threads and memory
//!
//! Operations that read a source or make an artifact run one at a time on a worker
//! thread that owns the [`MemoryBudget`](l2d_core::MemoryBudget); a call waits for its
//! job for the host's inline wait and otherwise returns the job. Reads of committed
//! artifacts run on the calling thread within [`ADAPTER_FIXED_BYTES`], which the service holds in the
//! budget for its whole life: one request of at most [`MAX_REQUEST_BYTES`]
//! and its parsed form, one response and its copies on the way out, at most
//! [`MAX_ROWS`] rows of a page, and the table of at most 64 jobs with their results.
//! What a committed artifact keeps is held in the budget from its commit on.
//!
//! # Tables, reuse and cost
//!
//! The membership and the scores of a set are kept in memory when the budget admits
//! them and in files of the work directory otherwise, or always there when the host
//! says so ([`TablePlacement`]); intersections, differences, region counts and pages
//! read either placement in blocks (requirement 6.2). A prepared set is not computed
//! twice: another rule of a scorer revision is derived from the scores a set keeps,
//! and a filter or membership over a part of a snapshot from the set over the whole
//! of it. Regions, pages and evidence read committed tables only, so they inflate
//! nothing and score nothing (requirement 6.3); the overview states the server's work
//! counters, which such calls leave unchanged, and what the session was returned.
//! Every job states its cost in the counters of the scale gate (requirement 6.4).
//!
//! # Drill-down and recommendations (task 2.1)
//!
//! `triager_refine` binds the project's pattern catalogue, its refinement and its
//! exemplar retrieval to these sets ([`refine`]): the patterns of a filter selection,
//! a split and a merge as new revisions with their parent, a preview that changes
//! nothing, and the neighbours of an exemplar as a selection. A pattern becomes a
//! set through the filter syntax `pattern`. The producer `recommend` makes C
//! ([`recommend`]): the routes of a saved Venn policy report the host registered
//! ([`PolicyRef`]), with the scorer revision the policy depended on, or the judgments
//! a model client submits for issued batches. A recommendation is a suggestion: the
//! service keeps no analyst mark.
//!
//! # Allocation and receipts (task 2.2)
//!
//! `triager_compose` with `mode=allocate` spends one review budget once over named
//! pools and returns a final work set ([`allocate`]); the `state` selector of an
//! expression selects by persisted membership, unknowns included. `triager_save`
//! writes a candidate view or a final work set as a receipt in the host's receipt
//! directory, atomically, and `triager_open` with `receipt` reopens it in this or
//! another server without its source ([`receipt`]).
//!
//! # Field, time and record views (task 3.1)
//!
//! `triager_open` with `projections`, or with `snapshot` and `projections` as an
//! explicit re-scan, reads the source once more and keeps the declared timestamp and
//! field values of every occurrence ([`project`]). `triager_inspect` views `fields` and
//! `histogram` count them for any population, and `triager_refine` actions `field` and
//! `time` drill into a value or a bucket as a child view on the same snapshot
//! ([`facets`]); none of these reads the source. A field or timestamp no projection
//! declares is answered with what is missing, the scan that would provide it and the
//! request that runs it (`projection_missing`).
//!
//! # Scope of this revision
//!
//! Sources are ZIP archives. A selection is a score, a filter, a membership file the
//! host registered ([`MembershipRef`]), a pattern, a neighbourhood or a
//! recommendation. Lineage views, the refine action `region` and inference by a
//! generative model on the host (`recommend` with the method `local_model`) are refused
//! by name (`unsupported_operation`); they belong to later tasks of the plan or need a
//! provider this build does not have. A snapshot reopened from a receipt has no source:
//! what reads one is refused (`source_not_retained`).

mod allocate;
mod args;
mod call_compose;
mod call_inspect;
mod call_job;
mod call_open;
mod call_recommend;
mod call_refine;
mod call_select;
mod facets;
mod host;
mod inspect;
mod lifecycle;
mod membership;
mod ops;
mod process;
mod project;
mod receipt;
mod recommend;
mod refine;
mod relocate;
mod schema;
mod state;
mod tables;
mod wire;

use std::sync::atomic::Ordering;
use std::sync::{Arc, Mutex, MutexGuard};
use std::thread::JoinHandle;

use l2d_core::L2dError;
use l2d_core::memory::MemoryUsage;
use serde_json::Value;

use state::{Registry, Shared, Task};
use wire::Fault;

pub use host::{
    DisclosureProfile, EncoderSource, Encoders, FrozenScorer, HostConfig, MembershipRef,
    PatternLimits, PolicyRef, ScorerIdentity, ScorerSource, SourceRef,
};
pub use tables::TablePlacement;
pub use wire::{
    DEFAULT_ROWS, MAX_EXCERPT_BYTES, MAX_MESSAGE_BYTES, MAX_REQUEST_BYTES, MAX_RESULT_BYTES,
    MAX_ROWS, reply_error, transport_bytes,
};

use args::{Args, canonical_fields};

/// What the service holds in the budget for the threads that call it: see the module
/// description.
pub const ADAPTER_FIXED_BYTES: u64 = 4 * 1024 * 1024;

/// The blocks a call reads committed tables through are a small part of that share.
const _: () = assert!(inspect::READ_BLOCK_BYTES * 16 <= ADAPTER_FIXED_BYTES);
/// And so is the block an evidence result lists the occurrences of a record through.
const _: () = assert!(facets::LISTING_BYTES * 16 <= ADAPTER_FIXED_BYTES);

/// The most bytes the entry patterns of one open take together.
pub const MAX_ENTRY_PATTERN_BYTES: usize = 1024;
/// The most the entry patterns may take of a tool result, in both its forms. With
/// it, 24 reasons of 200 bytes and a source path of 320 bytes, the result of an open
/// stays below the response limit.
const ENTRY_ECHO_TRANSPORT_BYTES: usize = 4 * 1024;

/// The tools this revision serves, in the order they are listed.
pub const TOOLS: [&str; 7] = [
    "triager_open",
    "triager_select",
    "triager_refine",
    "triager_compose",
    "triager_inspect",
    "triager_save",
    "triager_job",
];
/// Tools of the interface contract that later tasks deliver: none are left.
const LATER_TOOLS: [(&str, &str); 0] = [];

/// The result of one call: JSON, and whether it is an error result.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Reply {
    pub json: String,
    pub is_error: bool,
}

impl Reply {
    fn ok(json: String) -> Self {
        Self {
            json,
            is_error: false,
        }
    }

    fn fault(fault: &Fault) -> Self {
        Self {
            json: fault.payload(),
            is_error: true,
        }
    }
}

/// The service: see the module description.
pub struct Service {
    shared: Arc<Shared>,
    worker: Option<JoinHandle<()>>,
    made_root: bool,
}

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(|held| held.into_inner())
}

impl Service {
    /// The accounting handle of the service's budget.
    pub fn usage(&self) -> MemoryUsage {
        self.shared.usage.clone()
    }

    /// What the service holds in the budget between jobs: the adapter's share and
    /// what every committed artifact keeps.
    pub fn held_bytes(&self) -> u64 {
        self.shared.held.load(Ordering::Relaxed)
    }

    /// The tools with their input and output schemas, as `tools/list` returns them.
    pub fn tools() -> Value {
        schema::tools()
    }

    /// The recipe of the receipt `receipt` in the host's receipt directory: a reader
    /// at its first tool call and the number of calls, which are request lines as
    /// [`crate::mcp::run_requests`] takes them. What precedes them is passed over
    /// without being kept beyond one buffer.
    pub fn recipe(
        &self,
        receipt: &str,
    ) -> Result<(std::io::BufReader<std::fs::File>, usize), L2dError> {
        receipt::recipe_of(&self.shared.config, receipt).map_err(L2dError::from)
    }

    /// Whether `tool` is a tool of the interface contract, served or refused by name.
    pub fn knows(tool: &str) -> bool {
        TOOLS.contains(&tool) || LATER_TOOLS.iter().any(|(name, _)| *name == tool)
    }

    /// Runs one tool call. The arguments are validated before anything is scheduled;
    /// a call that starts a job waits for it as long as the host configured.
    pub fn call(&self, tool: &str, args: &Value) -> Reply {
        let activity = &self.shared.activity;
        let reply = match self.dispatch(tool, args) {
            Ok(reply) => reply,
            Err(fault) => {
                if fault.code == "unsupported_operation" {
                    activity.unsupported.fetch_add(1, Ordering::Relaxed);
                }
                Reply::fault(&fault)
            }
        };
        // What the session was returned, counted the way the response limit is.
        activity.calls.fetch_add(1, Ordering::Relaxed);
        activity
            .bytes_returned
            .fetch_add(transport_bytes(&reply.json) as u64, Ordering::Relaxed);
        reply
    }

    fn dispatch(&self, tool: &str, args: &Value) -> Result<Reply, Fault> {
        if let Some((name, what)) = LATER_TOOLS.iter().find(|(name, _)| *name == tool) {
            return Err(Fault::unsupported(format!(
                "`{name}` is not served by this revision: {what}"
            )));
        }
        if !TOOLS.contains(&tool) {
            return Err(Fault::new(
                "unknown_tool",
                format!("`{}` is no triager tool", wire::clip(tool, 64).0),
            ));
        }
        let args = Args::new(args)?;
        match tool {
            "triager_open" => {
                let (task, key) = self.parse_open(&args)?;
                self.start_job("triager_open", task, key)
            }
            "triager_save" => {
                let (task, key) = self.parse_save(&args)?;
                self.start_job("triager_save", Task::Save(task), key)
            }
            "triager_select" => {
                let (task, key) = self.parse_select(&args)?;
                self.start_job("triager_select", task, key)
            }
            "triager_refine" => {
                let (task, key) = self.parse_refine(&args)?;
                self.start_job("triager_refine", task, key)
            }
            "triager_compose" => {
                let (task, key) = self.parse_compose(&args)?;
                self.start_job("triager_compose", task, key)
            }
            "triager_inspect" => self.inspect(&args),
            _ => self.job(&args),
        }
    }

    fn registry(&self) -> std::sync::RwLockReadGuard<'_, Registry> {
        ops::registry(&self.shared)
    }
}
