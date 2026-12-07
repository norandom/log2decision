//! What the service keeps between calls: committed snapshots, selections and views,
//! and the table of jobs with their idempotency keys.

use std::path::PathBuf;
use std::sync::Arc;

use l2d_core::{ArchiveSummary, L2dError, ZipInputSettings};

use super::membership::{State, States, Tally};
use super::tables::{BLOCK_ROWS, Scores};
use super::wire::Fault;
use crate::scope::Scope;

mod jobs;
mod producer;
mod registry;
mod runs;
mod shared;

pub(crate) use jobs::{Job, JobState, Jobs, Keyed, MAX_KEY_BYTES, Progress, Task};
pub(crate) use producer::{Judged, Origin, Producer};
pub(crate) use registry::Registry;
pub(crate) use runs::{
    Batch, Judgment, MAX_BATCH_SUBMISSIONS, MAX_BATCHES, OUTCOMES, Refinement, Run, RunState,
    Submission,
};
pub(crate) use shared::{Activity, Shared, WORK_COUNTERS, disclosable};

/// An open source: the scope of task 1.1 with what reading it again needs.
pub(crate) struct Snapshot {
    pub handle: String,
    pub scope: Scope,
    /// The reader's summary: the entry paths a locator names, and what was skipped.
    pub summary: ArchiveSummary,
    pub path: PathBuf,
    pub zip: ZipInputSettings,
    /// Whether the host declared the source a public fixture.
    pub public: bool,
    /// The result of the open that made it, as it was returned.
    pub result: String,
    /// What the snapshot keeps in memory; held in the budget while it lives.
    pub held: u64,
    /// For a snapshot reopened from a receipt: the receipt and what it retained. Its
    /// relation holds the retained originals only and its source is not read.
    pub retained: Option<Retained>,
}

/// What a snapshot reopened from a receipt is: the receipt, the snapshot it was
/// saved from and that snapshot's denominators.
pub(crate) struct Retained {
    pub receipt: String,
    pub origin: String,
    pub origin_originals: u64,
    pub origin_occurrences: u64,
    /// The registered source an excerpt reads (task 3.2): `ref NAME` or `path`, when
    /// the host registers the source the receipt names. The read checks the archive's
    /// SHA-256 against the receipt's before it uses a byte.
    pub attached: Option<String>,
}

/// The refusal of an excerpt of a snapshot reopened from a receipt whose source this
/// host does not register.
pub(crate) fn excerpt_source(snapshot: &Snapshot) -> Result<(), Fault> {
    match &snapshot.retained {
        Some(retained) if retained.attached.is_none() => Err(Fault::new(
            "source_not_retained",
            format!(
                "an excerpt reads the source, and `{}` was reopened from the receipt `{}`, \
                 whose source this host does not register; register it under the name the \
                 receipt states (`source.ref` of the reopen result) and reopen the receipt",
                snapshot.handle, retained.receipt
            ),
        )),
        _ => Ok(()),
    }
}

/// The refusal of an operation that reads the source or a host file of a snapshot
/// reopened from a receipt: the receipt retains no source text.
pub(crate) fn source_not_retained(snapshot: &Snapshot, what: &str) -> Result<(), Fault> {
    match &snapshot.retained {
        None => Ok(()),
        Some(retained) => Err(Fault::new(
            "source_not_retained",
            format!(
                "{what} reads the source or a file of the host, and `{}` was reopened from the \
                 receipt `{}`, which retains record IDs, memberships, scores and allocations \
                 but no source text; compose, allocate, inspect and save it, or open the source \
                 and replay the receipt's recipe",
                snapshot.handle, retained.receipt
            ),
        )),
    }
}

impl Snapshot {
    pub fn content_sha256(&self) -> &str {
        match self.scope.source() {
            l2d_core::MarkedSource::Input(input) => &input.content_sha256,
            l2d_core::MarkedSource::Store(store) => &store.content_sha256,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum SetKind {
    Selection,
    View,
    /// A final work set: one review budget allocated once.
    Final,
}

impl SetKind {
    pub fn name(self) -> &'static str {
        match self {
            SetKind::Selection => "selection",
            SetKind::View => "view",
            SetKind::Final => "final",
        }
    }

    pub fn parse(name: &str) -> Option<Self> {
        match name {
            "selection" => Some(SetKind::Selection),
            "view" => Some(SetKind::View),
            "final" => Some(SetKind::Final),
            _ => None,
        }
    }

    /// What the handle of a set of this kind starts with, before its '-'.
    pub fn prefix(self) -> &'static str {
        match self {
            SetKind::Selection => "set",
            SetKind::View => "view",
            SetKind::Final => "final",
        }
    }
}

/// An immutable selection or candidate view: the membership of every original of its
/// snapshot, within the population it was made in.
pub(crate) struct Set {
    pub handle: String,
    pub kind: SetKind,
    pub snapshot: Arc<Snapshot>,
    /// The population it was evaluated in; `None` is the whole snapshot.
    pub parent: Option<Arc<Set>>,
    pub states: States,
    /// For a score set: the score of every evaluated row of the relation; NaN where
    /// there is none. A set derived from the scores of another set of the same scorer
    /// revision shares its table, which then also holds scores outside this set's
    /// parent; they are read only for members of the parent.
    pub scores: Option<Arc<Scores>>,
    /// Whether this set made its scores, and so holds them.
    pub owns_scores: bool,
    pub producer: Producer,
    /// Originals and occurrences by state, among the members of the parent.
    pub tally: Tally,
    /// A digest of the membership, whatever order the rows were read in.
    pub revision: String,
    /// The result of the call that made it, as it was returned.
    pub result: String,
    /// What it held when it was committed. A move of its tables to disk releases their
    /// memory from what the service holds ([`super::relocate`]), not from this figure.
    pub held: u64,
    /// The sets it was composed or allocated from: the named sets of a view's
    /// expression, and those of an allocation with the score sets its pools order by.
    /// Empty for a selection, whose scope is `parent`.
    pub inputs: Vec<Arc<Set>>,
    /// For a final work set: the allocation.
    pub allocation: Option<Arc<super::allocate::Allocation>>,
}

impl Set {
    /// What the set's own tables take in the work directory; a table it shares with
    /// the set it was derived from is that set's.
    pub fn disk_bytes(&self) -> u64 {
        self.states.disk_bytes()
            + self
                .scores
                .as_ref()
                .filter(|_| self.owns_scores)
                .map_or(0, |scores| scores.disk_bytes())
    }
}

/// A population a producer or an expression is evaluated in.
#[derive(Clone)]
pub(crate) enum Population {
    All(Arc<Snapshot>),
    Of(Arc<Set>),
}

impl Population {
    pub fn snapshot(&self) -> &Arc<Snapshot> {
        match self {
            Population::All(snapshot) => snapshot,
            Population::Of(set) => &set.snapshot,
        }
    }

    pub fn handle(&self) -> &str {
        match self {
            Population::All(snapshot) => &snapshot.handle,
            Population::Of(set) => &set.handle,
        }
    }

    pub fn kind(&self) -> &'static str {
        match self {
            Population::All(_) => "snapshot",
            Population::Of(set) => set.kind.name(),
        }
    }

    pub fn revision(&self) -> &str {
        match self {
            Population::All(snapshot) => &snapshot.scope.binding().relation,
            Population::Of(set) => &set.revision,
        }
    }

    pub fn state(&self, row: u64) -> Result<State, L2dError> {
        match self {
            Population::All(_) => Ok(State::In),
            Population::Of(set) => set.states.get(row),
        }
    }

    /// The codes of the block of rows that starts at `first`, as
    /// [`States::read_block`] gives them: every row in for a whole snapshot.
    pub fn read_block(&self, first: u64, out: &mut [u8]) -> Result<usize, L2dError> {
        match self {
            Population::All(snapshot) => {
                let rows = BLOCK_ROWS.min(snapshot.scope.originals().saturating_sub(first));
                out[..(rows as usize).div_ceil(4)].fill(0b0101_0101);
                Ok(rows as usize)
            }
            Population::Of(set) => set.states.read_block(first, out),
        }
    }

    /// Its members: distinct originals and occurrences.
    pub fn size(&self) -> (u64, u64) {
        match self {
            Population::All(snapshot) => (snapshot.scope.originals(), snapshot.scope.occurrences()),
            Population::Of(set) => set.tally.of(State::In),
        }
    }

    pub fn as_set(&self) -> Option<&Arc<Set>> {
        match self {
            Population::All(_) => None,
            Population::Of(set) => Some(set),
        }
    }
}
