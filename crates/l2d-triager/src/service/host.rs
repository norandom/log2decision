//! What the host configures the service with: the disclosure profile, the sources,
//! memberships and policies it registered, and the scorers and encoders it provides.

use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

use l2d_core::resource::BusyChoice;
use l2d_core::{L2dError, LogsFrame, MemoryBudget};

use super::TablePlacement;
use crate::scope::IndexPlacement;

/// Who may be shown raw evidence. It belongs to the host: no tool argument names it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DisclosureProfile {
    /// The client is the approved local analyst or a local model: evidence of every
    /// allowed source may be shown.
    PrivateLocal,
    /// The client is a hosted development agent: only sources the host declared
    /// public fixtures are opened, and excerpts count against a session allowance.
    PublicDevelopment,
}

impl DisclosureProfile {
    pub fn name(self) -> &'static str {
        match self {
            DisclosureProfile::PrivateLocal => "private_local",
            DisclosureProfile::PublicDevelopment => "public_development",
        }
    }
}

/// A source the host registered under a name.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SourceRef {
    pub name: String,
    /// The archive, in the spelling the reader is given.
    pub path: PathBuf,
    /// Whether the host declares it a public fixture.
    pub public_fixture: bool,
}

/// A membership file the host registered under a name: JSON lines, one object
/// `{"id": RECORD, "state": "in" | "out" | "abstain"}` per assessed record, at most 128
/// bytes a line. A record the file does not name was not assessed. A selection names
/// it as `{"kind": "membership", "ref": NAME}`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MembershipRef {
    pub name: String,
    pub path: PathBuf,
}

/// What the host configures; nothing of it can be changed through a tool argument.
#[derive(Debug, Clone)]
pub struct HostConfig {
    /// The identity of the project: handles are bound to it.
    pub project: String,
    /// The directory the service writes into: absent or empty. Snapshots keep their
    /// relation there when it does not fit the memory, and reads spill there.
    pub work_root: PathBuf,
    pub sources: Vec<SourceRef>,
    /// Directories below which a client may name an archive by its path. Such a
    /// source is private.
    pub allowed_roots: Vec<PathBuf>,
    pub profile: DisclosureProfile,
    /// Under [`DisclosureProfile::PublicDevelopment`]: the excerpt bytes one session
    /// may be shown.
    pub evidence_allowance_bytes: u64,
    /// How long a job-starting call waits for its job before it returns the job;
    /// `None` waits for the end.
    pub inline_wait: Option<Duration>,
    /// Whether a job waits for a busy host or is refused with the holder.
    pub busy: BusyChoice,
    /// The most distinct texts deduplication keeps in memory before it goes on on
    /// disk; `None` leaves that to the memory limit.
    pub dedup_set_texts: Option<u64>,
    pub index: IndexPlacement,
    /// Where selections and views keep their membership and scores.
    pub tables: TablePlacement,
    /// The membership files a selection may name.
    pub memberships: Vec<MembershipRef>,
    /// The free disk space to compare with in place of the operating system's figure.
    pub free_disk_bytes: Option<u64>,
    /// The saved Venn policy reports a recommendation may name.
    pub policies: Vec<PolicyRef>,
    /// The limits of a pattern catalogue, as `l2d discover search` takes them.
    pub patterns: PatternLimits,
    /// The encoder of the neighbour method `vector`; without one that method is
    /// refused by name.
    pub encoder: Option<Encoders>,
    /// The directory receipts are saved in and reopened from; without one,
    /// `triager_save` and reopening a receipt are refused.
    pub receipts: Option<PathBuf>,
}

impl HostConfig {
    /// The neighbour methods this host serves.
    pub(crate) fn neighbour_methods(&self) -> Vec<&'static str> {
        match self.encoder {
            Some(_) => vec!["character_trigram", "vector"],
            None => vec!["character_trigram"],
        }
    }
}

/// The limits of the pattern catalogue `triager_refine` builds: the most patterns,
/// and the most bytes of a text that is grouped. They are part of what a refinement
/// revision binds, and the catalogue reserves memory for all of them before it reads.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PatternLimits {
    pub max_patterns: usize,
    pub max_text_bytes: usize,
}

impl Default for PatternLimits {
    /// The defaults of `l2d discover search`.
    fn default() -> Self {
        Self {
            max_patterns: 256,
            max_text_bytes: 4096,
        }
    }
}

/// A policy report `l2d triage` saved, registered by the host under a name. A
/// recommendation names it as `{"kind": "recommend", "method": "venn", "policy": NAME}`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PolicyRef {
    pub name: String,
    pub path: PathBuf,
}

/// Where the service finds the encoder of a vector neighbour search: the project's
/// exploration encoder, opened on the worker for one search and let go after it.
pub trait EncoderSource: Send + Sync {
    /// What an open session is held at in the budget.
    fn session_bytes(&self) -> u64;
    /// The profile and the method the sessions of this source state of themselves:
    /// part of what a neighbour search is named by, before a session is opened.
    fn profile(&self) -> &str;
    fn method(&self) -> &str {
        "direct-exemplar-cosine"
    }
    /// Opens the encoder, after asking `budget` for what that takes. The service
    /// holds [`EncoderSource::session_bytes`] while it uses the encoder.
    fn open(
        &self,
        budget: &mut MemoryBudget,
    ) -> Result<Box<dyn l2d_decide::exploration::ExplorationEncoder>, L2dError>;
}

/// The encoder source of a host.
#[derive(Clone)]
pub struct Encoders(pub Arc<dyn EncoderSource>);

impl std::fmt::Debug for Encoders {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("Encoders")
    }
}

/// The identity of a frozen scorer: what a score set retains of it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ScorerIdentity {
    pub kind: String,
    pub name: String,
    pub revision: String,
}

/// A loaded scorer whose scores do not change.
pub trait FrozenScorer {
    fn identity(&self) -> ScorerIdentity;
    /// What the loaded scorer keeps in memory.
    fn held_bytes(&self) -> u64;
    /// What scoring a batch takes beside the batch, for texts of up to
    /// `longest_text_bytes`.
    fn scoring_bytes(&self, longest_text_bytes: u64) -> u64;
    /// Appends one score per row of `logs`, in row order, to `out`, whose capacity
    /// holds them. A higher score ranks first.
    fn score(&self, logs: &LogsFrame, out: &mut Vec<f32>) -> Result<(), L2dError>;
}

/// Where the service finds the scorer a request names.
pub trait ScorerSource: Send {
    /// Loads the scorer `model`, after asking `budget` for what the load takes. The
    /// service holds [`FrozenScorer::held_bytes`] while it uses the scorer.
    fn load(
        &self,
        model: &str,
        budget: &mut MemoryBudget,
    ) -> Result<Box<dyn FrozenScorer>, L2dError>;
}
