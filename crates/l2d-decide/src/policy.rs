//! Explicit development-selected Vector Decision Model routing. No qualified defaults.
mod apply;
mod saved;
mod slots;

use crate::ScorerKind;
use crate::close_enough::{CloseEnough, ReachSettings};
use l2d_core::resource::{ResourceGuard, busy_choice};
use l2d_core::{L2dError, MemoryBudget};
use serde::{Deserialize, Serialize};
use std::io::Write;
use std::path::Path;

pub use apply::{PolicySource, triage_policy};
pub use slots::audit_key;

use slots::allocate;

/// Global conflict/deselection exclusion and original deduplication BEFORE top-k;
/// labelled and assumed-background pools have independent caps. No later filter.
pub const ELIGIBILITY: &str = "close-enough-originals-labelled-and-separate-background-v1";
pub const ALLOCATION: &str = "reserved-no-reassignment-general-priority-fnv1a-audit-v1";
/// Applies when the policy states `unsupported_slots`: unsupported records have their
/// own reservation and `unknown_slots` is reserved for disagreements alone.
pub const ALLOCATION_SEPARATE_UNSUPPORTED: &str =
    "reserved-unsupported-and-conflict-no-reassignment-general-priority-fnv1a-audit-v2";
const OVERHEAD: u64 = 1024 * 1024;
const QUALIFICATION: &str = "Exploratory; qualification incomplete. Policy mechanics and local support do not establish deployment quality.";

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum Queue {
    Investigate,
    Review,
    LowPriority,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum Reason {
    Unsupported,
    Disagreement,
    HighCorroborated,
    LowCorroborated,
    Uncertain,
}

impl Reason {
    fn explanation(self, vector: Option<&CloseEnough>) -> &str {
        match self {
            Self::Unsupported => vector
                .and_then(|v| v.reason.as_deref())
                .unwrap_or("incompatible exploration profile; actionable ratio withheld"),
            Self::Disagreement => {
                "supported labels conflict with each other or with the configured score band"
            }
            Self::HighCorroborated => {
                "high saved character score corroborated by explicit bad-labelled originals"
            }
            Self::LowCorroborated => {
                "low saved character score corroborated by explicit good-labelled originals"
            }
            Self::Uncertain => {
                "neither corroborated score band applies, or required compatible calibration is absent"
            }
        }
    }
}

/// Every value is supplied by the caller; these are not operational defaults.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TriagePolicy {
    pub version: String,
    pub selection_provenance: String,
    pub low: f32,
    pub high: f32,
    pub corroboration: usize,
    pub reach: ReachSettings,
    pub require_calibration: bool,
    pub review_budget: usize,
    /// Shared by unsupported and disagreeing records, or reserved for disagreements
    /// alone when `unsupported_slots` is stated.
    pub unknown_slots: usize,
    /// A separate reservation for unsupported records. Absent in policies written
    /// before it existed; those keep the shared reservation and their saved form.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub unsupported_slots: Option<usize>,
    pub audit_slots: usize,
    pub audit_seed: u64,
}

/// What routing reads from one record's evidence.
#[derive(Debug, Clone, Copy)]
struct Facts {
    ratio: Option<f32>,
    /// Within reach with enough labelled support, under the expected profile.
    supported: bool,
    bad: bool,
    good: bool,
    calibrated: bool,
}

fn refused(reason: impl Into<String>) -> L2dError {
    L2dError::Refused {
        reason: reason.into(),
    }
}

impl TriagePolicy {
    pub fn validate(&self) -> Result<(), L2dError> {
        if self.version.trim().is_empty()
            || self.selection_provenance.trim().is_empty()
            || !self.low.is_finite()
            || !self.high.is_finite()
            || self.low < 0.0
            || self.high > 1.0
            || self.low >= self.high
            || self.corroboration == 0
            || self.corroboration > self.reach.top_k
            || !self.reach.radius.is_finite()
            || !(0.0..=2.0).contains(&self.reach.radius)
            || self.reach.top_k == 0
            || self.reach.top_k > 10000
            || self.reach.minimum_labelled_support == 0
            || self.reach.minimum_labelled_support > self.reach.top_k
            || self.reach.expected_profile.trim().is_empty()
            || self.unknown_slots == 0
            || self.audit_slots == 0
            || self.unsupported_slots == Some(0)
            || self
                .unknown_slots
                .checked_add(self.audit_slots)
                .and_then(|n| n.checked_add(self.unsupported_slots.unwrap_or(0)))
                .is_none_or(|n| n > self.review_budget)
        {
            return Err(refused(
                "invalid explicit triage policy: versions, thresholds, support, reach and positive reserved allocations within the review budget are required, including any stated unsupported capacity",
            ));
        }
        Ok(())
    }

    /// The allocation revision this policy selects.
    pub fn allocation_rule(&self) -> &'static str {
        match self.unsupported_slots {
            None => ALLOCATION,
            Some(_) => ALLOCATION_SEPARATE_UNSUPPORTED,
        }
    }

    /// Only the saved character scorer ratio is actionable; distances are not scores.
    fn route(&self, evidence: &CloseEnough) -> (Queue, Reason) {
        self.route_facts(Facts {
            ratio: evidence.ratio,
            supported: evidence.close_enough && evidence.profile == self.reach.expected_profile,
            bad: evidence.bad.count >= self.corroboration,
            good: evidence.good.count >= self.corroboration,
            calibrated: evidence.calibrated.is_some(),
        })
    }

    fn route_facts(&self, facts: Facts) -> (Queue, Reason) {
        let Some(ratio) = facts
            .ratio
            .filter(|r| r.is_finite() && (0.0..=1.0).contains(r))
        else {
            return (Queue::Review, Reason::Unsupported);
        };
        if !facts.supported {
            return (Queue::Review, Reason::Unsupported);
        }
        let Facts { bad, good, .. } = facts;
        if (bad && good) || (bad && ratio <= self.low) || (good && ratio >= self.high) {
            return (Queue::Review, Reason::Disagreement);
        }
        if self.require_calibration && !facts.calibrated {
            return (Queue::Review, Reason::Uncertain);
        }
        if ratio >= self.high && bad {
            (Queue::Investigate, Reason::HighCorroborated)
        } else if ratio <= self.low && good {
            (Queue::LowPriority, Reason::LowCorroborated)
        } else {
            (Queue::Review, Reason::Uncertain)
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PolicyInput {
    /// Stable original-record identity; duplicates are refused, never silently merged.
    pub id: String,
    pub text: String,
    /// Real endpoint key, not a pattern ID. Unknown is None.
    pub group: Option<String>,
}

#[derive(Debug, Serialize, Deserialize)]
pub struct ScoreEvidence {
    pub kind: ScorerKind,
    pub revision: String,
    pub comparison_class_assumed: bool,
    /// Always preserved, including unsupported cases; never used for queue ordering.
    pub diagnostic_ratio: f32,
    /// None when local evidence is unsupported.
    pub actionable_ratio: Option<f32>,
}

#[derive(Debug, Serialize, Deserialize)]
pub enum CalibrationEvidence {
    Missing,
    Invalid { revision: String, reason: String },
    Compatible { revision: String, error_rate: f32 },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum Allocation {
    UnknownConflict,
    General,
    LowPriorityAudit,
    /// The separate reservation of `ALLOCATION_SEPARATE_UNSUPPORTED`.
    Unsupported,
}

#[derive(Debug, Serialize, Deserialize)]
pub struct PolicyDecision {
    pub input: PolicyInput,
    pub score: ScoreEvidence,
    /// Complete secondary evidence, including identities/distances and assumed background.
    pub vector: Option<CloseEnough>,
    pub queue: Queue,
    pub reason: Reason,
    pub explanation: String,
    pub allocation: Option<Allocation>,
}

#[derive(Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct AllocationCounts {
    pub configured: usize,
    pub selected: usize,
    pub unused: usize,
}
#[derive(Debug, Serialize, Deserialize)]
pub struct PolicyReport {
    pub format: u32,
    /// Query snapshot supplied by a file/archive adapter. Library callers may supply
    /// independent original IDs without a file. Earlier reports omit this field.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub query_source: Option<l2d_core::MarkedInput>,
    pub policy: TriagePolicy,
    pub eligibility: String,
    pub allocation_rule: String,
    pub scorer_revision: String,
    pub evidence_revision: String,
    pub actual_profile: String,
    pub calibration: CalibrationEvidence,
    pub qualification: String,
    pub decisions: Vec<PolicyDecision>,
    /// Present exactly when the policy states `unsupported_slots`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub unsupported: Option<AllocationCounts>,
    pub unknown: AllocationCounts,
    pub general: AllocationCounts,
    pub audit: AllocationCounts,
    pub deferred: usize,
}

fn count(configured: usize, selected: usize) -> AllocationCounts {
    AllocationCounts {
        configured,
        selected,
        unused: configured - selected,
    }
}

struct Allocated {
    unsupported: Option<AllocationCounts>,
    unknown: AllocationCounts,
    general: AllocationCounts,
    audit: AllocationCounts,
    deferred: usize,
}

/// Streaming byte counter prevents an unbounded serialization buffer.
struct Counter(u64);
impl Write for Counter {
    fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
        self.0 = self.0.saturating_add(bytes.len() as u64);
        Ok(bytes.len())
    }
    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

fn save_with(
    path: &Path,
    budget: &MemoryBudget,
    write: impl FnOnce(&mut std::fs::File) -> std::io::Result<()>,
) -> Result<(), L2dError> {
    use std::sync::atomic::{AtomicU64, Ordering};
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let guard = ResourceGuard::tracked("Venn policy report save", busy_choice(), budget.usage())?;
    budget.require_whole(OVERHEAD, "streaming policy report persistence")?;
    let name = path
        .file_name()
        .ok_or_else(|| refused("policy output needs a filename"))?;
    let mut options = std::fs::OpenOptions::new();
    options.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.mode(0o600);
    }
    let (temporary, mut file) = loop {
        let sequence = NEXT.fetch_add(1, Ordering::Relaxed);
        let temp_name = format!(".venn-policy-{}-{sequence}.saving", std::process::id());
        if name
            .to_string_lossy()
            .trim_end_matches([' ', '.'])
            .eq_ignore_ascii_case(&temp_name)
        {
            continue;
        }
        let temporary = path.with_file_name(temp_name);
        match options.open(&temporary) {
            Ok(file) => break (temporary, file),
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(e) => return Err(refused(e.to_string())),
        }
    };
    let prepared = write(&mut file).and_then(|()| file.sync_all());
    drop(file);
    let result = prepared
        .map_err(|e| refused(e.to_string()))
        .and_then(|()| guard.finish())
        .and_then(|()| std::fs::hard_link(&temporary, path).map_err(|e| refused(e.to_string())));
    // The link is the commit point. Failure to remove an auxiliary name after
    // publication cannot turn a complete destination into a failed save.
    let _ = std::fs::remove_file(temporary);
    result
}

#[cfg(test)]
mod tests;
