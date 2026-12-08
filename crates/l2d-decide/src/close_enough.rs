//! Bounded MarkSet grouping and support, reusing exploration's direct-exemplar
//! engine. Proximity is not deployment qualification. No neighbour vote changes a
//! score. Returned objects remain reserved until the caller drops them and releases
//! the reservation (restore the incoming `MemoryBudget::held_bytes`).
mod decision;
mod grouping;
mod history;

use crate::exploration::ExplorationEncoder;
use l2d_core::selections::Member;
use l2d_core::{L2dError, Label, MarkSet};
use serde::{Deserialize, Serialize};

pub use decision::{Calibration, CloseEnough, close_enough};
pub use grouping::{Grouping, MarkGroup, group_marks};
const FIXED: u64 = 4 * 1024 * 1024;
fn refused(reason: impl Into<String>) -> L2dError {
    L2dError::Refused {
        reason: reason.into(),
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Provenance {
    Marked,
    ReviewedOpposite,
    AssumedBackground,
    Excluded,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Evidence {
    pub member: Member,
    pub text: String,
    pub label: Option<Label>,
    pub provenance: Provenance,
    pub group: Option<String>,
    pub distance: f64,
    pub occurrences: u64,
    /// Exact whole-original equality is the only positive payload evidence here.
    /// Nonidentical texts have unknown payload support, not a negative anomaly label.
    pub exact_original_match: bool,
}
#[derive(Debug, Serialize, Deserialize)]
pub struct UnsupportedRepresentation {
    pub member: Member,
    pub reason: String,
}
#[derive(Clone, Debug)]
struct Row {
    member: Member,
    text: String,
    group: Option<String>,
    occurrences: u64,
    label: Option<Label>,
    provenance: Provenance,
}
/// A source-validated bounded history. Dataset labels are not promoted into review:
/// only explicit marks and opposite marks supply labels. This whole-history operation
/// has no disk form and refuses before loading when its conservative bound cannot fit.
pub struct MarkHistory {
    rows: Vec<Row>,
    marks: MarkSet,
    other: Option<MarkSet>,
    snapshot: Option<String>,
    retained: u64,
    metadata_revision: String,
}
fn mark_bytes(m: &MarkSet) -> u64 {
    FIXED
        .saturating_add(m.count().saturating_mul(1024))
        .saturating_add(
            m.redactions()
                .iter()
                .map(|r| (r.fragment.len() + r.placeholder.len() + 1024) as u64 * 32)
                .sum::<u64>(),
        )
}
fn selected(m: &MarkSet, member: &Member) -> Result<bool, L2dError> {
    match member {
        Member::Position(p) => Ok(m.is_selected(*p)),
        Member::StoreId(id) => m.is_selected_id(id),
    }
}
fn deselected(m: &MarkSet, member: &Member) -> Result<bool, L2dError> {
    match member {
        Member::Position(p) => Ok(m.deselected().contains(p)),
        Member::StoreId(id) => m.is_deselected_id(id),
    }
}
fn classify(m: &MarkSet, other: Option<&MarkSet>, row: &mut Row) -> Result<(), L2dError> {
    let a = selected(m, &row.member)?;
    let b = other
        .map(|o| selected(o, &row.member))
        .transpose()?
        .unwrap_or(false);
    if deselected(m, &row.member)?
        || other
            .map(|o| deselected(o, &row.member))
            .transpose()?
            .unwrap_or(false)
        || (a && b)
    {
        row.provenance = Provenance::Excluded;
    } else if a {
        row.label = Some(m.label());
        row.provenance = Provenance::Marked;
    } else if b {
        row.label = other.map(MarkSet::label);
        row.provenance = Provenance::ReviewedOpposite;
    }
    Ok(())
}
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ReachSettings {
    pub radius: f64,
    /// Retain at most this many globally distinct labelled originals, and separately
    /// this many assumed-background originals. Background cannot evict review evidence.
    pub top_k: usize,
    pub minimum_labelled_support: usize,
    pub expected_profile: String,
}
impl ReachSettings {
    fn check(&self, encoder: &dyn ExplorationEncoder) -> Result<(), L2dError> {
        if !self.radius.is_finite()
            || !(0. ..=2.).contains(&self.radius)
            || self.top_k == 0
            || self.top_k > 10000
            || self.minimum_labelled_support == 0
            || self.minimum_labelled_support > self.top_k
        {
            return Err(refused(
                "radius must be 0..2; top-k 1..10000; labelled minimum 1..top-k",
            ));
        }
        if self.expected_profile != encoder.profile() {
            return Err(refused("incompatible exploration profile"));
        }
        Ok(())
    }
}
fn evidence(row: &Row, distance: f64, text: &str) -> Evidence {
    Evidence {
        member: row.member.clone(),
        text: row.text.clone(),
        label: row.label,
        provenance: row.provenance,
        group: row.group.clone(),
        distance,
        occurrences: row.occurrences,
        exact_original_match: row.text == text,
    }
}
pub use crate::neighbour_evidence::LabelEvidence;
