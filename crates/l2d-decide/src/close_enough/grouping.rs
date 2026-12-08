//! Grouping the marked originals of a history by direct reach to the first unassigned
//! one (`group_marks`): the groups and the grouping it returns, the grouping's
//! revision, and the de-selection of a group from the marks.

use crate::exploration::{DirectExemplar, DirectResult, ExplorationEncoder};
use l2d_core::patterns::PatternStore;
use l2d_core::selections::Member;
use l2d_core::{L2dError, MarkSet, MemoryBudget};
use l2d_store::Store;
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;

use super::{
    Evidence, MarkHistory, Provenance, ReachSettings, UnsupportedRepresentation, evidence,
    mark_bytes, refused,
};

#[derive(Debug, Serialize, Deserialize)]
pub struct MarkGroup {
    pub representative: Evidence,
    #[serde(default)]
    pub boundary: Option<Evidence>,
    pub size: usize,
    pub distinct_texts: usize,
    /// Distinct originals by actual endpoint/host relation to the representative.
    /// A text present in multiple groups may contribute in each applicable category.
    #[serde(default)]
    pub same_group_distinct_texts: usize,
    #[serde(default)]
    pub cross_group_distinct_texts: usize,
    #[serde(default)]
    pub unknown_group_distinct_texts: usize,
    pub occurrences: u64,
    pub distance_range: [f64; 2],
    members: Vec<Member>,
}
#[derive(Debug, Serialize, Deserialize)]
pub struct Grouping {
    pub plan: l2d_core::BatchPlan,
    pub method: String,
    pub profile: String,
    pub groups: Vec<MarkGroup>,
    pub unsupported: Vec<Member>,
    pub unsupported_details: Vec<UnsupportedRepresentation>,
    pub excluded: usize,
    source: l2d_core::MarkedSource,
    marks_file: Vec<u8>,
    snapshot: Option<String>,
}
/// Stable partition by direct reach to the first unassigned marked original. No
/// transitive closure, centroid, all-pairs matrix or second clustering backend.
pub fn group_marks(
    history: &MarkHistory,
    settings: &ReachSettings,
    encoder: &mut dyn ExplorationEncoder,
    budget: &mut MemoryBudget,
) -> Result<Grouping, L2dError> {
    settings.check(encoder)?;
    let guard = l2d_core::resource::ResourceGuard::tracked(
        "MarkSet grouping",
        l2d_core::resource::busy_choice(),
        budget.usage(),
    )?;
    let prior = budget.held_bytes();
    let needed = history.workspace("", encoder);
    budget.require_whole(needed, "MarkSet direct-exemplar grouping and result copies")?;
    budget.hold(prior.saturating_add(needed));
    let result = (|| {
        let mut plan = budget.plan(1, encoder.scratch_bytes().max(1))?;
        plan.batch_rows = 1;
        let mut assigned = BTreeSet::new();
        let mut result = Grouping {
            plan,
            method: encoder.method().into(),
            profile: encoder.profile().into(),
            groups: vec![],
            unsupported: vec![],
            unsupported_details: vec![],
            excluded: history.excluded_members(),
            source: history.marks.source().clone(),
            marks_file: history.marks.to_file_bytes()?,
            snapshot: history.snapshot.clone(),
        };
        for (i, row) in history.rows.iter().enumerate() {
            if row.provenance != Provenance::Marked || assigned.contains(&i) {
                continue;
            }
            budget.next_batch_rows(&mut result.plan, i as u64)?;
            let query = match DirectExemplar::new(&row.text, encoder)? {
                DirectResult::Supported(query) => query,
                DirectResult::Unsupported(reason) => {
                    result.unsupported.push(row.member.clone());
                    result.unsupported_details.push(UnsupportedRepresentation {
                        member: row.member.clone(),
                        reason,
                    });
                    assigned.insert(i);
                    continue;
                }
            };
            let mut group = MarkGroup {
                representative: evidence(row, 0., &row.text),
                boundary: Some(evidence(row, 0., &row.text)),
                size: 0,
                distinct_texts: 0,
                same_group_distinct_texts: 0,
                cross_group_distinct_texts: 0,
                unknown_group_distinct_texts: 0,
                occurrences: 0,
                distance_range: [0., 0.],
                members: vec![],
            };
            let mut texts = BTreeSet::new();
            let (mut same, mut cross, mut unknown) =
                (BTreeSet::new(), BTreeSet::new(), BTreeSet::new());
            for (j, candidate) in history.rows.iter().enumerate() {
                if candidate.provenance != Provenance::Marked || assigned.contains(&j) {
                    continue;
                }
                budget.next_batch_rows(&mut result.plan, j as u64)?;
                let outcome = if j == i {
                    DirectResult::Supported(0.)
                } else {
                    query.distance(&candidate.text, encoder)?
                };
                let d = match outcome {
                    DirectResult::Supported(d) => d,
                    DirectResult::Unsupported(reason) => {
                        result.unsupported.push(candidate.member.clone());
                        result.unsupported_details.push(UnsupportedRepresentation {
                            member: candidate.member.clone(),
                            reason,
                        });
                        assigned.insert(j);
                        continue;
                    }
                };
                if d <= settings.radius {
                    assigned.insert(j);
                    group.members.push(candidate.member.clone());
                    group.size += 1;
                    group.occurrences = group.occurrences.saturating_add(candidate.occurrences);
                    if d > group.distance_range[1] {
                        group.distance_range[1] = d;
                        group.boundary = Some(evidence(candidate, d, &row.text));
                    }
                    texts.insert(&candidate.text);
                    match (&row.group, &candidate.group) {
                        (Some(a), Some(b)) if a == b => same.insert(&candidate.text),
                        (Some(_), Some(_)) => cross.insert(&candidate.text),
                        _ => unknown.insert(&candidate.text),
                    };
                }
            }
            group.distinct_texts = texts.len();
            group.same_group_distinct_texts = same.len();
            group.cross_group_distinct_texts = cross.len();
            group.unknown_group_distinct_texts = unknown.len();
            result.groups.push(group);
        }
        Ok(result)
    })();
    let result = result.and_then(|value| {
        guard.finish()?;
        Ok(value)
    });
    if result.is_err() {
        budget.hold(prior);
    }
    result
}
impl Grouping {
    /// Stable preview identity excluding the host's adaptive memory telemetry.
    pub fn revision(
        &self,
        history: &MarkHistory,
        settings: &ReachSettings,
    ) -> Result<String, L2dError> {
        l2d_core::patterns::json_hash(&(
            "l2d-mark-group-preview-v1",
            &self.source,
            history.metadata_revision(),
            &self.marks_file,
            &self.snapshot,
            &self.method,
            &self.profile,
            settings,
            &self.groups,
            &self.unsupported_details,
        ))
    }
    /// Apply an untampered in-memory grouping against unchanged source/marks.
    pub fn deselect(
        &self,
        index: usize,
        marks: &mut MarkSet,
        store: Option<&Store>,
        budget: &mut MemoryBudget,
    ) -> Result<(), L2dError> {
        budget.require_whole(mark_bytes(marks), "group deselection mark copies")?;
        if marks.source() != &self.source || marks.to_file_bytes()? != self.marks_file {
            return Err(refused("grouping is stale for this MarkSet"));
        }
        if let Some(snapshot) = &self.snapshot {
            let store = store.ok_or_else(|| refused("store required for group deselection"))?;
            marks.require_store(store, budget)?;
            if &store.pattern_snapshot(budget)? != snapshot {
                return Err(refused("grouping store snapshot changed"));
            }
        }
        let group = self
            .groups
            .get(index)
            .ok_or_else(|| refused("group index out of range"))?;
        let positions: Vec<_> = group
            .members
            .iter()
            .filter_map(|m| {
                if let Member::Position(p) = m {
                    Some(*p)
                } else {
                    None
                }
            })
            .collect();
        let ids: Vec<_> = group
            .members
            .iter()
            .filter_map(|m| {
                if let Member::StoreId(id) = m {
                    Some(id.clone())
                } else {
                    None
                }
            })
            .collect();
        if !positions.is_empty() {
            marks.deselect(&positions)?;
        }
        if !ids.is_empty() {
            marks.deselect_ids(&ids, budget)?;
        }
        Ok(())
    }
}
