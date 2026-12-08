//! A saved policy report: its check against the policy it embeds (the routes, the
//! evidence of each decision against its neighbours, the allocations), the comparison
//! of the decisions of two reports, the save, and the bounded load.

use crate::ScorerKind;
use crate::close_enough::CloseEnough;
use l2d_core::resource::{ResourceGuard, busy_choice};
use l2d_core::{L2dError, Label, MemoryBudget};
use std::collections::BTreeSet;
use std::io::Read;
use std::path::Path;

use super::{
    CalibrationEvidence, Counter, ELIGIBILITY, OVERHEAD, PolicyInput, PolicyReport, QUALIFICATION,
    Queue, Reason, TriagePolicy, allocate, refused, save_with,
};

/// Check the saved aggregates against the original neighbours used for routing.
fn evidence_consistent(v: &CloseEnough, input: &PolicyInput, rate: Option<f32>) -> bool {
    use crate::close_enough::Provenance;
    let mut originals = BTreeSet::new();
    let mut groups = BTreeSet::new();
    let (mut same_group, mut cross_group) = (0, 0);
    let mut bad = Vec::new();
    let mut good = Vec::new();
    let mut benign_support = false;
    for h in &v.neighbours {
        if !originals.insert(&h.text)
            || !(0.0..=v.settings.radius).contains(&h.distance)
            || h.exact_original_match != (input.text == h.text)
        {
            return false;
        }
        let cross = match (&input.group, &h.group) {
            (Some(a), Some(b)) if a == b => {
                same_group += 1;
                false
            }
            (Some(_), Some(b)) => {
                cross_group += 1;
                groups.insert(b);
                true
            }
            _ => false,
        };
        match (h.label, h.provenance) {
            (Some(Label::Bad), Provenance::Marked | Provenance::ReviewedOpposite) => {
                bad.push(h.distance)
            }
            (Some(Label::Good), Provenance::Marked | Provenance::ReviewedOpposite) => {
                good.push(h.distance);
                benign_support |= h.exact_original_match || cross;
            }
            (None, Provenance::AssumedBackground) => {}
            _ => return false,
        }
    }
    let mean =
        |items: &[f64]| (!items.is_empty()).then(|| items.iter().sum::<f64>() / items.len() as f64);
    let labelled = bad.len() + good.len();
    let background = v.neighbours.len() - labelled;
    let supported =
        labelled >= v.settings.minimum_labelled_support && (!bad.is_empty() || benign_support);
    let calibrated = match (&v.calibrated, rate.filter(|_| supported)) {
        (None, None) => true,
        (Some(c), Some(alpha)) => {
            c.error_rate == alpha
                && (0.0..=1.0).contains(&c.p_bad)
                && (0.0..=1.0).contains(&c.p_good)
                && c.set.contains(Label::Bad) == (c.p_bad > alpha)
                && c.set.contains(Label::Good) == (c.p_good > alpha)
        }
        _ => false,
    };
    calibrated
        && v.close_enough == supported
        && v.ratio.is_some() == supported
        && v.reason.is_none() == supported
        && v.unsupported == v.unsupported_details.len()
        && v.bad.count == bad.len()
        && v.good.count == good.len()
        && v.bad.mean_distance == mean(&bad)
        && v.good.mean_distance == mean(&good)
        && labelled <= v.settings.top_k
        && background <= v.settings.top_k
        && v.assumed_background == background
        && v.same_group == same_group
        && v.cross_group == cross_group
        && v.unknown_group == v.neighbours.len() - same_group - cross_group
        && v.distinct_cross_groups == groups.len()
}

impl PolicyReport {
    /// Check the report against its embedded policy, including the retained routes,
    /// support and allocations. This reads no current scorer, history or source.
    pub fn validate_saved(mut self) -> Result<Self, L2dError> {
        self.policy.validate()?;
        if self.format != 1
            || self.qualification != QUALIFICATION
            || self.eligibility != ELIGIBILITY
            || self.allocation_rule != self.policy.allocation_rule()
        {
            return Err(refused(
                "incompatible saved policy report format, qualification, eligibility or allocation",
            ));
        }
        self.validate_members()?;
        Ok(self)
    }

    fn validate_members(&mut self) -> Result<(), L2dError> {
        let rate = match &self.calibration {
            CalibrationEvidence::Missing => None,
            CalibrationEvidence::Invalid { revision, reason }
                if !revision.is_empty() && !reason.is_empty() =>
            {
                None
            }
            CalibrationEvidence::Compatible {
                revision,
                error_rate,
            } if !revision.is_empty() && *error_rate > 0.0 && *error_rate < 1.0 => {
                Some(*error_rate)
            }
            _ => return Err(refused("inconsistent calibration identity or error rate")),
        };
        let mut previous = None;
        for row in &self.decisions {
            let vector = row.vector.as_ref();
            let expected = vector.map_or((Queue::Review, Reason::Unsupported), |v| {
                self.policy.route(v)
            });
            let ratio = vector.and_then(|v| v.ratio);
            if row.input.id.is_empty()
                || previous.is_some_and(|id| id >= row.input.id.as_str())
                || row.score.kind != ScorerKind::MarkSet
                || row.score.revision != self.scorer_revision
                || !(0.0..=1.0).contains(&row.score.diagnostic_ratio)
                || row.score.actionable_ratio != ratio
                || ratio.is_some_and(|r| r != row.score.diagnostic_ratio)
                || (row.queue, row.reason) != expected
                || row.explanation != expected.1.explanation(vector)
                || vector.is_some() != (self.actual_profile == self.policy.reach.expected_profile)
            {
                return Err(refused(
                    "inconsistent policy member identity, score or queue",
                ));
            }
            if vector.is_some_and(|v| {
                v.scorer != "mark-set"
                    || v.scorer_revision != self.scorer_revision
                    || v.evidence_revision != self.evidence_revision
                    || v.profile != self.actual_profile
                    || v.settings != self.policy.reach
                    || !evidence_consistent(v, &row.input, rate)
            }) {
                return Err(refused(
                    "inconsistent saved support or calibration evidence",
                ));
            }
            previous = Some(row.input.id.as_str());
        }
        let allocations: Vec<_> = self
            .decisions
            .iter_mut()
            .map(|r| r.allocation.take())
            .collect();
        let allocated = allocate(&mut self.decisions, &self.policy);
        if allocated.unsupported != self.unsupported
            || allocated.unknown != self.unknown
            || allocated.general != self.general
            || allocated.audit != self.audit
            || allocated.deferred != self.deferred
            || self.decisions.iter().map(|r| r.allocation).ne(allocations)
        {
            return Err(refused("inconsistent saved allocations or deferred count"));
        }
        Ok(())
    }

    /// Compare identities, evidence and queues, excluding adaptive memory telemetry.
    pub fn require_same_decisions(
        &self,
        other: &Self,
        budget: &MemoryBudget,
    ) -> Result<(), L2dError> {
        let guard = ResourceGuard::tracked(
            "Venn policy replay comparison",
            busy_choice(),
            budget.usage(),
        )?;
        let mut size = Counter(0);
        serde_json::to_writer(&mut size, self).map_err(|e| refused(e.to_string()))?;
        serde_json::to_writer(&mut size, other).map_err(|e| refused(e.to_string()))?;
        budget.require_whole(
            size.0.saturating_mul(32).saturating_add(OVERHEAD),
            "bounded policy replay comparison",
        )?;
        let normalized = |report: &Self| -> Result<serde_json::Value, L2dError> {
            let mut value = serde_json::to_value(report).map_err(|e| refused(e.to_string()))?;
            if let Some(rows) = value["decisions"].as_array_mut() {
                for row in rows {
                    if let Some(vector) = row["vector"].as_object_mut() {
                        vector.remove("plan");
                    }
                }
            }
            Ok(value)
        };
        if normalized(self)? != normalized(other)? {
            return Err(refused(
                "policy replay differs in artifacts, evidence, memberships or queues",
            ));
        }
        guard.finish()
    }
    /// Create a new artifact, refusing overwrite. Persistence is streamed and preflighted.
    pub fn save(&self, path: &Path, budget: &MemoryBudget) -> Result<(), L2dError> {
        save_with(path, budget, |file| {
            serde_json::to_writer(file, self).map_err(std::io::Error::other)
        })
    }

    /// Bounded reload. Caller-selected max_bytes limits both file input and expanded
    /// JSON object allocation; all retained parse memory remains charged on success.
    pub fn load(
        path: &Path,
        max_bytes: u64,
        policy: &TriagePolicy,
        scorer_revision: &str,
        profile: &str,
        evidence_revision: &str,
        budget: &mut MemoryBudget,
    ) -> Result<Self, L2dError> {
        policy.validate()?;
        let guard =
            ResourceGuard::tracked("Venn policy report reload", busy_choice(), budget.usage())?;
        let file = std::fs::File::open(path).map_err(|e| refused(e.to_string()))?;
        let len = file.metadata().map_err(|e| refused(e.to_string()))?.len();
        if len > max_bytes {
            return Err(refused("policy report exceeds caller persistence limit"));
        }
        let needed = len
            .saturating_add(1)
            .saturating_mul(32)
            .saturating_add(OVERHEAD);
        budget.require_whole(
            needed,
            "bounded policy report reload and expanded evidence/queue allocations",
        )?;
        let mut bytes = Vec::new();
        file.take(len.saturating_add(1))
            .read_to_end(&mut bytes)
            .map_err(|e| refused(e.to_string()))?;
        if bytes.len() as u64 != len {
            return Err(refused("policy report changed during reload"));
        }
        let out: Self = serde_json::from_slice(&bytes).map_err(|e| refused(e.to_string()))?;
        if out.scorer_revision != scorer_revision
            || out.actual_profile != profile
            || out.evidence_revision != evidence_revision
            || out.policy != *policy
        {
            return Err(refused(
                "incompatible report format, policy, scorer, eligibility, allocation, history or profile revision",
            ));
        }
        let out = out.validate_saved()?;
        guard.finish()?;
        budget.hold(budget.held_bytes().saturating_add(needed));
        Ok(out)
    }
}
