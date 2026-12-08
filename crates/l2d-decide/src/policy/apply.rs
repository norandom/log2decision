//! Applying a policy to inputs (`triage_policy`): the source a history is checked
//! against (`PolicySource`), the memory held for the result, the score and the
//! close-enough evidence of each input, its route, and the allocation of the review
//! slots.

use crate::ScorerKind;
use crate::close_enough::{Calibration, MarkHistory, close_enough};
use crate::exploration::ExplorationEncoder;
use l2d_baseline::BaselineScorer;
use l2d_core::resource::{ResourceGuard, busy_choice};
use l2d_core::{L2dError, MemoryBudget};
use l2d_store::Store;
use std::collections::BTreeSet;

use super::{
    CalibrationEvidence, Counter, ELIGIBILITY, OVERHEAD, PolicyDecision, PolicyInput, PolicyReport,
    QUALIFICATION, Queue, Reason, ScoreEvidence, TriagePolicy, allocate, refused,
};

/// Source validation distinguishes mutable stores from captured file/archive frames.
#[derive(Clone, Copy)]
pub enum PolicySource<'a> {
    Store(&'a Store),
    InputSnapshot,
}
impl<'a> From<&'a Store> for PolicySource<'a> {
    fn from(store: &'a Store) -> Self {
        Self::Store(store)
    }
}

/// Consume a validated history and the exact scorer used to construct it.
/// Caller supplies original texts and endpoint metadata. Encoder/runtime errors
/// propagate; incompatible query representation/profile becomes explained unsupported.
/// Returned allocations remain held until dropped and the incoming budget is restored.
#[allow(clippy::too_many_arguments)]
pub fn triage_policy<'a>(
    inputs: &[PolicyInput],
    source: impl Into<PolicySource<'a>>,
    history: &MarkHistory,
    scorer: &BaselineScorer,
    calibration: Option<Calibration<'_>>,
    policy: &TriagePolicy,
    encoder: &mut dyn ExplorationEncoder,
    budget: &mut MemoryBudget,
) -> Result<PolicyReport, L2dError> {
    policy.validate()?;
    let guard = ResourceGuard::tracked("Venn triage policy", busy_choice(), budget.usage())?;
    let source = source.into();
    let generation = match source {
        PolicySource::Store(store) => {
            let generation = store.read_generation()?;
            history.require_store(store, budget)?;
            Some(generation)
        }
        PolicySource::InputSnapshot => {
            history.require_input_snapshot()?;
            None
        }
    };
    history.require_scorer(scorer)?;
    let input_bytes = inputs.iter().fold(0u64, |n, r| {
        n.saturating_add(
            (r.id.len() + r.text.len() + r.group.as_ref().map_or(0, String::len)) as u64,
        )
    });
    let mut policy_size = Counter(0);
    serde_json::to_writer(&mut policy_size, policy).map_err(|e| refused(e.to_string()))?;
    let needed = input_bytes
        .saturating_mul(4)
        .saturating_add(policy_size.0.saturating_mul(4))
        .saturating_add((inputs.len() as u64).saturating_mul(2048))
        .saturating_add(OVERHEAD);
    budget.require_whole(
        needed,
        "policy retained input, result, sorted queues and persistence metadata",
    )?;
    let prior = budget.held_bytes();
    budget.hold(prior.saturating_add(needed));
    let result = (|| {
        let mut ids = BTreeSet::new();
        for row in inputs {
            if row.id.is_empty() || !ids.insert(row.id.as_str()) {
                return Err(refused("policy input IDs must be nonempty and unique"));
            }
        }
        let calibration_evidence = match &calibration {
            None => CalibrationEvidence::Missing,
            Some(c) => match c
                .calibrator
                .require_scorer(ScorerKind::MarkSet, scorer.revision())
                .and_then(|()| c.calibrator.require_error_rate(c.error_rate))
            {
                Ok(()) => CalibrationEvidence::Compatible {
                    revision: c.calibrator.revision().into(),
                    error_rate: c.error_rate,
                },
                Err(e) => CalibrationEvidence::Invalid {
                    revision: c.calibrator.revision().into(),
                    reason: e.to_string(),
                },
            },
        };
        let compatible = matches!(calibration_evidence, CalibrationEvidence::Compatible { .. });
        let mut decisions = Vec::with_capacity(inputs.len());
        for input in inputs {
            budget.require_whole(
                scorer
                    .held_bytes()
                    .saturating_add(scorer.scoring_bytes(input.text.len() as u64)),
                "diagnostic saved scorer and scratch",
            )?;
            let diagnostic_ratio = scorer.ratio(&input.text);
            if !diagnostic_ratio.is_finite() || !(0.0..=1.0).contains(&diagnostic_ratio) {
                return Err(refused("scorer returned invalid ratio"));
            }
            let vector = if policy.reach.expected_profile == encoder.profile() {
                Some(close_enough(
                    history,
                    &input.text,
                    input.group.as_deref(),
                    scorer,
                    calibration
                        .as_ref()
                        .filter(|_| compatible)
                        .map(|c| Calibration {
                            calibrator: c.calibrator,
                            error_rate: c.error_rate,
                        }),
                    &policy.reach,
                    encoder,
                    budget,
                )?)
            } else {
                None
            };
            let (queue, reason) = vector
                .as_ref()
                .map_or((Queue::Review, Reason::Unsupported), |e| policy.route(e));
            let actionable_ratio = vector
                .as_ref()
                .and_then(|e| e.ratio)
                .filter(|_| reason != Reason::Unsupported);
            let explanation = reason.explanation(vector.as_ref()).to_owned();
            decisions.push(PolicyDecision {
                input: input.clone(),
                score: ScoreEvidence {
                    kind: ScorerKind::MarkSet,
                    revision: scorer.revision().into(),
                    comparison_class_assumed: scorer
                        .mark_set_origin()
                        .is_some_and(|o| o.other().is_none()),
                    diagnostic_ratio,
                    actionable_ratio,
                },
                vector,
                queue,
                reason,
                explanation,
                allocation: None,
            });
        }
        // Stable member order independent of input iteration order.
        decisions.sort_by(|a, b| a.input.id.cmp(&b.input.id));
        let allocated = allocate(&mut decisions, policy);
        if let PolicySource::Store(store) = source
            && generation != Some(store.read_generation()?)
        {
            return Err(refused(
                "store changed during policy batch; no mixed-generation result",
            ));
        }
        Ok(PolicyReport {
            format: 1,
            query_source: None,
            policy: policy.clone(),
            eligibility: ELIGIBILITY.into(),
            allocation_rule: policy.allocation_rule().into(),
            scorer_revision: scorer.revision().into(),
            evidence_revision: history.metadata_revision().into(),
            actual_profile: encoder.profile().into(),
            calibration: calibration_evidence,
            qualification: QUALIFICATION.into(),
            decisions,
            unsupported: allocated.unsupported,
            unknown: allocated.unknown,
            general: allocated.general,
            audit: allocated.audit,
            deferred: allocated.deferred,
        })
    })();
    let result = result.and_then(|report| {
        guard.finish()?;
        Ok(report)
    });
    if result.is_err() {
        budget.hold(prior);
    }
    result
}
