//! The close-enough decision on one text: its result (`CloseEnough`) with the memory
//! that result keeps, the calibration it may be judged by, and `close_enough`, which
//! finds the nearest distinct originals of a history within reach, counts their
//! labelled support and scores the text.

use crate::exploration::{DirectExemplar, DirectResult, ExplorationEncoder};
use crate::{Calibrated, ConformalCalibrator, ScorerKind};
use l2d_baseline::BaselineScorer;
use l2d_core::selections::Member;
use l2d_core::{L2dError, Label, MemoryBudget};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

use super::{
    Evidence, LabelEvidence, MarkHistory, Provenance, ReachSettings, UnsupportedRepresentation,
    evidence, refused,
};

#[derive(Debug, Serialize, Deserialize)]
pub struct CloseEnough {
    pub plan: l2d_core::BatchPlan,
    pub support_basis: String,
    pub source: l2d_core::MarkedSource,
    pub source_snapshot: Option<String>,
    pub evidence_revision: String,
    pub settings: ReachSettings,
    pub close_enough: bool,
    pub ratio: Option<f32>,
    pub scorer: String,
    pub scorer_revision: String,
    pub method: String,
    pub profile: String,
    pub reason: Option<String>,
    pub neighbours: Vec<Evidence>,
    pub bad: LabelEvidence,
    pub good: LabelEvidence,
    pub assumed_background: usize,
    pub same_group: usize,
    pub cross_group: usize,
    pub unknown_group: usize,
    pub distinct_cross_groups: usize,
    pub unsupported: usize,
    pub unsupported_details: Vec<UnsupportedRepresentation>,
    pub excluded: usize,
    pub calibrated: Option<Calibrated>,
    pub qualification_note: String,
}
pub struct Calibration<'a> {
    pub calibrator: &'a ConformalCalibrator,
    pub error_rate: f32,
}

impl CloseEnough {
    /// Owned evidence stays live after retrieval; the history index, encoder and
    /// scorer scratch do not. Include spare vector capacity and allocator overhead.
    fn retained_bytes(&self) -> u64 {
        let member_bytes = |member: &Member| match member {
            Member::StoreId(id) => id.capacity(),
            Member::Position(_) => 0,
        };
        let source = match &self.source {
            l2d_core::MarkedSource::Store(s) => s.name.capacity() + s.content_sha256.capacity(),
            l2d_core::MarkedSource::Input(s) => {
                s.path.capacity()
                    + s.content_sha256.capacity()
                    + s.archive_entries.as_ref().map_or(0, |entries| {
                        entries.capacity() * size_of::<String>()
                            + entries.iter().map(String::capacity).sum::<usize>()
                    })
            }
        };
        let calibration = self.calibrated.as_ref().map_or(0, |c| {
            [&c.good_stratum, &c.bad_stratum]
                .into_iter()
                .map(|s| match s {
                    crate::Stratum::Pooled => 0,
                    crate::Stratum::Group(g) => g.capacity(),
                })
                .sum::<usize>()
        });
        let headers = std::mem::size_of_val(self)
            + self.plan.changes.capacity() * size_of::<l2d_core::BatchChange>()
            + self.neighbours.capacity() * size_of::<Evidence>()
            + self.unsupported_details.capacity() * size_of::<UnsupportedRepresentation>();
        let descriptions = [
            &self.support_basis,
            &self.evidence_revision,
            &self.settings.expected_profile,
            &self.scorer,
            &self.scorer_revision,
            &self.method,
            &self.profile,
            &self.qualification_note,
        ]
        .into_iter()
        .map(String::capacity)
        .sum::<usize>()
            + self.reason.as_ref().map_or(0, String::capacity)
            + self.source_snapshot.as_ref().map_or(0, String::capacity);
        let neighbours = self
            .neighbours
            .iter()
            .map(|h| {
                member_bytes(&h.member)
                    + h.text.capacity()
                    + h.group.as_ref().map_or(0, String::capacity)
            })
            .sum::<usize>();
        let unsupported = self
            .unsupported_details
            .iter()
            .map(|row| member_bytes(&row.member) + row.reason.capacity())
            .sum::<usize>();
        ((headers + descriptions + source + calibration + neighbours + unsupported) as u64)
            .saturating_mul(2)
    }
}
/// `group` is a real endpoint/host key from the history's parser, never a pattern ID.
/// Store callers call `history.require_store` before consuming a batch of decisions.
#[allow(clippy::too_many_arguments)]
pub fn close_enough(
    history: &MarkHistory,
    text: &str,
    group: Option<&str>,
    scorer: &BaselineScorer,
    calibration: Option<Calibration<'_>>,
    settings: &ReachSettings,
    encoder: &mut dyn ExplorationEncoder,
    budget: &mut MemoryBudget,
) -> Result<CloseEnough, L2dError> {
    settings.check(encoder)?;
    history.require_scorer(scorer)?;
    let guard = l2d_core::resource::ResourceGuard::tracked(
        "MarkSet close-enough",
        l2d_core::resource::busy_choice(),
        budget.usage(),
    )?;
    if let Some(c) = &calibration {
        c.calibrator
            .require_scorer(ScorerKind::MarkSet, scorer.revision())
            .map_err(|e| refused(e.to_string()))?;
        c.calibrator
            .require_error_rate(c.error_rate)
            .map_err(|e| refused(e.to_string()))?;
    }
    let needed = history
        .workspace(text, encoder)
        .saturating_add(scorer.held_bytes())
        .saturating_add(scorer.scoring_bytes(text.len() as u64))
        .saturating_add(
            calibration
                .as_ref()
                .map_or(0, |c| c.calibrator.held_bytes()),
        );
    budget.require_whole(
        needed,
        "MarkSet proximity, scorer scratch, calibration and evidence copies",
    )?;
    let prior = budget.held_bytes();
    budget.hold(prior.saturating_add(needed));
    let result = (|| {
        let mut plan = budget.plan(1, encoder.scratch_bytes().max(1))?;
        plan.batch_rows = 1;
        let mut out=CloseEnough {
            plan,
            support_basis:"Counts/means describe returned nearest distinct originals within radius: up to top_k labelled and separately top_k assumed background; only explicit labels count toward minimum support.".into(),
            source:history.marks.source().clone(),source_snapshot:history.snapshot.clone(),evidence_revision:history.metadata_revision.clone(),settings:settings.clone(),
            close_enough:false,ratio:None,scorer:"mark-set".into(),scorer_revision:scorer.revision().into(),
            method:encoder.method().into(),profile:encoder.profile().into(),reason:None,neighbours:vec![],
            bad:LabelEvidence::default(),good:LabelEvidence::default(),assumed_background:0,
            same_group:0,cross_group:0,unknown_group:0,distinct_cross_groups:0,
            unsupported:0,unsupported_details:vec![],excluded:history.excluded_members(),calibrated:None,
            qualification_note:"Local support is not deployment qualification. Unmarked background is assumed, not verified good. Calibration error rates apply only to logs resembling the calibration logs.".into(),
        };
        budget.next_batch_rows(&mut out.plan, 0)?;
        let query = match DirectExemplar::new(text, encoder)? {
            DirectResult::Supported(query) => query,
            DirectResult::Unsupported(reason) => {
                out.reason = Some(format!("unsupported query: {reason}; review required"));
                return Ok(out);
            }
        };
        // Global original-text deduplication precedes top-k. Prefer explicit labels
        // over background copies; ambiguous endpoint metadata remains unknown.
        let mut unique: BTreeMap<&str, (usize, bool)> = BTreeMap::new();
        for (i, row) in history.rows.iter().enumerate() {
            if row.provenance == Provenance::Excluded {
                continue;
            }
            unique
                .entry(&row.text)
                .and_modify(|(j, ambiguous_group)| {
                    *ambiguous_group |= history.rows[*j].group != row.group;
                    if history.rows[*j].label.is_none() && row.label.is_some() {
                        *j = i;
                    }
                })
                .or_insert((i, false));
        }
        for (n, (_, (i, ambiguous_group))) in unique.iter().enumerate() {
            let row = &history.rows[*i];
            budget.next_batch_rows(&mut out.plan, n as u64)?;
            let d = match query.distance(&row.text, encoder)? {
                DirectResult::Supported(d) => d,
                DirectResult::Unsupported(reason) => {
                    out.unsupported += 1;
                    out.unsupported_details.push(UnsupportedRepresentation {
                        member: row.member.clone(),
                        reason,
                    });
                    continue;
                }
            };
            if d > settings.radius {
                continue;
            }
            let mut hit = evidence(row, d, text);
            if *ambiguous_group {
                hit.group = None;
            }
            out.neighbours.push(hit);
            out.neighbours.sort_by(|a, b| {
                a.distance
                    .total_cmp(&b.distance)
                    .then(a.member.cmp(&b.member))
            });
            let (mut labelled, mut background) = (0, 0);
            out.neighbours.retain(|hit| {
                let count = if hit.label.is_some() {
                    &mut labelled
                } else {
                    &mut background
                };
                *count += 1;
                *count <= settings.top_k
            });
        }
        let mut bad_sum = 0.;
        let mut good_sum = 0.;
        let mut cross = BTreeSet::new();
        for h in &out.neighbours {
            match h.label {
                Some(Label::Bad) => {
                    out.bad.count += 1;
                    bad_sum += h.distance;
                }
                Some(Label::Good) => {
                    out.good.count += 1;
                    good_sum += h.distance;
                }
                _ => out.assumed_background += 1,
            }
            match (group, h.group.as_deref()) {
                (Some(a), Some(b)) if a == b => out.same_group += 1,
                (Some(_), Some(b)) => {
                    out.cross_group += 1;
                    cross.insert(b);
                }
                _ => out.unknown_group += 1,
            }
        }
        out.distinct_cross_groups = cross.len();
        out.bad.mean_distance = (out.bad.count > 0).then(|| bad_sum / out.bad.count as f64);
        out.good.mean_distance = (out.good.count > 0).then(|| good_sum / out.good.count as f64);
        let labelled = out.bad.count + out.good.count;
        out.reason = if labelled < settings.minimum_labelled_support {
            Some(format!(
                "not close enough: {labelled} returned nearest distinct labelled originals within reach; need {}; review required",
                settings.minimum_labelled_support
            ))
        } else if out.bad.count == 0
            && !out.neighbours.iter().any(|h| {
                h.label == Some(Label::Good)
                    && (h.exact_original_match
                        || matches!((group,h.group.as_deref()),(Some(a),Some(b)) if a!=b))
            })
        {
            Some("unsupported benign endpoint/template-only support: no measured payload match or known cross-endpoint support; review required".into())
        } else {
            None
        };
        if out.reason.is_none() {
            out.close_enough = true;
            let ratio = scorer.ratio(text);
            out.ratio = Some(ratio);
            if let Some(c) = calibration {
                out.calibrated = Some(
                    c.calibrator
                        .predict(ratio, group, c.error_rate)
                        .map_err(|e| refused(e.to_string()))?,
                );
            }
        }
        Ok(out)
    })();
    let result = result.and_then(|value| {
        // The retrieval closure dropped its scratch. Reserve only this result
        // beside the caller's incoming hold, preserving earlier batch outputs.
        budget.hold(prior);
        let retained = value.retained_bytes();
        budget.require_whole(retained, "retained MarkSet proximity evidence")?;
        budget.hold(prior.saturating_add(retained));
        guard.finish()?;
        Ok(value)
    });
    if result.is_err() {
        budget.hold(prior);
    }
    result
}
