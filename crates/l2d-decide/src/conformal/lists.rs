//! The lists of a calibration: a calibrator built from its lists after the check of
//! their order, lengths and values (`assemble`, which a fit and a load share), and the
//! revision computed from them.

use std::collections::BTreeMap;

use l2d_core::input::content_sha256;

use crate::ScorerKind;

use super::p_value::smallest_rate;
use super::{
    CalibrationSettings, ConformalCalibrator, List, REVISION_CHARS, REVISION_DOMAIN, Stratum,
};

fn scorer_code(kind: ScorerKind) -> u8 {
    match kind {
        ScorerKind::Baseline => 0,
        ScorerKind::Neighbour => 1,
        ScorerKind::MarkSet => 2,
    }
}

/// The revision of a calibration: see "Revision" in the module documentation.
fn revision_of(
    scorer: ScorerKind,
    scorer_revision: &str,
    settings: &CalibrationSettings,
    lists: &[List],
) -> String {
    let values: usize = lists.iter().map(|list| list.scores.len()).sum();
    let mut bytes = Vec::with_capacity(REVISION_DOMAIN.len() + 64 + values * 8 + lists.len() * 64);
    bytes.extend_from_slice(REVISION_DOMAIN);
    bytes.push(scorer_code(scorer));
    bytes.extend_from_slice(&(scorer_revision.len() as u64).to_le_bytes());
    bytes.extend_from_slice(scorer_revision.as_bytes());
    bytes.extend_from_slice(&settings.min_per_group.to_le_bytes());
    bytes.extend_from_slice(&(lists.len() as u64).to_le_bytes());
    for list in lists {
        bytes.push(u8::from(list.bad));
        match &list.stratum {
            Stratum::Pooled => {
                bytes.push(0);
                bytes.extend_from_slice(&0_u64.to_le_bytes());
            }
            Stratum::Group(group) => {
                bytes.push(1);
                bytes.extend_from_slice(&(group.len() as u64).to_le_bytes());
                bytes.extend_from_slice(group.as_bytes());
            }
        }
        bytes.extend_from_slice(&list.logs().to_le_bytes());
        for score in &list.scores {
            bytes.extend_from_slice(&score.to_bits().to_le_bytes());
        }
    }
    let mut revision = content_sha256(&bytes);
    revision.truncate(REVISION_CHARS);
    revision
}

impl ConformalCalibrator {
    /// Builds a calibrator from its lists after checking their shape: the fixed order,
    /// one pooled list per label, no empty list, group lists of at least
    /// `min_per_group` and at most the pooled number of logs, and sorted values in
    /// `0.0..=1.0`.
    pub(super) fn assemble(
        scorer: ScorerKind,
        scorer_revision: String,
        settings: CalibrationSettings,
        parts: Vec<(bool, Stratum, Vec<f64>)>,
    ) -> Result<Self, String> {
        if settings.min_per_group == 0 {
            return Err("min_per_group is 0".into());
        }
        let mut pooled = [None, None];
        let mut groups: [BTreeMap<String, usize>; 2] = [BTreeMap::new(), BTreeMap::new()];
        let mut shortest = [u64::MAX; 2];
        let mut previous: Option<(bool, &Stratum)> = None;
        for (index, (bad, stratum, scores)) in parts.iter().enumerate() {
            let label = usize::from(*bad);
            let name = format!(
                "list {index} ({} {stratum})",
                if *bad { "bad" } else { "good" }
            );
            let in_order = match (previous, stratum) {
                (None, Stratum::Pooled) => !*bad,
                (Some((before, _)), Stratum::Pooled) => !before && *bad,
                (Some((before, Stratum::Pooled)), Stratum::Group(_)) => before == *bad,
                (Some((before, Stratum::Group(earlier))), Stratum::Group(group)) => {
                    before == *bad && earlier.as_bytes() < group.as_bytes()
                }
                (None, Stratum::Group(_)) => false,
            };
            if !in_order {
                return Err(format!("{name} is out of order"));
            }
            previous = Some((*bad, stratum));
            if scores.is_empty() {
                return Err(format!("{name} is empty"));
            }
            if !scores.iter().all(|score| (0.0..=1.0).contains(score)) {
                return Err(format!("{name} holds a value outside 0 to 1"));
            }
            if !scores.windows(2).all(|pair| pair[0] <= pair[1]) {
                return Err(format!("{name} is not sorted"));
            }
            let logs = scores.len() as u64;
            match stratum {
                Stratum::Pooled => pooled[label] = Some(index),
                Stratum::Group(group) => {
                    let all = pooled[label].map_or(0, |pooled| parts[pooled].2.len() as u64);
                    if logs < u64::from(settings.min_per_group) || logs > all {
                        return Err(format!(
                            "{name} holds {logs} logs, outside the minimum per group of {} \
                             and the {all} logs of its label",
                            settings.min_per_group
                        ));
                    }
                    groups[label].insert(group.clone(), index);
                }
            }
            shortest[label] = shortest[label].min(logs);
        }
        let [Some(good), Some(bad)] = pooled else {
            return Err("the pooled list of a label is missing".into());
        };

        let lists = parts
            .into_iter()
            .map(|(bad, stratum, scores)| List {
                bad,
                stratum,
                scores,
            })
            .collect::<Vec<_>>();
        let revision = revision_of(scorer, &scorer_revision, &settings, &lists);
        Ok(Self {
            scorer,
            scorer_revision,
            settings,
            lists,
            pooled: [good, bad],
            groups,
            shortest,
            smallest_supported: smallest_rate(shortest[0].min(shortest[1])),
            revision,
        })
    }
}
