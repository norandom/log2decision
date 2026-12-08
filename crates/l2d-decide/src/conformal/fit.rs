//! Fitting a calibration: on a calibration points frame under a memory budget (the
//! lists counted, filled in row order and sorted), and on the ratios a scorer gives
//! labelled logs, for the baseline scorer after its held-out check and for any scorer
//! through the `Scorer` contract.

use std::collections::BTreeMap;

use l2d_baseline::BaselineScorer;
use l2d_core::polars::prelude::{Column, DataFrame, DataType, IntoLazy, PolarsError, col, len};
use l2d_core::{InputSummary, L2dError, Label, LogsFrame, MemoryBudget, MemorySettings};

use crate::ScorerKind;
use crate::scorer::{Scorer, check_scores};

use super::p_value::{nonconformity, usable_ratio};
use super::points::check_points;
use super::{
    COUNT, CalibrationError, CalibrationSettings, ConformalCalibrator, OPERATION, POINTS_GROUP,
    POINTS_LABEL, POINTS_RATIO, SCORING_BYTES_PER_ROW, Stratum, calibration_points,
    estimated_bytes, held_out_logs, internal, string_bytes,
};

// Named by intra-doc links only.
#[cfg(doc)]
use super::{points_schema, require_held_out};

impl ConformalCalibrator {
    /// Calibrates under a memory budget observed now with the default settings. See
    /// [`ConformalCalibrator::fit_with`].
    pub fn fit(
        points: &DataFrame,
        scorer: ScorerKind,
        scorer_revision: &str,
        settings: &CalibrationSettings,
    ) -> Result<Self, CalibrationError> {
        let budget =
            MemoryBudget::observe(&MemorySettings::default()).map_err(CalibrationError::Memory)?;
        Self::fit_with(points, scorer, scorer_revision, settings, &budget)
    }

    /// Calibrates the scorer of the given kind and revision on `points`, the
    /// calibration points frame ([`points_schema`]): one row per calibration log with
    /// the scorer's ratio, the label and the group key. Rows labelled `unknown` are not
    /// calibration logs and are ignored; the order of the rows does not matter.
    ///
    /// The caller has made sure that the scorer was not fitted on these logs
    /// ([`require_held_out`]; [`ConformalCalibrator::fit_baseline`] does both).
    ///
    /// - A frame with other columns, a null ratio or label, a label that is not one of
    ///   the three names, or a ratio outside `0.0..=1.0` is
    ///   [`CalibrationError::InvalidPoints`].
    /// - No good or no bad calibration log is [`CalibrationError::TooFewLogs`] with
    ///   the counts found and 1 as the smallest supported rate.
    /// - A calibration whose [`estimated_bytes`] exceed what `budget` leaves is
    ///   [`CalibrationError::Memory`], before anything is allocated.
    pub fn fit_with(
        points: &DataFrame,
        scorer: ScorerKind,
        scorer_revision: &str,
        settings: &CalibrationSettings,
        budget: &MemoryBudget,
    ) -> Result<Self, CalibrationError> {
        if settings.min_per_group == 0 {
            return Err(CalibrationError::InvalidSettings {
                detail: "a group needs at least 1 calibration log of a label for a list of \
                         its own; min_per_group is 0"
                    .into(),
            });
        }
        check_points(points)?;
        let polars = |error: PolarsError| internal("reading the calibration points", error);
        let group_bytes = points
            .column(POINTS_GROUP)
            .and_then(string_bytes)
            .map_err(polars)?;
        budget
            .require_whole(
                estimated_bytes(points.height() as u64, group_bytes),
                OPERATION,
            )
            .map_err(CalibrationError::Memory)?;

        // How many calibration logs each label has in each group, counted in Polars.
        let counts = points
            .clone()
            .lazy()
            .group_by_stable([col(POINTS_LABEL), col(POINTS_GROUP)])
            .agg([len().cast(DataType::UInt64).alias(COUNT)])
            .collect()
            .map_err(polars)?;
        let count_labels = counts
            .column(POINTS_LABEL)
            .and_then(Column::str)
            .map_err(polars)?;
        let count_groups = counts
            .column(POINTS_GROUP)
            .and_then(Column::str)
            .map_err(polars)?;
        let count_logs = counts.column(COUNT).and_then(Column::u64).map_err(polars)?;
        let mut totals = [0_u64; 2];
        let mut own: [BTreeMap<String, Vec<f64>>; 2] = [BTreeMap::new(), BTreeMap::new()];
        for ((label, group), logs) in count_labels
            .iter()
            .zip(count_groups.iter())
            .zip(count_logs.iter())
        {
            let (Some(label), Some(logs)) = (label, logs) else {
                return Err(internal(
                    "counting the calibration points",
                    "a count without a label",
                ));
            };
            let bad = match Label::from_name(label) {
                Some(Label::Good) => false,
                Some(Label::Bad) => true,
                Some(Label::Unknown) => continue,
                None => {
                    return Err(CalibrationError::InvalidPoints {
                        detail: format!("label '{label}' is not good, bad or unknown"),
                    });
                }
            };
            totals[usize::from(bad)] += logs;
            if let Some(group) = group
                && logs >= u64::from(settings.min_per_group)
            {
                own[usize::from(bad)].insert(group.to_owned(), Vec::with_capacity(logs as usize));
            }
        }
        drop(counts);

        // The values, list by list, in row order.
        let ratios = points
            .column(POINTS_RATIO)
            .and_then(Column::f32)
            .map_err(polars)?;
        let labels = points
            .column(POINTS_LABEL)
            .and_then(Column::str)
            .map_err(polars)?;
        let groups = points
            .column(POINTS_GROUP)
            .and_then(Column::str)
            .map_err(polars)?;
        let mut pooled = [
            Vec::with_capacity(totals[0] as usize),
            Vec::with_capacity(totals[1] as usize),
        ];
        for (row, ((ratio, label), group)) in ratios
            .iter()
            .zip(labels.iter())
            .zip(groups.iter())
            .enumerate()
        {
            let ratio = ratio.filter(|ratio| usable_ratio(*ratio)).ok_or_else(|| {
                CalibrationError::InvalidPoints {
                    detail: format!(
                        "row {row}: a ratio lies between 0 and 1; got {}",
                        ratio.map_or("null".to_owned(), |ratio| ratio.to_string())
                    ),
                }
            })?;
            let bad = match label.and_then(Label::from_name) {
                Some(Label::Good) => false,
                Some(Label::Bad) => true,
                _ => continue,
            };
            let value = nonconformity(ratio, bad);
            pooled[usize::from(bad)].push(value);
            if let Some(list) = group.and_then(|group| own[usize::from(bad)].get_mut(group)) {
                list.push(value);
            }
        }
        if totals[0] == 0 || totals[1] == 0 {
            return Err(CalibrationError::TooFewLogs {
                good: totals[0],
                bad: totals[1],
                smallest_supported: 1.0,
            });
        }

        let mut parts = Vec::with_capacity(2 + own[0].len() + own[1].len());
        for (bad, (pooled, own)) in [false, true].into_iter().zip(pooled.into_iter().zip(own)) {
            parts.push((bad, Stratum::Pooled, pooled));
            for (group, scores) in own {
                parts.push((bad, Stratum::Group(group), scores));
            }
        }
        for (_, _, scores) in &mut parts {
            scores.sort_unstable_by(f64::total_cmp);
        }
        Self::assemble(scorer, scorer_revision.to_owned(), *settings, parts)
            .map_err(|detail| internal("building the lists", detail))
    }

    /// Calibrates the baseline scorer on `logs`: checks that the scorer was not fitted
    /// on them ([`held_out_logs`] with `inputs`, the summaries of the sources `logs`
    /// was read from: the whole-input check, and since task 1.11 every log whose text
    /// the scorer was fitted on is left out), scores the rest and calibrates on those
    /// labelled good or bad. See [`ConformalCalibrator::fit_with`]. A caller that
    /// reports how many logs were left out calls [`held_out_logs`] itself and then
    /// [`ConformalCalibrator::fit_scorer`], as `l2d calibrate` does.
    pub fn fit_baseline(
        scorer: &BaselineScorer,
        logs: &LogsFrame,
        inputs: &[InputSummary],
        settings: &CalibrationSettings,
        budget: &MemoryBudget,
    ) -> Result<Self, CalibrationError> {
        let (logs, _) = held_out_logs(scorer, logs, inputs, budget)?;
        let scoring_bytes = (logs.len() as u64).saturating_mul(SCORING_BYTES_PER_ROW);
        Self::fit_scored(
            scorer.kind(),
            scorer.revision(),
            |logs| scorer.score(logs),
            scoring_bytes,
            &logs,
            settings,
            budget,
        )
    }

    /// Calibrates any scorer on `logs` through the [`Scorer`] contract: scores the
    /// rows, leaves out those the scorer abstained on ([`calibration_points`]) and
    /// calibrates on the rest that are labelled good or bad. See
    /// [`ConformalCalibrator::fit_with`].
    ///
    /// This is what [`ConformalCalibrator::fit_baseline`] does after its check of the
    /// inputs. The caller has made sure that the scorer was not fitted on these logs:
    /// [`require_held_out`] knows the baseline scorer only. The memory asked for is
    /// that of the calibration plus what the scorer says scoring all of `logs` at once
    /// costs ([`Scorer::cost`]).
    pub fn fit_scorer(
        scorer: &mut dyn Scorer,
        logs: &LogsFrame,
        settings: &CalibrationSettings,
        budget: &MemoryBudget,
    ) -> Result<Self, CalibrationError> {
        let kind = scorer.kind();
        let revision = scorer.revision().to_owned();
        let cost = scorer.cost(logs);
        let scoring_bytes = cost.fixed_bytes.saturating_add(
            (logs.len() as u64)
                .saturating_mul(cost.row_bytes.saturating_add(cost.evidence_row_bytes)),
        );
        Self::fit_scored(
            kind,
            &revision,
            |logs| scorer.score(logs),
            scoring_bytes,
            logs,
            settings,
            budget,
        )
    }

    /// The common path of [`ConformalCalibrator::fit_baseline`] and
    /// [`ConformalCalibrator::fit_scorer`]: the memory check, the scores of `score`,
    /// the calibration points without the abstentions, the calibration.
    fn fit_scored(
        kind: ScorerKind,
        revision: &str,
        score: impl FnOnce(&LogsFrame) -> Result<DataFrame, L2dError>,
        scoring_bytes: u64,
        logs: &LogsFrame,
        settings: &CalibrationSettings,
        budget: &MemoryBudget,
    ) -> Result<Self, CalibrationError> {
        let rows = logs.len() as u64;
        let group_bytes = logs
            .frame()
            .column(LogsFrame::GROUP)
            .and_then(string_bytes)
            .map_err(|error| internal("building the calibration points", error))?;
        budget
            .require_whole(
                estimated_bytes(rows, group_bytes).saturating_add(scoring_bytes),
                OPERATION,
            )
            .map_err(CalibrationError::Memory)?;

        let scores = score(logs).map_err(CalibrationError::Scorer)?;
        check_scores(&scores, logs, kind).map_err(|detail| {
            CalibrationError::Scorer(L2dError::Runtime {
                detail: format!(
                    "the {} scorer returned an unusable scores frame: {detail}",
                    kind.as_str()
                ),
            })
        })?;
        let points = calibration_points(&scores, logs)?;
        drop(scores);
        Self::fit_with(&points, kind, revision, settings, budget)
    }
}
