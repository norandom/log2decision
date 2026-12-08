//! What a triage run is asked (`TriageSettings`, with `TriageCalibration`) and the run
//! (`triage`, `triage_with`): the checks of the scorers and the calibration, the memory
//! triage holds beside its batches, the scoring and the result.

use l2d_core::{L2dError, LogsFrame, MemoryBudget, MemorySettings};

use crate::ScorerKind;
use crate::conformal::ConformalCalibrator;
use crate::scorer::{Scorer, ScoringCost};

use super::result::assemble;
use super::scoring::score_in_batches;
use super::{
    EVIDENCE_COLUMN_BYTES, OTHER_SCORER_ROW_BYTES, RESULT_ROW_BYTES, TriageError, TriageResult,
};

// Named by intra-doc links only.
#[cfg(doc)]
use crate::scorer::check_scores;

/// A calibration and the error rate its label sets are made for.
#[derive(Debug, Clone, Copy)]
pub struct TriageCalibration<'c> {
    pub calibrator: &'c ConformalCalibrator,
    pub error_rate: f32,
}

/// What a triage run is asked to do.
#[derive(Debug, Clone, Copy)]
pub struct TriageSettings<'c> {
    /// The scorer whose ratio ranks the logs and is judged by the calibration.
    pub primary: ScorerKind,
    /// The review budget: how many logs (rows of the logs frame) go to review.
    pub review_budget: Option<u64>,
    /// The calibration of the primary scorer, if the logs are placed by label set.
    pub calibration: Option<TriageCalibration<'c>>,
}

/// Triage under a memory budget observed now. See [`triage_with`].
pub fn triage(
    logs: &LogsFrame,
    scorers: &mut [&mut dyn Scorer],
    settings: &TriageSettings<'_>,
) -> Result<TriageResult, TriageError> {
    let mut budget =
        MemoryBudget::observe(&MemorySettings::default()).map_err(TriageError::Memory)?;
    triage_with(logs, scorers, settings, &mut budget)
}

/// Triage of `logs` by `scorers` under `budget`: the module documentation says where
/// each log goes.
///
/// `logs` is not altered and nothing is written anywhere (requirement 6.9). The same
/// logs, scorers and settings give the same result, whatever the batch size
/// (requirements 11.10, 12.6).
///
/// - No scorer, two scorers of one kind, or a primary kind that is not among them is
///   [`TriageError::InvalidScorers`].
/// - A calibration made for another scorer than the primary one, or an error rate it
///   does not support, is [`TriageError::Calibration`].
/// - A memory limit that does not leave what triage holds or the smallest batch is
///   [`TriageError::Memory`].
/// - A scorer's failure is [`TriageError::Scorer`]; a scores frame that breaks the
///   contract ([`check_scores`]) is [`TriageError::Scores`].
///
/// The first three are found before any log is scored.
pub fn triage_with(
    logs: &LogsFrame,
    scorers: &mut [&mut dyn Scorer],
    settings: &TriageSettings<'_>,
    budget: &mut MemoryBudget,
) -> Result<TriageResult, TriageError> {
    let kinds: Vec<ScorerKind> = scorers.iter().map(|scorer| scorer.kind()).collect();
    let invalid = |detail: String| Err(TriageError::InvalidScorers { detail });
    if kinds.is_empty() {
        return invalid("triage needs at least one scorer".into());
    }
    if let Some(twice) = kinds
        .iter()
        .enumerate()
        .find(|(index, kind)| kinds[..*index].contains(kind))
        .map(|(_, kind)| kind)
    {
        return invalid(format!(
            "the {} scorer was given more than once",
            twice.as_str()
        ));
    }
    let Some(primary) = kinds.iter().position(|kind| *kind == settings.primary) else {
        return invalid(format!(
            "the primary scorer is the {} scorer, which is not among the scorers given ({})",
            settings.primary.as_str(),
            kinds
                .iter()
                .map(|kind| kind.as_str())
                .collect::<Vec<_>>()
                .join(", ")
        ));
    };
    if let Some(calibration) = &settings.calibration {
        calibration
            .calibrator
            .require_scorer(settings.primary, scorers[primary].revision())
            .map_err(TriageError::Calibration)?;
        calibration
            .calibrator
            .require_error_rate(calibration.error_rate)
            .map_err(TriageError::Calibration)?;
    }

    // What triage holds beside its batches (module documentation).
    let rows = logs.len() as u64;
    let costs: Vec<ScoringCost> = scorers.iter().map(|scorer| scorer.cost(logs)).collect();
    let per_log = RESULT_ROW_BYTES
        .saturating_add(OTHER_SCORER_ROW_BYTES.saturating_mul(kinds.len() as u64 - 1))
        .saturating_add(costs[primary].evidence_row_bytes.saturating_mul(3));
    let result_bytes = rows.saturating_mul(per_log);
    let fixed_bytes = costs
        .iter()
        .fold(0_u64, |sum, cost| sum.saturating_add(cost.fixed_bytes))
        .saturating_add(
            EVIDENCE_COLUMN_BYTES.saturating_mul(u64::from(costs[primary].evidence_columns)),
        );
    let calibration_bytes = settings
        .calibration
        .map_or(0, |calibration| calibration.calibrator.held_bytes());
    let own = result_bytes
        .saturating_add(fixed_bytes)
        .saturating_add(calibration_bytes);
    let left = budget.left_bytes();
    if left < own {
        return Err(TriageError::Memory(L2dError::Refused {
            reason: format!(
                "triage holds {own} bytes beside its batches: {result_bytes} bytes for the \
                 result of {rows} logs ({per_log} bytes each), {fixed_bytes} bytes for its \
                 scorers and their evidence columns, and {calibration_bytes} bytes for the calibration; but {left} bytes \
                 are left of the memory limit of {} bytes; no log was scored",
                budget.limit_bytes()
            ),
        }));
    }
    let row_bytes = costs.iter().map(|cost| cost.row_bytes).max().unwrap_or(0);

    // What the caller holds already (its frames) stays counted while triage runs.
    let held = budget.held_bytes();
    budget.hold(held.saturating_add(own));
    let stated = costs[primary].evidence_columns;
    let scored = score_in_batches(logs, scorers, primary, settings, budget, row_bytes, stated);
    budget.hold(held);
    let (kept, plan) = scored?;

    assemble(logs, kept, plan, &kinds, primary, settings, own)
}
