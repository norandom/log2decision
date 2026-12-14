//! Fitting and scoring on the separated sides of a fold.
//! Inner folds select the penalty and supply the calibration logs.

use super::held_metrics::block;
use super::{
    CalibrationResult, Coverage, EvalSettings, FitNote, FoldTiming, InnerChoice, InnerScore, Seed,
    Seeds, Side,
};
use crate::metrics::{log_loss_sum, spread};
use crate::split::{Folds, units};
use l2d_baseline::{BaselineScorer, BaselineSettings, Termination};
use l2d_core::polars::prelude::Column;
use l2d_core::{L2dError, MemoryBudget};
use l2d_decide::conformal::{CalibrationPoint, points_frame};
use l2d_decide::{CalibrationError, ConformalCalibrator, ScorerKind};
use std::collections::{BTreeMap, BTreeSet};
use std::time::Instant;

/// Fits the baseline scorer on `side` with the L2 penalty `penalty`, under `budget`.
pub(super) fn fit_scorer(
    side: &Side,
    settings: &EvalSettings,
    penalty: f64,
    budget: &MemoryBudget,
    timing: &mut FoldTiming,
) -> Result<(BaselineScorer, FitNote), L2dError> {
    let baseline = BaselineSettings {
        l2: penalty,
        ..settings.baseline
    };
    let started = Instant::now();
    // No input summary: the folds of one file all carry its hash, so the check of
    // whole inputs says nothing here. The scorer keeps the hash of every text it was
    // fitted on, and `score` below asks it per log.
    let scorer = BaselineScorer::fit_with(&side.frame, &[], &baseline, budget)?;
    timing.fits += 1;
    timing.fit_seconds += started.elapsed().as_secs_f64();
    let report = scorer.fit_report();
    let note = FitNote {
        penalty,
        rows: report.rows,
        good: report.good,
        bad: report.bad,
        iterations: report.iterations,
        termination: match report.termination {
            Termination::Converged => "converged",
            Termination::IterationCap => "iteration_cap",
            Termination::LineSearchStopped => "line_search_stopped",
        }
        .to_string(),
        gradient_converged: scorer.gradient_converged(),
        no_feature_rows: report.no_feature_rows,
        estimated_bytes: report.estimated_bytes,
    };
    Ok((scorer, note))
}

/// The ratio `scorer` gives each log of `side`, after the check that it was fitted on
/// none of them (requirement 11.1 and the leakage rule of the evaluation).
pub(super) fn score(
    scorer: &BaselineScorer,
    side: &Side,
    timing: &mut FoldTiming,
) -> Result<Vec<f32>, L2dError> {
    let started = Instant::now();
    for record in &side.records {
        if scorer.was_fitted_on_text(&record.text) != Some(false) {
            return Err(L2dError::Runtime {
                detail: format!(
                    "the split leaks: the log first seen at position {} of the input is to be \
                     scored by a scorer that was fitted on its text (or that cannot say which \
                     texts it was fitted on)",
                    record.first_position
                ),
            });
        }
    }
    let failed = |error: &dyn std::fmt::Display| L2dError::Runtime {
        detail: format!("reading the scores frame failed: {error}"),
    };
    let scores = scorer.score(&side.frame)?;
    let column = scores
        .column("ratio")
        .and_then(Column::f32)
        .map_err(|error| failed(&error))?;
    let mut ratios = Vec::with_capacity(side.len());
    for ratio in column.iter() {
        match ratio {
            Some(ratio) if (0.0..=1.0).contains(&ratio) => ratios.push(ratio),
            other => {
                return Err(failed(&format!(
                    "a ratio is {other:?}, not a number from 0 to 1"
                )));
            }
        }
    }
    if ratios.len() != side.len() {
        return Err(failed(&format!(
            "{} ratios for {} logs",
            ratios.len(),
            side.len()
        )));
    }
    timing.score_seconds += started.elapsed().as_secs_f64();
    Ok(ratios)
}

/// Step 1 of a fold: the choice of the penalty on the fitting side. It is given the
/// fitting side and nothing else.
pub(super) fn choose_penalty(
    fitting: &Side,
    together: &[Vec<String>],
    settings: &EvalSettings,
    budget: &MemoryBudget,
    timing: &mut FoldTiming,
) -> Result<(InnerChoice, Seeds), L2dError> {
    let folds = Folds::balanced(&units(&fitting.groups, together)?, settings.inner_folds)?;
    let mixed = fitting.mixed_groups();
    let grid = settings.penalties.len();
    let mut loss = vec![0.0_f64; grid];
    let mut areas: Vec<Vec<f64>> = vec![Vec::new(); grid];
    let mut fits: Vec<Vec<FitNote>> = vec![Vec::new(); grid];
    let mut seeds = None;
    for inner in 0..folds.len() {
        let mask = folds.mask(inner, &fitting.groups);
        let fitted = fitting.part(&mask, false)?;
        let scored = fitting.part(&mask, true)?;
        let in_mixed: Vec<usize> = (0..scored.len())
            .filter(|&row| mixed.contains(scored.groups[row].as_str()))
            .collect();
        let mut kept = Vec::new();
        for (index, &penalty) in settings.penalties.iter().enumerate() {
            let (scorer, fit) = fit_scorer(&fitted, settings, penalty, budget, timing).map_err(
                |error| match error {
                    L2dError::Refused { reason } => L2dError::Refused {
                        reason: format!(
                            "inner fold {inner} of the choice of the penalty: {reason}"
                        ),
                    },
                    other => other,
                },
            )?;
            let ratios = score(&scorer, &scored, timing)?;
            loss[index] += log_loss_sum(&ratios, &scored.bad);
            if let Some(area) = block(&scored.bad, &ratios, &in_mixed).roc_auc {
                areas[index].push(area);
            }
            fits[index].push(fit.clone());
            if inner == 0 {
                kept.push(Seed {
                    penalty,
                    scorer,
                    fit,
                    ratios,
                });
            }
        }
        if inner == 0 {
            seeds = Some(Seeds {
                groups: folds.held_out(0).clone(),
                logs: scored,
                by_penalty: kept,
            });
        }
    }
    let scores: Vec<InnerScore> = settings
        .penalties
        .iter()
        .zip(loss)
        .zip(areas)
        .zip(fits)
        .map(|(((&penalty, loss), areas), fits)| InnerScore {
            penalty,
            log_loss: loss / fitting.len() as f64,
            roc_auc: spread(&areas).map(|spread| spread.mean),
            fits,
        })
        .collect();
    let chosen = scores
        .iter()
        .min_by(|a, b| {
            a.log_loss
                .total_cmp(&b.log_loss)
                .then_with(|| a.penalty.total_cmp(&b.penalty))
        })
        .expect("the grid is not empty")
        .penalty;
    let chosen_by_roc_auc = scores
        .iter()
        .filter_map(|score| score.roc_auc.map(|area| (area, score.penalty)))
        .max_by(|a, b| a.0.total_cmp(&b.0).then_with(|| b.1.total_cmp(&a.1)))
        .map(|(_, penalty)| penalty);
    Ok((
        InnerChoice {
            folds: (0..folds.len())
                .map(|inner| folds.held_out(inner).clone())
                .collect(),
            scores,
            chosen,
            chosen_by_roc_auc,
        },
        seeds.expect("there are at least 2 inner folds"),
    ))
}

/// Step 3 of a fold: the scorer of `penalty` that has not seen the calibration logs is
/// calibrated on them and judges the held-out logs (requirement 11.8).
pub(super) fn calibrate(
    seeds: &Seeds,
    penalty: f64,
    held: &Side,
    mixed: &BTreeSet<String>,
    settings: &EvalSettings,
    budget: &MemoryBudget,
    timing: &mut FoldTiming,
) -> Result<CalibrationResult, L2dError> {
    let seed = seeds
        .by_penalty
        .iter()
        .find(|seed| seed.penalty == penalty)
        .expect("a scorer was kept for every penalty of the grid");
    let bad = seeds.logs.bad.iter().filter(|bad| **bad).count() as u64;
    let mut result = CalibrationResult {
        penalty,
        fit: seed.fit.clone(),
        calibration_groups: seeds.groups.clone(),
        calibration_logs: [seeds.logs.len() as u64 - bad, bad],
        lists: 0,
        smallest_supported: None,
        refused: None,
        overall: Coverage::default(),
        cross_endpoint: Coverage::default(),
        single_label: Coverage::default(),
        per_group: BTreeMap::new(),
        label_sets: Vec::new(),
    };
    let points: Vec<CalibrationPoint> = seeds
        .logs
        .records
        .iter()
        .zip(&seed.ratios)
        .map(|(record, &ratio)| CalibrationPoint {
            ratio,
            label: record.label,
            group: record.group.clone(),
        })
        .collect();
    let points = points_frame(&points)?;
    let calibrator = match ConformalCalibrator::fit_with(
        &points,
        ScorerKind::Baseline,
        seed.scorer.revision(),
        &settings.calibration,
        budget,
    ) {
        Ok(calibrator) => calibrator,
        Err(CalibrationError::Memory(refusal)) => return Err(refusal),
        Err(error) => {
            result.refused = Some(format!("no calibration: {error}"));
            return Ok(result);
        }
    };
    result.lists = calibrator.strata().len() as u64;
    result.smallest_supported = Some(calibrator.smallest_supported());
    if let Err(error) = calibrator.require_error_rate(settings.error_rate) {
        result.refused = Some(format!(
            "the error rate {} is not supported: {error}",
            settings.error_rate
        ));
        return Ok(result);
    }
    let ratios = score(&seed.scorer, held, timing)?;
    for ((record, &ratio), (group, &bad)) in held
        .records
        .iter()
        .zip(&ratios)
        .zip(held.groups.iter().zip(&held.bad))
    {
        let decision = calibrator.predict(ratio, record.group.as_deref(), settings.error_rate)?;
        result.overall.add(bad, decision.set);
        if mixed.contains(group) {
            result.cross_endpoint.add(bad, decision.set);
            result
                .per_group
                .entry(group.clone())
                .or_default()
                .add(bad, decision.set);
        } else {
            result.single_label.add(bad, decision.set);
        }
        result.label_sets.push(decision.set);
    }
    Ok(result)
}
