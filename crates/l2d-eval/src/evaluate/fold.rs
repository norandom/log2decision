//! Evaluation of one checked held-out mask.
//! The fold charges the fitting and calibration workspace to its caller's budget.

use super::fitting::{calibrate, choose_penalty, fit_scorer, score};
use super::{
    EvalLogs, EvalSettings, FoldResult, FoldTiming, PenaltyResult, Side, invalid, summarize,
};
use l2d_core::{L2dError, MemoryBudget};
use std::collections::BTreeSet;
use std::time::Instant;

/// Evaluates one fold: the logs whose entry in `held_out` is true are its held-out
/// side, the others its fitting side. See the module documentation for the steps.
///
/// `together` are the sets of group keys that stay on one side in the inner folds.
/// `budget` is asked before every fit and every calibration, and is given back holding
/// what it held.
///
/// [`L2dError::InvalidInput`] for settings out of range, a mask of another length, a
/// side without logs, or a group key on both sides. [`L2dError::Refused`] when a fit
/// does not fit the memory limit or a side has too few logs of a label for a fit.
/// [`L2dError::Runtime`] when a log would be scored by a scorer fitted on its text.
pub fn evaluate_fold(
    data: &EvalLogs,
    held_out: &[bool],
    together: &[Vec<String>],
    settings: &EvalSettings,
    budget: &mut MemoryBudget,
) -> Result<FoldResult, L2dError> {
    settings.validate()?;
    if held_out.len() != data.len() {
        return invalid(format!(
            "the mask of the held-out side has {} entries for {} logs",
            held_out.len(),
            data.len()
        ));
    }
    let held = held_out.iter().filter(|held| **held).count();
    if held == 0 || held == data.len() {
        return invalid(format!(
            "a fold needs logs on both sides; {held} of {} are held out",
            data.len()
        ));
    }
    let held_groups: BTreeSet<&str> = data
        .groups
        .iter()
        .zip(held_out)
        .filter(|(_, held)| **held)
        .map(|(group, _)| group.as_str())
        .collect();
    if let Some((group, _)) = data
        .groups
        .iter()
        .zip(held_out)
        .find(|(group, held)| !**held && held_groups.contains(group.as_str()))
    {
        return invalid(format!(
            "the group key '{group}' has logs on both sides of the split"
        ));
    }
    let before = budget.held_bytes();
    let result = run_fold(data, held_out, together, settings, budget, before);
    budget.hold(before);
    result
}

fn run_fold(
    data: &EvalLogs,
    held_out: &[bool],
    together: &[Vec<String>],
    settings: &EvalSettings,
    budget: &mut MemoryBudget,
    held_before: u64,
) -> Result<FoldResult, L2dError> {
    let started = Instant::now();
    let mut timing = FoldTiming::default();
    let fitting = Side::of(data, |row| !held_out[row])?;
    let held = Side::of(data, |row| held_out[row])?;
    // What the fold keeps beside a fit: its two sides, the two parts of an inner fold
    // (together one more fitting side), and one scorer per penalty for the calibration
    // (weights of at most twice the buckets, 16 bytes per fitted text).
    let scorers = settings.penalties.len() as u64
        * (16 * u64::from(settings.baseline.buckets) + 16 * fitting.len() as u64);
    budget.hold(
        held_before
            .saturating_add(2 * fitting.bytes())
            .saturating_add(held.bytes())
            .saturating_add(scorers),
    );
    let mixed = data.mixed_groups();

    // Step 1, on the fitting side alone, before the held-out side is scored at all.
    let choice = if settings.inner_folds >= 2 {
        Some(choose_penalty(
            &fitting,
            together,
            settings,
            budget,
            &mut timing,
        )?)
    } else {
        None
    };

    // Step 2: every penalty of the grid on the whole fitting side.
    let mut by_penalty = Vec::with_capacity(settings.penalties.len());
    for &penalty in &settings.penalties {
        let (scorer, fit) = fit_scorer(&fitting, settings, penalty, budget, &mut timing)?;
        let ratios = score(&scorer, &held, &mut timing)?;
        let metrics = summarize(
            &held.groups,
            &held.bad,
            &ratios,
            &mixed,
            settings.budget_share,
        );
        by_penalty.push(PenaltyResult {
            penalty,
            fit,
            ratios,
            metrics,
        });
    }

    // Step 3: the calibration at the default and at the chosen penalty.
    let default = settings.baseline.l2;
    let (inner, calibration) = match choice {
        Some((choice, seeds)) => {
            let mut calibration = vec![calibrate(
                &seeds,
                default,
                &held,
                &mixed,
                settings,
                budget,
                &mut timing,
            )?];
            if choice.chosen != default {
                calibration.push(calibrate(
                    &seeds,
                    choice.chosen,
                    &held,
                    &mixed,
                    settings,
                    budget,
                    &mut timing,
                )?);
            }
            (Some(choice), calibration)
        }
        None => (None, Vec::new()),
    };

    timing.total_seconds = started.elapsed().as_secs_f64();
    Ok(FoldResult {
        held_rows: (0..data.len() as u32)
            .filter(|&row| held_out[row as usize])
            .collect(),
        fitting_logs: fitting.len() as u64,
        inner,
        by_penalty,
        calibration,
        default,
        timing,
    })
}
