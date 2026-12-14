//! Evaluation across arrangements and routing modes.
//! Workers report progress as their folds finish.

use super::{
    Arrangement, ArrangementResult, EvalLogs, EvalSettings, FoldResult, FoldTiming, ModeResult,
    evaluate_fold, invalid,
};
use l2d_core::memory::PROCESS_BASELINE_BYTES;
use l2d_core::{L2dError, MemoryBudget, MemorySettings};
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

/// Evaluates every fold of every arrangement in every mode, on `workers` threads.
///
/// The result has one entry per arrangement, in it one per mode, in it one per fold,
/// each in the order given. The number of workers changes no figure: a fold is
/// evaluated by one thread from start to end, and no fold reads another's result.
///
/// Memory: what `budget` leaves is divided equally between the workers, and each
/// worker's fits and calibrations are checked against its share. The caller's budget
/// should hold what the caller keeps (`EvalLogs::held_bytes` and the logs frame).
///
/// No worker is [`L2dError::InvalidInput`]; a share of nothing is
/// [`L2dError::Refused`]. The first fold that fails, in the order above, gives the
/// error.
pub fn evaluate(
    data: &EvalLogs,
    arrangements: &[Arrangement],
    modes: &[EvalSettings],
    workers: usize,
    budget: &MemoryBudget,
) -> Result<Vec<ArrangementResult>, L2dError> {
    evaluate_with_progress(data, arrangements, modes, workers, budget, &|_| {})
}

/// A fold of an evaluation that has just ended.
#[derive(Debug, Clone)]
pub struct Progress {
    /// Index of the arrangement, of the mode and of the fold.
    pub arrangement: usize,
    pub mode: usize,
    pub fold: usize,
    /// Folds ended so far, this one included, and folds in all.
    pub done: usize,
    pub total: usize,
    pub timing: FoldTiming,
}

/// [`evaluate`], calling `progress` from the worker threads after every fold that ends
/// well. `progress` changes no result.
pub fn evaluate_with_progress(
    data: &EvalLogs,
    arrangements: &[Arrangement],
    modes: &[EvalSettings],
    workers: usize,
    budget: &MemoryBudget,
    progress: &(dyn Fn(Progress) + Sync),
) -> Result<Vec<ArrangementResult>, L2dError> {
    let guard = l2d_core::resource::ResourceGuard::tracked(
        "fold evaluation",
        l2d_core::resource::busy_choice(),
        budget.usage(),
    )?;
    if workers == 0 {
        return invalid("an evaluation needs at least one worker".into());
    }
    let mut tasks = Vec::new();
    for (arrangement, plan) in arrangements.iter().enumerate() {
        for mode in 0..modes.len() {
            for fold in 0..plan.folds.len() {
                tasks.push((arrangement, mode, fold));
            }
        }
    }
    let workers = workers.min(tasks.len().max(1));
    let share = budget.left_bytes() / workers as u64;
    if share == 0 {
        return Err(L2dError::Refused {
            reason: format!(
                "the memory limit of {} bytes leaves nothing for {workers} workers of the \
                 evaluation",
                budget.limit_bytes()
            ),
        });
    }
    let mut budgets = Vec::with_capacity(workers);
    for _ in 0..workers {
        budgets.push(MemoryBudget::observe(&MemorySettings {
            memory_limit_bytes: Some(share + PROCESS_BASELINE_BYTES),
            ..MemorySettings::default()
        })?);
    }

    let next = AtomicUsize::new(0);
    let usages: Vec<_> = budgets.iter().map(MemoryBudget::usage).collect();
    let done = AtomicUsize::new(0);
    let failed = AtomicBool::new(false);
    let slots: Mutex<Vec<Option<Result<FoldResult, L2dError>>>> =
        Mutex::new((0..tasks.len()).map(|_| None).collect());
    std::thread::scope(|scope| {
        for mut own in budgets {
            let (next, done, failed, slots, tasks) = (&next, &done, &failed, &slots, &tasks);
            scope.spawn(move || {
                loop {
                    let index = next.fetch_add(1, Ordering::SeqCst);
                    if index >= tasks.len() || failed.load(Ordering::SeqCst) {
                        break;
                    }
                    let (arrangement, mode, fold) = tasks[index];
                    let plan = &arrangements[arrangement];
                    let mask = plan.folds.mask(fold, data.groups());
                    let result = evaluate_fold(data, &mask, &plan.together, &modes[mode], &mut own);
                    match &result {
                        Ok(result) => progress(Progress {
                            arrangement,
                            mode,
                            fold,
                            done: done.fetch_add(1, Ordering::SeqCst) + 1,
                            total: tasks.len(),
                            timing: result.timing.clone(),
                        }),
                        Err(_) => failed.store(true, Ordering::SeqCst),
                    }
                    slots
                        .lock()
                        .unwrap_or_else(|poisoned| poisoned.into_inner())[index] = Some(result);
                }
            });
        }
    });

    // Workers execute concurrently. Sum their counted peaks as a conservative
    // bound, retaining the parent's already-held data and only one process baseline.
    budget.count_peak(
        usages
            .iter()
            .map(|usage| {
                usage
                    .report()
                    .counted_peak_bytes
                    .saturating_sub(PROCESS_BASELINE_BYTES)
            })
            .sum(),
    );
    let mut slots = slots
        .into_inner()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    if let Some(error) = slots.iter_mut().find_map(|slot| match slot {
        Some(Err(_)) => slot.take().and_then(Result::err),
        _ => None,
    }) {
        return Err(error);
    }
    let mut results = slots.into_iter();
    let mut found = Vec::with_capacity(arrangements.len());
    for plan in arrangements {
        let mut by_mode = Vec::with_capacity(modes.len());
        for _ in modes {
            let mut folds = Vec::with_capacity(plan.folds.len());
            for _ in 0..plan.folds.len() {
                match results.next() {
                    Some(Some(Ok(fold))) => folds.push(fold),
                    _ => {
                        return Err(L2dError::Runtime {
                            detail: "a fold of the evaluation has no result".into(),
                        });
                    }
                }
            }
            by_mode.push(ModeResult { folds });
        }
        found.push(ArrangementResult { modes: by_mode });
    }
    guard.finish()?;
    Ok(found)
}
