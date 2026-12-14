//! Single-threaded cost measurement.
//! A fit and scoring pass are timed before evaluating the folds.

use l2d_baseline::BaselineScorer;
use l2d_core::{L2dError, LogRecord, LogsFrame, MemoryBudget};
use l2d_eval::evaluate::{Arrangement, EvalLogs, EvalSettings};
use l2d_eval::report::routing_name;
use serde_json::{Value, json};
use std::time::Instant;

// ---------------------------------------------------------------------------------------
// Cost (requirement 9.4), measured on one thread before the folds are evaluated
// ---------------------------------------------------------------------------------------

pub(super) fn cost(
    data: &EvalLogs,
    plan: &Arrangement,
    modes: &[EvalSettings],
    budget: &MemoryBudget,
) -> Result<Value, L2dError> {
    let mask = plan.folds.mask(0, data.groups());
    let side = |held: bool| -> Result<LogsFrame, L2dError> {
        let records: Vec<LogRecord> = data
            .records()
            .iter()
            .zip(&mask)
            .filter(|(_, in_fold)| **in_fold == held)
            .map(|(record, _)| record.clone())
            .collect();
        LogsFrame::from_records(&records)
    };
    let (fitting, held) = (side(false)?, side(true)?);
    let first_text = data
        .records()
        .iter()
        .zip(&mask)
        .find(|(_, in_fold)| **in_fold)
        .map(|(record, _)| record.text.clone())
        .unwrap_or_default();
    let mut found = Vec::new();
    for settings in modes {
        let started = Instant::now();
        let scorer = BaselineScorer::fit_with(&fitting, &[], &settings.baseline, budget)?;
        let fit_seconds = started.elapsed().as_secs_f64();
        let started = Instant::now();
        let _ = scorer.ratio(&first_text);
        let first_result_ms = started.elapsed().as_secs_f64() * 1_000.0;
        let mut rates = Vec::new();
        for _ in 0..3 {
            let started = Instant::now();
            let scores = scorer.score(&held)?;
            let seconds = started.elapsed().as_secs_f64();
            rates.push(scores.height() as f64 / seconds);
        }
        rates.sort_by(f64::total_cmp);
        let report = scorer.fit_report();
        eprintln!(
            "cost {}: fit of {} logs {fit_seconds:.2} s ({} iterations), scoring {:.0} logs/s",
            routing_name(settings.baseline.routing),
            report.rows,
            report.iterations,
            rates[1]
        );
        found.push(json!({
            "routing": routing_name(settings.baseline.routing),
            "penalty": settings.baseline.l2,
            "fitting_logs": report.rows,
            "fit_wall_seconds": fit_seconds,
            "fit_iterations": report.iterations,
            "fit_estimated_bytes": report.estimated_bytes,
            "scored_logs": held.len(),
            "scoring_logs_per_second": { "lowest": rates[0], "median": rates[1], "highest": rates[2] },
            "first_result_ms_after_the_fit": first_result_ms,
        }));
    }
    Ok(json!({
        "what": "arrangement a-grouped-5, fold 0, default penalty; one thread, nothing else \
                 running in this process; scoring is the scores frame of the held-out side, \
                 three times",
        "energy_proxy": "process CPU time was not measured; this section runs on one thread, \
                         so its CPU time is at most its wall time",
        "modes": found,
    }))
}
