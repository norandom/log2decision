//! Task 1.12: the grouped evaluation of the baseline scorer on HTTP CSIC 2010.
//!
//! ```text
//! cargo run --release -j 4 -p l2d-eval --example baseline_gate
//! cargo run --release -j 4 -p l2d-eval --example baseline_gate -- --workers 6 --out reports
//! ```
//!
//! Options: `--data <path>` (default `data/csic-2010/csic_database.csv` of the
//! repository), `--out <dir>` (default `reports/` of the repository), `--workers <n>`
//! (default 4), `--memory-limit <size>` (default: half of the free memory).
//!
//! It writes three files into the output directory and nothing anywhere else:
//!
//! - `<date>-csic-2010-baseline.json`: every figure, the settings, the dataset and its
//!   hash, the fold membership. Two runs on the same day write the same bytes.
//! - `<date>-csic-2010-baseline.md`: the same as tables.
//! - `<date>-csic-2010-baseline.run.json`: what was measured about the run itself and
//!   does not repeat: times, cost, memory.
//!
//! Four fold arrangements, all by URL path, fixed by rule before anything is fitted:
//!
//! - `a-grouped-5`: five folds of nearly equal numbers of logs (the task's own).
//! - `b-science-gate-5`: the five folds of the science gate (task 2.1); the membership
//!   is compared with the hashes in its run records.
//! - `c-twins-together-5`: the science gate's rule with `registro.jsp` and `editar.jsp`,
//!   which share one form, as one unit, so they are held out together.
//! - `d-leave-one-endpoint-out`: each path with at least 100 good and 100 bad logs held
//!   out alone, all other paths fitted.
//!
//! Routing modes: `strip` and `keep` with the choice of the penalty and the calibration;
//! `isolate` at the default penalty only.
//!
//! The dataset is data only; nothing in it is executed.

use allocation::PEAK;
use arrangements::{arrangements, modes};
use cost::cost;
use l2d_core::input::content_sha256;
use l2d_core::memory::parse_memory_size;
use l2d_core::{
    Csic2010Adapter, InputAdapter, L2dError, MemoryBudget, MemorySettings, ProjectPaths,
};
use l2d_eval::evaluate::{EvalLogs, GATE_ROC_AUC, Progress, evaluate_with_progress, rule_summary};
use l2d_eval::report::{Dataset, Report, date_of, routing_name, write_report};
use serde_json::json;
use std::collections::BTreeSet;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::atomic::Ordering;
use std::time::{Instant, SystemTime};

mod allocation;
mod arrangements;
mod cost;

struct Options {
    data: Option<PathBuf>,
    out: Option<PathBuf>,
    workers: usize,
    memory: MemorySettings,
}

fn options(args: &[String]) -> Result<Options, L2dError> {
    let invalid = |detail: &str| L2dError::InvalidInput {
        detail: format!(
            "{detail}; usage: baseline_gate [--data PATH] [--out DIR] [--workers N] \
             [--memory-limit SIZE]"
        ),
    };
    let mut found = Options {
        data: None,
        out: None,
        workers: 4,
        memory: MemorySettings::default(),
    };
    for pair in args.chunks(2) {
        match pair {
            [name, value] if name == "--data" => found.data = Some(PathBuf::from(value)),
            [name, value] if name == "--out" => found.out = Some(PathBuf::from(value)),
            [name, value] if name == "--workers" => {
                found.workers = value
                    .parse()
                    .ok()
                    .filter(|workers| *workers > 0)
                    .ok_or_else(|| invalid("unreadable --workers"))?;
            }
            [name, value] if name == "--memory-limit" => {
                found.memory.memory_limit_bytes = Some(parse_memory_size(value)?);
            }
            _ => return Err(invalid("unknown option")),
        }
    }
    Ok(found)
}

// ---------------------------------------------------------------------------------------
// The run
// ---------------------------------------------------------------------------------------

fn run(args: &[String]) -> Result<(), L2dError> {
    let options = options(args)?;
    // The repository: two levels above this crate.
    let root = Path::new(env!("CARGO_MANIFEST_DIR"))
        .ancestors()
        .nth(2)
        .unwrap_or(Path::new("."));
    let paths = ProjectPaths::new(root);
    let out = options.out.clone().unwrap_or_else(|| paths.reports_dir());
    let source = Csic2010Adapter::locate(&paths, options.data.as_deref())?;

    let started = Instant::now();
    let mut budget = MemoryBudget::observe(&options.memory)?;
    let (logs, summary, plan) = Csic2010Adapter::new().read_with(&source, &mut budget)?;
    let data = EvalLogs::new(&logs);
    // The logs frame and the evaluation's copy of its rows stay for the whole run.
    budget.hold(2 * data.held_bytes());
    budget.require_held(data.len() as u64)?;
    eprintln!(
        "read {} records, {} distinct texts, {} evaluated, {} paths, {} with both labels; \
         memory limit {} MiB",
        summary.records,
        summary.distinct_texts,
        data.len(),
        data.group_counts().len(),
        data.mixed_groups().len(),
        budget.limit_bytes() / (1024 * 1024),
    );

    let (arrangements, notes) = arrangements(&data)?;
    let modes = modes();
    for plan in &arrangements {
        for fold in 0..plan.folds.len() {
            let mixed = data.mixed_groups();
            let both: BTreeSet<&String> = plan.folds.held_out(fold).intersection(&mixed).collect();
            eprintln!("{} fold {fold}: {both:?}", plan.name);
        }
    }

    let cost = cost(&data, &arrangements[0], &modes, &budget)?;

    let evaluation = Instant::now();
    let names: Vec<&str> = arrangements.iter().map(|plan| plan.name.as_str()).collect();
    let fold_times = std::sync::Mutex::new(Vec::new());
    let results = evaluate_with_progress(
        &data,
        &arrangements,
        &modes,
        options.workers,
        &budget,
        &|progress: Progress| {
            eprintln!(
                "{}/{} {} {} fold {}: {} fits, {:.0} s",
                progress.done,
                progress.total,
                names[progress.arrangement],
                routing_name(modes[progress.mode].baseline.routing),
                progress.fold,
                progress.timing.fits,
                progress.timing.total_seconds,
            );
            fold_times
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .push(json!({
                    "arrangement": names[progress.arrangement],
                    "routing": routing_name(modes[progress.mode].baseline.routing),
                    "fold": progress.fold,
                    "fits": progress.timing.fits,
                    "fit_wall_seconds": progress.timing.fit_seconds,
                    "scoring_wall_seconds": progress.timing.score_seconds,
                    "wall_seconds": progress.timing.total_seconds,
                }));
        },
    )?;
    let evaluation_seconds = evaluation.elapsed().as_secs_f64();
    let peak = PEAK.load(Ordering::Relaxed) as u64;

    let date = date_of(SystemTime::now());
    let stem = format!("{date}-csic-2010-baseline");
    let report = Report {
        task: "npu-log-decision 1.12: baseline validation, grouped cross-validation on HTTP \
               CSIC 2010"
            .into(),
        date,
        dataset: Dataset {
            name: "csic-2010".into(),
            summary: summary.clone(),
        },
        data: &data,
        arrangements: &arrangements,
        modes: &modes,
        results: &results,
        notes,
    };
    let (json_path, text_path) = write_report(&out, &stem, &report)?;
    let written = |path: &Path| -> Result<String, L2dError> {
        std::fs::read(path)
            .map(|bytes| content_sha256(&bytes))
            .map_err(|error| L2dError::Runtime {
                detail: format!("reading {} back failed: {error}", path.display()),
            })
    };
    let (json_sha256, text_sha256) = (written(&json_path)?, written(&text_path)?);

    let mut fold_times = fold_times
        .into_inner()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    fold_times.sort_by_key(|fold| {
        (
            fold["arrangement"].as_str().map(str::to_string),
            fold["routing"].as_str().map(str::to_string),
            fold["fold"].as_u64(),
        )
    });
    let fits: u64 = fold_times
        .iter()
        .filter_map(|fold| fold["fits"].as_u64())
        .sum();
    let fit_seconds: f64 = fold_times
        .iter()
        .filter_map(|fold| fold["fit_wall_seconds"].as_f64())
        .sum();
    let run_path = out.join(format!("{stem}.run.json"));
    let run_record = json!({
        "report": { "json": json_path.display().to_string(), "json_sha256": json_sha256,
                    "markdown": text_path.display().to_string(), "markdown_sha256": text_sha256 },
        "workers": options.workers,
        "wall_seconds": { "all": started.elapsed().as_secs_f64(), "folds": evaluation_seconds },
        "fits": { "count": fits, "wall_seconds_summed_over_workers": fit_seconds,
                  "mean_wall_seconds": fit_seconds / fits.max(1) as f64 },
        "cost": cost,
        "memory": {
            "free_physical_bytes_at_start": budget.free_bytes(),
            "limit_bytes": budget.limit_bytes(),
            "held_by_the_logs_bytes": budget.held_bytes(),
            "share_of_each_worker_bytes": budget.left_bytes() / options.workers as u64,
            "heap_peak_bytes": peak,
            "heap_peak_share_of_limit": peak as f64 / budget.limit_bytes() as f64,
            "within_limit": peak <= budget.limit_bytes(),
            "read_plan": plan.to_string(),
        },
        "folds": fold_times,
    });
    let mut text =
        serde_json::to_string_pretty(&run_record).map_err(|error| L2dError::Runtime {
            detail: format!("writing the run record failed: {error}"),
        })?;
    text.push('\n');
    std::fs::write(&run_path, text).map_err(|error| L2dError::Runtime {
        detail: format!("writing {} failed: {error}", run_path.display()),
    })?;

    // The answer, on standard output.
    println!("report {} sha256 {json_sha256}", json_path.display());
    println!("summary {} sha256 {text_sha256}", text_path.display());
    println!("run record {}", run_path.display());
    println!(
        "{fits} fits on {} workers in {evaluation_seconds:.0} s; heap peak {:.0} MiB of a limit \
         of {:.0} MiB",
        options.workers,
        peak as f64 / (1024.0 * 1024.0),
        budget.limit_bytes() as f64 / (1024.0 * 1024.0)
    );
    println!(
        "cross-endpoint ROC AUC, mean over folds (lowest to highest fold); gate {GATE_ROC_AUC}"
    );
    for (plan, result) in arrangements.iter().zip(&results) {
        for (settings, mode) in modes.iter().zip(&result.modes) {
            let line = |rule: &str, summary: l2d_eval::evaluate::RuleSummary| {
                if let Some(spread) = summary.roc_auc {
                    println!(
                        "{:<26} {:<8} {:<24} {:.4} ({:.4} to {:.4}) {}",
                        plan.name,
                        routing_name(settings.baseline.routing),
                        rule,
                        spread.mean,
                        spread.min,
                        spread.max,
                        if spread.mean >= GATE_ROC_AUC {
                            "pass"
                        } else {
                            "FAIL"
                        }
                    );
                }
            };
            line(
                "default penalty",
                rule_summary(&data, &mode.folds, settings, |fold| fold.default_penalty()),
            );
            if settings.inner_folds >= 2 {
                line(
                    "chosen by inner log loss",
                    rule_summary(&data, &mode.folds, settings, |fold| fold.chosen()),
                );
                line(
                    "chosen by inner ROC AUC",
                    rule_summary(&data, &mode.folds, settings, |fold| {
                        fold.chosen_by_roc_auc()
                    }),
                );
            }
        }
    }
    if peak > budget.limit_bytes() {
        return Err(L2dError::Runtime {
            detail: format!(
                "the heap peaked at {peak} bytes, above the memory limit of {} bytes; the \
                 reports were written",
                budget.limit_bytes()
            ),
        });
    }
    Ok(())
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match run(&args) {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("error: {error}");
            ExitCode::from(error.exit_code())
        }
    }
}
