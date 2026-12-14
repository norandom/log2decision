//! Fit a baseline scorer and
//! report the saved model.

use super::{
    BaselineFitReport, BaselineScorer, BaselineSettings, Context, DEFAULT_TEXT_LIMIT, FitArgs,
    InputReport, JsonOut, L2dError, MemoryReport, Operation, RoutingChoice, RoutingMode,
    ScorerReport, Serialize, Termination, Write, check_name, io, load_scorer, output_failed,
    read_input, required, scorer_text,
};

fn settings(args: &FitArgs) -> BaselineSettings {
    let defaults = BaselineSettings::default();
    BaselineSettings {
        buckets: args.buckets.unwrap_or(defaults.buckets),
        ngram_max: args.ngram_max.unwrap_or(defaults.ngram_max),
        routing: match args.routing {
            Some(RoutingChoice::Keep) => RoutingMode::Keep,
            Some(RoutingChoice::Strip) => RoutingMode::Strip,
            Some(RoutingChoice::Isolate) => RoutingMode::Isolate,
            None => defaults.routing,
        },
        l2: args.l2.unwrap_or(defaults.l2),
        max_iter: args.max_iter.unwrap_or(defaults.max_iter),
        tolerance: args.tolerance.unwrap_or(defaults.tolerance),
    }
}

/// How a fit went: the `fit` object of the JSON output.
#[derive(Debug, Clone, Serialize)]
struct FitJson {
    termination: &'static str,
    iterations: u64,
    objective: f64,
    gradient_norm: f64,
    /// Whether the gradient criterion of the settings was met.
    gradient_converged: bool,
    rows: u64,
    good: u64,
    bad: u64,
    unknown_ignored: u64,
    no_feature_rows: u64,
    stored_entries: u64,
    estimated_bytes: u64,
}

impl FitJson {
    fn of(report: &BaselineFitReport, gradient_converged: bool) -> Self {
        Self {
            termination: match report.termination {
                Termination::Converged => "converged",
                Termination::IterationCap => "iteration_cap",
                Termination::LineSearchStopped => "line_search_stopped",
            },
            iterations: report.iterations,
            objective: report.objective,
            gradient_norm: report.gradient_norm,
            gradient_converged,
            rows: report.rows,
            good: report.good,
            bad: report.bad,
            unknown_ignored: report.unknown_ignored,
            no_feature_rows: report.no_feature_rows,
            stored_entries: report.stored_entries,
            estimated_bytes: report.estimated_bytes,
        }
    }
}

pub(super) fn fit(context: &Context, args: &FitArgs) -> Result<(), L2dError> {
    let name = required("--name", &args.name, "the name the scorer is saved under")?;
    check_name("--name", name)?;
    let paths = context.paths()?;
    let mut budget = context.budget()?;
    let guard = l2d_core::resource::ResourceGuard::tracked(
        "baseline training",
        l2d_core::resource::busy_choice(),
        budget.usage(),
    )?;
    let input = read_input(&paths, &args.input, &mut budget)?;
    let input_report = InputReport::of(&input.logs, &input.summary, input.adapter, &budget)?;

    let scorer = BaselineScorer::fit_with(
        &input.logs,
        std::slice::from_ref(&input.summary),
        &settings(args),
        &budget,
    )?;
    let directory = scorer.save(&paths, name)?;
    // What is reported is the scorer as it is saved, not as it was fitted: a save
    // into a directory of the same model merges the fitting inputs and the hashes of
    // the fitted texts, and the merged set can be incomplete.
    let fit_report = *scorer.fit_report();
    let gradient_converged = scorer.gradient_converged();
    drop(scorer);
    let scorer = load_scorer(&paths, &directory, &mut budget)?;

    let fitted = FitJson::of(&fit_report, gradient_converged);
    let report = ScorerReport::of(&scorer, &directory);
    let memory = context.memory_report(
        &budget,
        vec![
            Operation::batches("read", input.summary.records, input.plan),
            Operation::whole("fit", fitted.rows, fitted.estimated_bytes),
        ],
    );
    let out = io::stdout().lock();
    let written = if context.json {
        fit_json(out, &report, &fitted, &input_report, &memory)
    } else {
        fit_text(out, &report, &fitted, &input_report, &memory)
    };
    guard.finish()?;
    written.map_err(output_failed)
}

fn fit_json(
    out: impl Write,
    scorer: &ScorerReport,
    fitted: &FitJson,
    input: &InputReport<'_>,
    memory: &MemoryReport,
) -> io::Result<()> {
    let mut json = JsonOut::begin(io::BufWriter::new(out))?;
    json.field("command", "baseline fit")?;
    json.field("scorer", scorer)?;
    json.field("fit", fitted)?;
    json.field("input", input)?;
    json.field("memory", memory)?;
    json.end()
}
fn fit_text(
    out: impl Write,
    scorer: &ScorerReport,
    fitted: &FitJson,
    input: &InputReport<'_>,
    memory: &MemoryReport,
) -> io::Result<()> {
    let mut out = io::BufWriter::new(out);
    scorer_text(&mut out, scorer)?;
    writeln!(
        out,
        "  fitted on: {} distinct labelled texts ({} good, {} bad; {} unlabelled ignored, {} \
         without features)",
        fitted.rows, fitted.good, fitted.bad, fitted.unknown_ignored, fitted.no_feature_rows
    )?;
    writeln!(
        out,
        "  fit: {} after {} iterations, gradient norm {:.3e} ({})",
        fitted.termination.replace('_', " "),
        fitted.iterations,
        fitted.gradient_norm,
        if fitted.gradient_converged {
            "gradient criterion met"
        } else {
            "gradient criterion not met"
        }
    )?;
    match (
        scorer.fitted_text_hashes,
        scorer.fitted_text_hashes_complete,
    ) {
        (Some(count), Some(false)) => writeln!(
            out,
            "  text hashes saved: {count} (incomplete: this directory also names fitting \
             inputs that were saved without hashes, so calibration can leave out the logs \
             with these texts only, and will say that its check per log is partial)"
        )?,
        (Some(count), _) => writeln!(
            out,
            "  text hashes saved: {count} (calibration leaves out logs with these texts)"
        )?,
        (None, _) => writeln!(out, "  text hashes saved: none")?,
    }
    input.write_text(&mut out, DEFAULT_TEXT_LIMIT)?;
    memory.write_text(&mut out)?;
    out.flush()
}
