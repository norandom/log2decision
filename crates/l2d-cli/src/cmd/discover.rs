//! First discovery workflow. Every write creates a new artifact; no inferred labels.

mod arguments;
mod refinement;

pub use arguments::{
    ArtifactArgs, DetailsArgs, ExploreArgs, ExploreMethod, ExploreScope, ExportArgs, ExportLabel,
    MergeArgs, PreviewArgs, PriorityArg, PriorityArgs, ReviewArgs, SaveQueryArgs, SearchArgs,
    SplitArgs,
};
pub use refinement::run;

use super::common::{self, ArchiveArgs, AtOnceDefault, Context, InputArgs};

use clap::{Args, Subcommand, ValueEnum};
use l2d_core::patterns::refinement::{PatternRefinement, Priority, QueryPreview};
use l2d_core::patterns::{PatternCatalogue, PatternSettings};
use l2d_core::selections::{ReviewAction, ReviewState, SearchQuery, SearchSettings, SelectionSet};
use l2d_core::{L2dError, Label, MarkedSource, MemoryBudget, ProjectPaths};
use std::{
    fs,
    path::{Path, PathBuf},
};

#[derive(Debug, Subcommand)]
pub enum DiscoverCommand {
    /// Broad search and initial patterns; writes selection.json, catalogue/ and refinement.json
    Search(SearchArgs),
    /// List patterns, real examples, counts, exceptions, and ungrouped remainder
    Patterns(ArtifactArgs),
    /// Inspect every exact member of a pattern (or the ungrouped remainder)
    Details(DetailsArgs),
    /// Split a pattern by an explicitly supplied regex; both sides must be nonempty
    Split(SplitArgs),
    /// Merge pattern IDs, retaining all members and showing differing outcome tokens
    Merge(MergeArgs),
    /// Promote, hide or restore priority; never changes labels
    Priority(PriorityArgs),
    /// Preview an edited or generated regex against members and all other selected members
    Preview(PreviewArgs),
    /// Save a query only after checking its saved preview against this exact revision
    SaveQuery(SaveQueryArgs),
    /// Preview explicit batch review; --apply requires the previewed revision
    Review(ReviewArgs),
    /// Export reviewed labels with a SelectionSet receipt in an immutable bundle
    Export(ExportArgs),
    /// Retrieve directly similar originals; explicit method and outside-query scope
    Explore(ExploreArgs),
}
#[derive(Clone, Copy, Debug, ValueEnum)]
pub enum StateArg {
    Good,
    Bad,
    Unresolved,
    Conflict,
}
impl StateArg {
    fn state(self) -> ReviewState {
        match self {
            Self::Good => ReviewState::Good,
            Self::Bad => ReviewState::Bad,
            Self::Unresolved => ReviewState::Unresolved,
            Self::Conflict => ReviewState::Conflict,
        }
    }
}
fn invalid(s: impl Into<String>) -> L2dError {
    L2dError::InvalidInput { detail: s.into() }
}
fn failed(e: impl std::fmt::Display) -> L2dError {
    L2dError::Refused {
        reason: format!("discovery: {e}"),
    }
}
fn output(context: &Context, b: &MemoryBudget, value: &serde_json::Value) -> Result<(), L2dError> {
    crate::output::report_with_text_limit(context, b, value, usize::MAX)
}
/// Directory publication makes review/export bundles indivisible.
pub(super) fn bundle<T>(
    out: &Path,
    build: impl FnOnce(&Path) -> Result<T, L2dError>,
) -> Result<T, L2dError> {
    if out.exists() {
        return Err(failed(
            "output already exists; choose a new revision destination",
        ));
    }
    let parent = out
        .parent()
        .ok_or_else(|| invalid("output needs a parent"))?;
    fs::create_dir_all(parent).map_err(failed)?;
    static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let stage = parent.join(format!(
        ".discover-{}-{}",
        std::process::id(),
        NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
    ));
    fs::create_dir(&stage).map_err(failed)?;
    let result = build(&stage).and_then(|v| {
        if out.exists() {
            return Err(failed("output appeared during publication"));
        }
        fs::rename(&stage, out).map_err(failed)?;
        Ok(v)
    });
    if result.is_err() {
        let _ = fs::remove_dir_all(&stage);
    }
    result
}
fn load(args: &ArtifactArgs, b: &mut MemoryBudget) -> Result<PatternRefinement, L2dError> {
    let r = PatternRefinement::load(&args.artifact, b)?;
    // Keep a fixed output reservation through the entire command, including a
    // retained review report beside old/new revisions. JSON Values have per-key
    // allocations beyond text bytes; no report is constructed before this hold.
    hold_output(b, r.held_bytes())?;
    Ok(r)
}
fn hold_output(b: &mut MemoryBudget, bytes: u64) -> Result<(), L2dError> {
    let held = bytes.saturating_mul(32).saturating_add(4 * 1024 * 1024);
    b.require_whole(
        held,
        "retained discovery artifacts, JSON report and output buffers",
    )?;
    b.hold(b.held_bytes().saturating_add(held));
    Ok(())
}
fn current(context: &Context, r: &PatternRefinement, b: &mut MemoryBudget) -> Result<(), L2dError> {
    match &r.catalogue.source {
        MarkedSource::Input(_) => r.require_current_input(),
        MarkedSource::Store(s) => {
            let store = l2d_store::Store::open(&context.paths()?, &s.name)?;
            r.require_current_store(&store, b)
        }
    }
}
fn search(context: &Context, a: &SearchArgs, b: &mut MemoryBudget) -> Result<(), L2dError> {
    const PLAN_BYTES: u64 = 1024 * 1024;
    b.require_whole(PLAN_BYTES, "bounded discovery batch reports")?;
    b.hold(b.held_bytes().saturating_add(PLAN_BYTES));
    let mut operations = Vec::with_capacity(2);
    let mut store_batches = Vec::with_capacity(2);
    if [
        a.phrase.is_some(),
        a.glob.is_some(),
        a.regex.is_some(),
        a.fts.is_some(),
    ]
    .into_iter()
    .filter(|x| *x)
    .count()
        != 1
    {
        return Err(invalid(
            "give exactly one of --phrase, --glob, --regex or --fts",
        ));
    }
    if a.store.is_none() && a.input.input.is_none() {
        return Err(invalid("discover search requires --input or --store"));
    }
    let query = if let Some(text) = &a.phrase {
        SearchQuery::Literal {
            text: text.clone(),
            insensitive: a.insensitive,
        }
    } else if let Some(pattern) = &a.glob {
        SearchQuery::Glob {
            pattern: pattern.clone(),
            insensitive: a.insensitive,
        }
    } else if let Some(pattern) = &a.regex {
        SearchQuery::Regex {
            pattern: pattern.clone(),
            insensitive: a.insensitive,
        }
    } else {
        SearchQuery::Fts5Trigram {
            expression: a.fts.clone().unwrap_or_default(),
        }
    };
    let paths = context.paths()?;
    let settings = PatternSettings {
        max_patterns: a.max_patterns,
        max_text_bytes: a.max_text_bytes,
        ..Default::default()
    };
    let search = SearchSettings {
        max_members: a.max_members,
    };
    let (selection, refinement) = bundle(&a.out, |stage| {
        let (selection, catalogue) = if let Some(name) = &a.store {
            a.archive.refuse_for_other_input(&[])?;
            let store = l2d_store::Store::open(&paths, name)?;
            let observed = super::discover_store::ObservedStore::new(&store, b.max_batch_rows());
            let s = SelectionSet::search_store(&a.name, query, search, &observed, b)?;
            let c = PatternCatalogue::build_store(
                &s,
                &observed,
                &settings,
                &stage.join("catalogue"),
                b,
            )?;
            store_batches.push(observed.selection.into_inner());
            store_batches.push(observed.catalogue.into_inner());
            (s, c)
        } else if let Some(path) = common::archive_input(&paths, &a.input)? {
            let options = a.archive.settings(AtOnceDefault::WhenTheyFit);
            let mut selected_plan = None;
            let (s, summary) = SelectionSet::search_archive_reported(
                &a.name,
                query,
                search,
                &path,
                &options,
                b,
                &mut |p| capture_plan(&mut selected_plan, p),
            )?;
            super::ingest::fail_when_damaged(&summary, &path)?;
            let records = summary.input.records;
            if let Some(plan) = selected_plan {
                operations.push(common::Operation::batches(
                    "archive selection scan",
                    records,
                    plan,
                ));
            }
            drop(summary);
            let mut catalogue_plan = None;
            let c = PatternCatalogue::build_archive_reported(
                &s,
                &path,
                &options,
                &settings,
                &stage.join("catalogue"),
                b,
                &mut |p| capture_plan(&mut catalogue_plan, p),
            )?;
            if let Some(plan) = catalogue_plan {
                operations.push(common::Operation::batches(
                    "archive catalogue scan",
                    records,
                    plan,
                ));
            }
            (s, c)
        } else {
            a.archive.refuse_for_other_input(&[])?;
            let input = common::read_input(&paths, &a.input, b)?;
            let s =
                SelectionSet::search_input(&a.name, query, search, &input.logs, &input.summary, b)?;
            let c = PatternCatalogue::build_input(
                &s,
                &input.logs,
                &input.summary,
                &settings,
                &stage.join("catalogue"),
                b,
            )?;
            let mut read_plan = None;
            capture_plan(&mut read_plan, &input.plan)?;
            if let Some(plan) = read_plan {
                operations.push(common::Operation::batches(
                    "read",
                    input.summary.records,
                    plan,
                ));
            }
            drop(input);
            b.hold(PLAN_BYTES);
            (s, c)
        };
        b.require_whole(
            selection
                .held_bytes()
                .saturating_add(catalogue.held_bytes())
                .saturating_add(PLAN_BYTES),
            "retaining selection and catalogue",
        )?;
        b.hold(
            selection
                .held_bytes()
                .saturating_add(catalogue.held_bytes())
                .saturating_add(PLAN_BYTES),
        );
        let r = PatternRefinement::from_catalogue(&catalogue, &stage.join("catalogue"), b)?;
        b.hold(
            selection
                .held_bytes()
                .saturating_add(catalogue.held_bytes())
                .saturating_add(r.held_bytes())
                .saturating_add(PLAN_BYTES),
        );
        current(context, &r, b)?;
        hold_output(b, r.held_bytes().saturating_add(selection.held_bytes()))?;
        selection.save(&stage.join("selection.json"), b)?;
        r.save(&stage.join("refinement.json"), b)?;
        Ok((selection, r))
    })?;
    output(
        context,
        b,
        &serde_json::json!({"saved":a.out,"selection_revision":selection.revision(b)?,"refinement_revision":refinement.revision,"source":selection.source(),"query":selection.query(),"completeness":selection.completeness(),"patterns":refinement.groups,"ungrouped":refinement.ungrouped,"labels":"unlabelled; source dataset labels are not reviews", "memory":context.memory_report(b,operations),"store_batches":store_batches}),
    )
}
fn capture_plan(
    slot: &mut Option<l2d_core::BatchPlan>,
    plan: &l2d_core::BatchPlan,
) -> Result<(), L2dError> {
    if plan.changes.len() > 1024 {
        return Err(failed(
            "more than 1024 batch changes exceed the bounded discovery report; narrow the search",
        ));
    }
    *slot = Some(plan.clone());
    Ok(())
}
