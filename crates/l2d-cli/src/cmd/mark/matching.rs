//! Select and save matching rows from
//! stores, files and archives.

use super::{
    ArchivePosition, ArchiveReport, AtOnceDefault, Context, L2dError, Label, MarkArgs, MarkLabel,
    MarkOut, MarkQuery, MarkSet, MemoryBudget, Operation, Path, ProjectPaths, ZipInput,
    archive_report_text, common, fail_when_damaged, io, output_failed, rows,
};

pub fn run(context: &Context, args: &MarkArgs) -> Result<(), L2dError> {
    if args.input.input.is_none() && args.store.is_none() {
        return Err(L2dError::InvalidInput {
            detail: "`l2d mark` requires --input <file|archive> or --store <name>".into(),
        });
    }
    let paths = context.paths()?;
    let mut budget = context.budget()?;
    let query = match (&args.phrase, &args.regex) {
        (Some(phrase), None) => MarkQuery::Phrase {
            phrase: phrase.clone(),
        },
        (None, Some(pattern)) => MarkQuery::Regex {
            pattern: pattern.clone(),
        },
        (None, None) if !args.positions.is_empty() => MarkQuery::Positions {
            positions: args.positions.clone(),
        },
        _ => {
            return Err(L2dError::InvalidInput {
                detail: "give exactly one of --phrase or --regex".into(),
            });
        }
    };
    let name = args.name.as_deref().unwrap_or("search");
    let label = match args.label {
        MarkLabel::Bad => Label::Bad,
        MarkLabel::Good => Label::Good,
    };
    if let Some(store_name) = &args.store {
        let _guard = l2d_core::resource::ResourceGuard::enter(
            "CLI store marking",
            l2d_core::resource::busy_choice(),
        )?;
        args.archive.refuse_for_other_input(&[])?;
        let store = l2d_store::Store::open(&paths, store_name)?;
        let marks = MarkSet::mark_store(name, label, query, &store, &mut budget)?;
        let rows = store.len()?;
        let retained = if marks.ids_spilled() {
            65536
        } else {
            marks.count().saturating_mul(128)
        };
        let room = retained.saturating_add(common::output_bytes(store.longest_text_bytes()?));
        budget.require_whole(room, "streaming marked store originals and their IDs")?;
        budget.hold(budget.held_bytes().saturating_add(room));
        let mut out = MarkOut::begin(io::BufWriter::new(io::stdout().lock()), context.json)?;
        let mut observed = super::discover_store::StoreBatchReport::new(
            "store mark preview",
            budget.max_batch_rows(),
        );
        let completed = (|| {
            let generation = store.read_generation()?;
            store.text_batches_with(0, 0, &mut budget, |frame| {
                observed.note(frame.height() as u64);
                let columns = || -> Result<_, l2d_core::polars::prelude::PolarsError> {
                    Ok((frame.column("id")?.str()?, frame.column("text")?.str()?))
                };
                let (ids, texts) = columns().map_err(|e| L2dError::Runtime {
                    detail: e.to_string(),
                })?;
                for (id, text) in ids.into_no_null_iter().zip(texts.into_no_null_iter()) {
                    if marks.is_selected_id(id)? {
                        out.store_row(id, text)?;
                    }
                }
                Ok(0)
            })?;
            marks.require_store(&store, &mut budget)?;
            if generation != store.read_generation()? {
                return Err(L2dError::Refused {
                    reason: "store changed during mark preview".into(),
                });
            }
            let saved = save(args, &marks, &paths, &budget)?;
            Ok(saved)
        })();
        let saved = match completed {
            Ok(v) => v,
            Err(e) => {
                out.cut_off()?;
                return Err(e);
            }
        };
        let memory = context.memory_report(&budget, vec![]);
        return out.finish(
            &marks,
            saved.as_deref(),
            &serde_json::json!({"source":marks.source(),"stored_rows":rows,"batches":observed}),
            &memory,
        );
    }
    if let Some(path) = common::archive_input(&paths, &args.input)? {
        return archive(
            context,
            args,
            &paths,
            &path,
            name,
            label,
            query,
            &mut budget,
        );
    }
    args.archive.refuse_for_other_input(&[])?;
    let input = common::read_input(&paths, &args.input, &mut budget)?;
    let marks = MarkSet::mark(name, label, query, &input.logs, &input.summary, &budget)?;
    budget.require_whole(mark_bytes(&marks), "keeping the mark set for output")?;
    budget.hold(budget.held_bytes().saturating_add(mark_bytes(&marks)));
    common::require_output(&budget, common::longest_text(&input.logs))?;
    let saved = save(args, &marks, &paths, &budget)?;
    let memory = context.memory_report(
        &budget,
        vec![Operation::batches(
            "mark",
            input.summary.records,
            input.plan,
        )],
    );
    let mut out = MarkOut::begin(io::BufWriter::new(io::stdout().lock()), context.json)?;
    if let Err(error) = rows(&input.logs, &marks, &mut out, |_| None) {
        out.cut_off()?;
        return Err(error);
    }
    out.finish(&marks, saved.as_deref(), &input.summary, &memory)
}

// Only freshly created input mark sets reach here: there are no ids, de-selections
// or rules. Positions are copied into an exactly sized Vec by MarkSet; count twice
// their bytes for allocator slack. Include query and entry strings (including the
// command's copies), source identity, name, containers and serialization overhead.
fn mark_bytes(marks: &MarkSet) -> u64 {
    let query = match marks.query() {
        MarkQuery::Phrase { phrase } => phrase.len(),
        MarkQuery::Regex { pattern } => pattern.len(),
        MarkQuery::Positions { positions } => positions.len().saturating_mul(8),
        MarkQuery::ReviewedSelection {
            selection_revision,
            review_revision,
        } => selection_revision
            .len()
            .saturating_add(review_revision.len()),
    } as u64;
    let source = marks.input().map_or(0, |source| {
        source.path.len() as u64
            + source.content_sha256.len() as u64
            + source.archive_entries.as_ref().map_or(0, |entries| {
                entries.iter().map(|s| s.len() as u64 + 32).sum::<u64>()
            })
    });
    4096 + 16 * marks.count() + 4 * (query + source + marks.name().len() as u64)
}

fn save(
    args: &MarkArgs,
    marks: &MarkSet,
    paths: &ProjectPaths,
    budget: &MemoryBudget,
) -> Result<Option<std::path::PathBuf>, L2dError> {
    args.name
        .as_ref()
        .map(|_| marks.save_initial(paths, budget))
        .transpose()
}

#[allow(clippy::too_many_arguments)]
fn archive(
    context: &Context,
    args: &MarkArgs,
    paths: &ProjectPaths,
    path: &Path,
    name: &str,
    label: Label,
    query: MarkQuery,
    budget: &mut MemoryBudget,
) -> Result<(), L2dError> {
    let settings = args.archive.settings(AtOnceDefault::WhenTheyFit);
    let (marks, summary) = MarkSet::mark_archive(name, label, query, path, &settings, budget)?;
    marks.require_input(&summary.input, Some(&settings.entries))?;
    // Release entry paths and skipped-record diagnostics before reopening. The next
    // reader supplies entry names by reference and its final summary for the report.
    drop(summary);
    let held = mark_bytes(&marks).saturating_add(common::output_bytes(settings.max_record_bytes));
    budget.hold(held);
    budget.require_held(0)?;
    let mut input = ZipInput::open(path, &settings, budget)?;
    if marks
        .input()
        .is_none_or(|source| source.content_sha256 != input.content_sha256())
    {
        return Err(L2dError::Refused {
            reason: "the archive changed between marking and printing; nothing was saved".into(),
        });
    }
    // ZipInput replaces budget.held while it reads, so it must know about this fixed
    // reservation too. No texts or entry names are copied while output is streamed.
    input.hold_beside(held);

    let mut out = MarkOut::begin(io::BufWriter::new(io::stdout().lock()), context.json)?;
    let result = (|| {
        let mut batches = input.batches(budget);
        while let Some(batch) = batches.next() {
            let batch = batch?;
            rows(&batch, &marks, &mut out, |position| {
                let p = ArchivePosition::unpack(position);
                batches.entry_path(p.entry).map(|entry| (entry, p.line))
            })?;
        }
        Ok::<_, L2dError>(())
    })();
    if let Err(error) = result {
        out.cut_off()?;
        return Err(error);
    }
    let plan = input
        .batch_plan()
        .cloned()
        .ok_or_else(|| L2dError::Runtime {
            detail: "the archive was read without a batch plan".into(),
        })?;
    let at_once = input.entries_at_once();
    let summary = input.finish();
    // Keep the reader's conservative holding in the budget: it includes the final
    // summary, positions and output buffers while persistence does its own checks.
    let completed = (|| {
        marks.require_input(&summary.input, Some(&settings.entries))?;
        if summary.damaged().next().is_some() {
            return Ok(None);
        }
        save(args, &marks, paths, budget)
    })();
    let saved = match completed {
        Ok(saved) => saved,
        Err(error) => {
            out.cut_off()?;
            return Err(error);
        }
    };
    let memory = context.memory_report(
        budget,
        vec![Operation::batches("mark", summary.input.records, plan).with_entries_at_once(at_once)],
    );
    let report = ArchiveReport::of(&summary);
    if let MarkOut::Text(text) = &mut out {
        archive_report_text(text, &report, u64::MAX).map_err(output_failed)?;
    }
    out.finish(&marks, saved.as_deref(), &report, &memory)?;
    fail_when_damaged(&summary, path)
}
