//! Dispatch discovery operations and handle
//! review, export and exploration.

use super::{
    ArtifactArgs, Context, DiscoverCommand, ExploreArgs, ExploreMethod, ExploreScope, ExportArgs,
    ExportLabel, L2dError, Label, MarkedSource, MemoryBudget, PathBuf, Priority, PriorityArg,
    ProjectPaths, QueryPreview, ReviewAction, ReviewArgs, SelectionSet, bundle, current, failed,
    fs, hold_output, invalid, load, output, search,
};

pub fn run(context: &Context, command: &DiscoverCommand) -> Result<(), L2dError> {
    let mut b = context.budget()?;
    let guard = l2d_core::resource::ResourceGuard::tracked(
        "discovery",
        l2d_core::resource::busy_choice(),
        b.usage(),
    )?;
    let result = execute(context, command, &mut b);
    match (result, guard.finish()) {
        (Err(e), _) => Err(e),
        (Ok(_), Err(e)) => Err(e),
        (Ok(v), Ok(_)) => Ok(v),
    }
}
fn execute(
    context: &Context,
    command: &DiscoverCommand,
    b: &mut MemoryBudget,
) -> Result<(), L2dError> {
    match command {
        DiscoverCommand::Explore(a) => explore(context, a, b),
        DiscoverCommand::Search(a) => search(context, a, b),
        DiscoverCommand::Patterns(a) => {
            let r = load(a, b)?;
            output(
                context,
                b,
                &serde_json::json!({"revision":r.revision,"parent_revision":r.parent_revision,"action":r.action,"source":r.catalogue.source,"selection_revision":r.selection_revision,"patterns":r.groups,"priorities":r.priorities,"ungrouped":r.ungrouped,"template_semantics":"discovery summaries; use preview to measure actual regex differences"}),
            )
        }
        DiscoverCommand::Details(a) => {
            let r = load(&a.artifact, b)?;
            if a.pattern
                .is_some_and(|id| !r.groups.iter().any(|p| p.id == id))
            {
                return Err(invalid("unknown pattern id"));
            }
            output(
                context,
                b,
                &serde_json::json!({"revision":r.revision,"pattern":a.pattern,"members":r.rows.iter().filter(|row|row.pattern==a.pattern).collect::<Vec<_>>(),"exploration_exemplars":r.rows.iter().enumerate().filter(|(_,row)|row.pattern==a.pattern).map(|(i,row)|serde_json::json!({"exemplar_row":i,"member":row.member,"text":row.text})).collect::<Vec<_>>(),"scope":"exact saved members, including exceptions and differing outcome tokens"}),
            )
        }
        DiscoverCommand::Split(a) => {
            let r = load(&a.artifact, b)?;
            current(context, &r, b)?;
            let next = r.split(a.pattern, &a.regex, b)?;
            next.save(&a.out, b)?;
            output(
                context,
                b,
                &serde_json::json!({"saved":a.out,"refinement":next}),
            )
        }
        DiscoverCommand::Merge(a) => {
            let r = load(&a.artifact, b)?;
            current(context, &r, b)?;
            let next = r.merge(&a.patterns, b)?;
            next.save(&a.out, b)?;
            output(
                context,
                b,
                &serde_json::json!({"saved":a.out,"refinement":next}),
            )
        }
        DiscoverCommand::Priority(a) => {
            let r = load(&a.artifact, b)?;
            current(context, &r, b)?;
            let p = match a.priority {
                PriorityArg::Normal => Priority::Normal,
                PriorityArg::Promoted => Priority::Promoted,
                PriorityArg::Hidden => Priority::Hidden,
            };
            let next = r.prioritize(a.pattern, p, b)?;
            next.save(&a.out, b)?;
            output(
                context,
                b,
                &serde_json::json!({"saved":a.out,"revision":next.revision,"parent_revision":next.parent_revision,"priorities":next.priorities,"labels":"unchanged"}),
            )
        }
        DiscoverCommand::Preview(a) => {
            let r = load(&a.artifact, b)?;
            current(context, &r, b)?;
            let regex = match &a.regex {
                Some(q) => q.clone(),
                None => r.proposed_regex(a.pattern, b)?,
            };
            let p = r.preview_query(a.pattern, &regex, b)?;
            if let Some(out) = &a.out {
                r.save_query(&p, out, b)?;
            }
            output(context, b, &serde_json::json!(p))
        }
        DiscoverCommand::SaveQuery(a) => {
            let r = load(&a.artifact, b)?;
            current(context, &r, b)?;
            let p = QueryPreview::load(&a.preview, b)?;
            hold_output(b, p.held_bytes())?;
            r.save_query(&p, &a.out, b)?;
            output(
                context,
                b,
                &serde_json::json!({"saved":a.out,"verified_preview":p}),
            )
        }
        DiscoverCommand::Review(a) => review(context, a, b),
        DiscoverCommand::Export(a) => export(context, a, b),
    }
}
fn review(context: &Context, a: &ReviewArgs, b: &mut MemoryBudget) -> Result<(), L2dError> {
    let r = load(&a.artifact, b)?;
    hold_output(
        b,
        (a.action.len() as u64).saturating_add(a.analyst.len() as u64),
    )?;
    let mut selection = SelectionSet::load(&a.selection, b)?;
    b.require_whole(selection.held_bytes(), "review selection receipt")?;
    b.hold(b.held_bytes().saturating_add(selection.held_bytes()));
    current(context, &r, b)?;
    let preview = r.preview_review(&selection, a.pattern, a.state.state(), b)?;
    let action = ReviewAction {
        analyst: a.analyst.clone(),
        action: a.action.clone(),
    };
    let review_revision = r.review_revision(&selection, a.pattern, a.state.state(), &action, b)?;
    let affected: Vec<_> = r
        .rows
        .iter()
        .filter(|row| row.pattern == Some(a.pattern))
        .collect();
    let report = serde_json::json!({"review_revision":review_revision,"refinement_revision":r.revision,"selection_revision":r.selection_revision,"pattern":a.pattern,"affected_members":affected,"new_state":a.state.state(),"analyst":a.analyst,"action":a.action,"other_members":"previous decisions preserved"});
    if !a.apply {
        return output(context, b, &report);
    }
    if a.expect_revision.as_deref() != Some(&review_revision) {
        return Err(failed("review preview revision is stale; preview again"));
    }
    match &r.catalogue.source {
        MarkedSource::Input(_) => r.review_saved_input(&mut selection, preview, action, b)?,
        MarkedSource::Store(s) => {
            let store = l2d_store::Store::open(&context.paths()?, &s.name)?;
            r.require_current_store(&store, b)?;
            selection.review_store(preview, action, &store, b)?;
            r.require_current_store(&store, b)?;
        }
    }
    let next = r.with_review(&selection, b)?;
    b.require_whole(next.held_bytes(), "retaining reviewed refinement")?;
    b.hold(b.held_bytes().saturating_add(next.held_bytes()));
    let out = a
        .out
        .as_ref()
        .ok_or_else(|| invalid("--apply needs --out"))?;
    bundle(out, |stage| {
        current(context, &next, b)?;
        selection.save(&stage.join("selection.json"), b)?;
        next.save(&stage.join("refinement.json"), b)?;
        Ok(())
    })?;
    output(
        context,
        b,
        &serde_json::json!({"preview":report,"saved":out,"revision":next.revision,"selection_revision":selection.revision(b)?}),
    )
}
fn export(context: &Context, a: &ExportArgs, b: &mut MemoryBudget) -> Result<(), L2dError> {
    let r = load(&a.artifact, b)?;
    let selection = SelectionSet::load(&a.selection, b)?;
    b.require_whole(selection.held_bytes(), "export selection receipt")?;
    b.hold(b.held_bytes().saturating_add(selection.held_bytes()));
    r.require_selection(&selection, b)?;
    current(context, &r, b)?;
    let label = match a.label {
        ExportLabel::Good => Label::Good,
        ExportLabel::Bad => Label::Bad,
    };
    let marks = selection.export_mark_set(&a.name, label, b)?;
    let selected = marks.selected_count();
    let total = marks.count();
    // Precharge both mark membership/exclusions and serialization, retaining the receipt.
    b.require_whole(
        total.saturating_mul(512).saturating_add(4 * 1024 * 1024),
        "export MarkSet and receipt",
    )?;
    b.hold(b.held_bytes().saturating_add(total.saturating_mul(512)));
    bundle(&a.out, |stage| {
        selection.save(&stage.join("selection.json"), b)?;
        r.save(&stage.join("refinement.json"), b)?;
        marks.save(&ProjectPaths::new(stage), b)?;
        current(context, &r, b)?;
        Ok(())
    })?;
    output(
        context,
        b,
        &serde_json::json!({"saved":a.out,"mark_set":format!("marks/{}.json",a.name),"review_receipt":"selection.json","format":3,"selected":selected,"excluded_unresolved_or_conflict":total-selected,"label":label}),
    )
}

fn explore(context: &Context, a: &ExploreArgs, b: &mut MemoryBudget) -> Result<(), L2dError> {
    use l2d_decide::exploration::{
        self, CharacterTrigram, ExplorationEncoder, ExploreSettings, Scope,
    };
    if a.out.exists() {
        return Err(invalid(
            "output already exists; choose a new exploration revision destination",
        ));
    }
    let seed = load(&a.artifact, b)?;
    current(context, &seed, b)?;
    let expansion = if let Some(path) = &a.expand_artifact {
        let r = load(
            &ArtifactArgs {
                artifact: path.clone(),
            },
            b,
        )?;
        current(context, &r, b)?;
        Some(r)
    } else {
        None
    };
    let settings = ExploreSettings {
        exemplar_row: a.exemplar_row,
        scope: match a.scope {
            ExploreScope::WithinPattern => Scope::WithinPattern,
            ExploreScope::AcrossPatterns => Scope::AcrossPatterns,
            ExploreScope::AllPatterns => Scope::AllPatterns,
        },
        top_k: a.top_k,
        radius: a.radius,
        expected_profile: a.expect_profile.clone(),
    };
    let prior = b.held_bytes();
    let mut encoder: Box<dyn ExplorationEncoder> = match a.method {
        ExploreMethod::CharacterTrigram => {
            if a.profile_dir.is_some() {
                return Err(invalid("--profile-dir applies only to --method npu"));
            }
            Box::new(CharacterTrigram)
        }
        ExploreMethod::Npu => {
            use l2d_encoder::hierarchy::{HierarchicalSession, PROFILE, SESSION_BYTES};
            if a.expect_profile.as_deref().is_some_and(|p| p != PROFILE) {
                return Err(invalid(format!(
                    "incompatible exploration profiles: requested {}; actual {PROFILE}",
                    a.expect_profile.as_deref().unwrap()
                )));
            }
            let directory=a.profile_dir.as_deref().ok_or_else(||invalid("--method npu requires --profile-dir; use character-trigram explicitly without an NPU"))?;
            let paths = context.paths()?;
            let runtime =
                paths.runtime_files_dir(l2d_core::paths::runtime_dir_from_environment().as_deref());
            let cache = std::env::var_os("L2D_NPU_WORK_DIR")
                .map(PathBuf::from)
                .unwrap_or_else(|| std::env::temp_dir().join("l2d-hierarchy"))
                .join("cache");
            let session = HierarchicalSession::open(directory, &runtime, &cache, b)?;
            b.hold(prior.saturating_add(SESSION_BYTES));
            Box::new(session)
        }
    };
    let report = exploration::explore(&seed, expansion.as_ref(), &settings, encoder.as_mut(), b);
    drop(encoder);
    if matches!(a.method, ExploreMethod::Npu) {
        b.hold(
            b.held_bytes()
                .saturating_sub(l2d_encoder::hierarchy::SESSION_BYTES),
        );
    }
    let report = report?;
    // Recheck after retrieval, before atomically publishing source-bound results.
    current(context, &seed, b)?;
    if let Some(r) = &expansion {
        current(context, r, b)?;
    }
    bundle(&a.out, |stage| {
        let mut file = fs::File::create(stage.join("report.json")).map_err(failed)?;
        serde_json::to_writer_pretty(&mut file, &report).map_err(failed)?;
        file.sync_all().map_err(failed)?;
        Ok(())
    })?;
    output(
        context,
        b,
        &serde_json::json!({"saved":a.out,"exploration":report,"qualification":"retrieval only; no classification or deployment qualification","native_memory":"NPU provider admission estimate, not a measured allocation bound; external NPU utilization unknown"}),
    )
}
