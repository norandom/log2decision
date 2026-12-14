//! Group marked rows and report
//! the resulting groups.

use super::{
    Args, Context, L2dError, MarksArgs, Method, ProfileArgs, ReachSettings, Source,
    add_encoding_run, group_marks, json, load_marks,
};

#[derive(Debug, Args)]
pub struct GroupArgs {
    #[command(flatten)]
    pub marks: MarksArgs,
    #[arg(long, value_enum)]
    pub method: Method,
    #[command(flatten)]
    pub profile: ProfileArgs,
    /// Maximum direct distance to the group's real representative
    #[arg(long)]
    pub radius: f64,
    /// Remove this zero-based group from fitting
    #[arg(long,requires="expect_grouping",conflicts_with_all=["deselect_position","deselect_id"])]
    pub deselect_group: Option<usize>,
    /// Grouping revision from the preview, binding the index to exact original members
    #[arg(long, requires = "deselect_group")]
    pub expect_grouping: Option<String>,
    #[arg(long, conflicts_with = "deselect_id")]
    pub deselect_position: Vec<u64>,
    #[arg(long)]
    pub deselect_id: Vec<String>,
}
pub fn group(ctx: &Context, args: &GroupArgs) -> Result<(), L2dError> {
    let paths = ctx.paths()?;
    let mut b = ctx.budget()?;
    let _guard = l2d_core::resource::ResourceGuard::enter(
        "CLI MarkSet grouping",
        l2d_core::resource::busy_choice(),
    )?;
    let mut marks = load_marks(&paths, &args.marks.mark_set, &mut b)?;
    let source = Source::open(ctx, &args.marks.history, &marks, &mut b)?;
    let history = source.history(&marks, None, &mut b)?;
    let mut encoder = args.method.open(ctx, &args.profile, &mut b)?;
    // Grouping uses only the radius. Neighbour top-k and corroboration are policy settings.
    let settings = ReachSettings {
        radius: args.radius,
        top_k: 1,
        minimum_labelled_support: 1,
        expected_profile: encoder.profile().into(),
    };
    let groups = group_marks(&history, &settings, encoder.as_mut(), &mut b)?;
    let revision = groups.revision(&history, &settings)?;
    if args
        .expect_grouping
        .as_ref()
        .is_some_and(|expected| expected != &revision)
    {
        return Err(L2dError::Refused {
            reason: "grouping revision differs from preview; marks unchanged".into(),
        });
    }
    let changed = args.deselect_group.is_some()
        || !args.deselect_position.is_empty()
        || !args.deselect_id.is_empty();
    if let Some(index) = args.deselect_group {
        groups.deselect(index, &mut marks, source.store(), &mut b)?;
    }
    if !args.deselect_position.is_empty() {
        marks.deselect(&args.deselect_position)?;
    }
    if !args.deselect_id.is_empty() {
        marks.deselect_ids(&args.deselect_id, &b)?;
    }
    source.current(&marks, &mut b)?;
    if let Some(store) = source.store() {
        history.require_store(store, &mut b)?;
    }
    let saved = if changed {
        Some(marks.save(&paths, &b)?)
    } else {
        None
    };
    let mut output = json!({"method":groups.method,"profile":groups.profile,"groups":groups.groups,
        "grouping_revision":revision,"support_basis":"distinct original texts; occurrences reported separately","connectivity":"direct reach from the representative",
        "unsupported":groups.unsupported_details,"source":marks.source(),"metadata_revision":history.metadata_revision(),
        "deselected":marks.deselected(),"deselected_ids":marks.deselected_ids(&b)?,"saved":saved,"selected":marks.selected_count()});
    add_encoding_run(&mut output, encoder.as_ref(), &marks, &history, None);
    crate::output::report(ctx, &b, &output)
}
