//! A refinement revision: loading its file under the budget, a page of its
//! patterns, and publishing a new revision.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use l2d_core::L2dError;
use l2d_core::patterns::Pattern;
use l2d_core::patterns::refinement::PatternRefinement;
use serde_json::{Map, Value, json};

use super::super::membership::State;
use super::super::ops::{
    ARTIFACT_FIXED_BYTES, Commit, Cost, Done, Scratch, Worker, registry, require_fit,
};
use super::super::state::{Refinement, Set};
use super::super::tables::require_disk;
use super::super::wire::{self, DEFAULT_ROWS, Fault, VERSION};
use super::{MAX_TEMPLATE_BYTES, NATIVE_FIXED_BYTES, PAGE_ROWS_TRANSPORT_BYTES, Page};

pub(super) fn runtime(doing: &str, path: &Path, error: &dyn std::fmt::Display) -> L2dError {
    L2dError::Runtime {
        detail: format!("{doing} {} failed: {error}", path.display()),
    }
}

/// Loads a refinement revision under the budget and returns it with what the action
/// holds for it from then on, beside `worker.base`.
pub(super) fn load(
    worker: &mut Worker<'_>,
    refinement: &Refinement,
    beside: u64,
) -> Result<(PatternRefinement, u64), L2dError> {
    let base = worker.base.saturating_add(beside);
    worker.budget.hold(base);
    let loading = refinement
        .disk_bytes
        .saturating_mul(64)
        .saturating_add(NATIVE_FIXED_BYTES);
    worker
        .budget
        .require_whole(loading, "loading a pattern refinement of this server")?;
    worker.budget.hold(base.saturating_add(loading));
    let loaded = PatternRefinement::load(&refinement.path, worker.budget)?;
    if loaded.revision != refinement.revision {
        return Err(L2dError::Runtime {
            detail: "a refinement file holds another revision than it was saved with".into(),
        });
    }
    let held = work_share(&loaded);
    worker.budget.hold(base);
    worker.budget.require_whole(
        held,
        "working on a loaded pattern refinement and its output",
    )?;
    worker.budget.hold(base.saturating_add(held));
    Ok((loaded, held))
}

/// What an action holds for a loaded refinement and what it builds from it: the
/// figure the project's discovery commands hold.
pub(super) fn work_share(refinement: &PatternRefinement) -> u64 {
    refinement
        .held_bytes()
        .saturating_mul(32)
        .saturating_add(NATIVE_FIXED_BYTES)
}

pub(super) fn pattern_row(pattern: &Pattern) -> Map<String, Value> {
    let mut row = Map::new();
    row.insert("pattern".into(), json!(pattern.id));
    row.insert("members".into(), json!(pattern.counts.members));
    row.insert("occurrences".into(), json!(pattern.counts.occurrences));
    row.insert(
        "distinct_texts".into(),
        json!(pattern.counts.distinct_texts),
    );
    row.insert(
        "possible_outcome_collision".into(),
        json!(pattern.possible_outcome_collision),
    );
    row
}

/// The page of patterns after `page.after`, and the bytes of template text in it.
pub(super) fn patterns_page(loaded: &PatternRefinement, page: &Page) -> (Value, u64) {
    let mut rows = Vec::with_capacity(page.limit);
    let mut shown_bytes = 0u64;
    let mut clipped = false;
    let mut last = None;
    let mut more = false;
    let (mut used, mut by_bytes) = (0usize, false);
    for pattern in &loaded.groups {
        if page.after.is_some_and(|after| pattern.id as u64 <= after) {
            continue;
        }
        if rows.len() == page.limit {
            more = true;
            break;
        }
        let mut row = pattern_row(pattern);
        let mut template_bytes = 0;
        let mut cut = false;
        if page.templates {
            let (shown, was_cut) = wire::display(&pattern.template, MAX_TEMPLATE_BYTES);
            template_bytes = shown.len() as u64;
            cut = was_cut;
            row.insert("template".into(), json!(shown));
        }
        let row = Value::Object(row);
        let written = row.to_string();
        let transport = 2 * (written.len() + 1) + wire::escape_bytes(&written);
        if used + transport > PAGE_ROWS_TRANSPORT_BYTES {
            // The page ends where the response would be full; it goes on from here.
            more = true;
            by_bytes = true;
            break;
        }
        used += transport;
        shown_bytes += template_bytes;
        clipped |= cut;
        last = Some(pattern.id);
        rows.push(row);
    }
    let returned = rows.len();
    (
        json!({
            "patterns": rows,
            "page": {
                "limit": page.limit,
                "returned": returned,
                "total": loaded.groups.len(),
                "next_after": if more { json!(last) } else { Value::Null },
            },
            "clipping": {"clipped": clipped || by_bytes, "rows_by_bytes": by_bytes,
                         "fields": if clipped { json!(["patterns.template"]) } else { json!([]) }},
        }),
        shown_bytes,
    )
}

/// What every result about a refinement states.
pub(super) fn head(
    refinement: &str,
    set: &Set,
    loaded: &PatternRefinement,
    parent: Option<&str>,
) -> Value {
    let settings = &loaded.catalogue.settings;
    let (members, occurrences) = set.tally.of(State::In);
    json!({
        "v": VERSION,
        "status": "ready",
        "refinement": refinement,
        "set": set.handle,
        "snapshot": set.snapshot.handle,
        "revision": loaded.revision,
        "parent": parent,
        "action": wire::display(&loaded.action, 200).0,
        "groups": loaded.groups.len(),
        "members": {"distinct_originals": members, "occurrences": occurrences},
        "ungrouped": {"members": loaded.ungrouped.members,
                      "occurrences": loaded.ungrouped.occurrences},
        "method": {
            "catalogue": loaded.catalogue.algorithm_revision,
            "catalogue_revision": loaded.catalogue_revision,
            "selection_revision": loaded.selection_revision,
            "engine": settings.engine,
            "max_patterns": settings.max_patterns,
            "similarity_per_mille": settings.similarity_per_mille,
            "masks": settings.masks.revision,
            "membership": "exact saved rows; a template is a summary, not a matcher",
        },
    })
}

pub(super) fn merged(mut head: Value, more: Value) -> Value {
    if let (Some(head), Value::Object(more)) = (head.as_object_mut(), more) {
        head.extend(more);
    }
    head
}

/// Saves `loaded` as a new refinement of `set` in a directory of its own and returns
/// the artifact. `changed` and the first page of patterns are part of its result.
pub(super) fn publish(
    worker: &mut Worker<'_>,
    set: &Arc<Set>,
    loaded: &PatternRefinement,
    parent: Option<&Refinement>,
    dir: Option<PathBuf>,
    changed: Value,
    mut cost: Cost,
) -> Result<Done, Fault> {
    let project = &worker.shared.config.project;
    let handle = wire::handle("refn", project, &[&set.handle, &loaded.revision]);
    if let Some(known) = registry(worker.shared).refinement(&handle) {
        // The same action on the same revision is the same refinement.
        if let Some(dir) = dir {
            let _ = std::fs::remove_dir_all(dir);
        }
        return Ok(Done {
            result: known.result.clone(),
            commit: None,
        });
    }
    let dir = match dir {
        Some(dir) => dir,
        None => {
            let dir = worker.fresh_dir("refine");
            std::fs::create_dir_all(&dir).map_err(|error| runtime("creating", &dir, &error))?;
            dir
        }
    };
    // Removed again unless the refinement is committed with its file.
    let scratch = Scratch(dir.clone());
    let config = &worker.shared.config;
    require_disk(
        &config.work_root,
        loaded.held_bytes(),
        config.free_disk_bytes,
        "saving a pattern refinement",
    )?;
    let path = dir.join("refinement.json");
    loaded.save(&path, worker.budget)?;
    let disk_bytes = std::fs::metadata(&path)
        .map_err(|error| runtime("reading the size of", &path, &error))?
        .len();
    let first = Page {
        after: None,
        limit: DEFAULT_ROWS,
        templates: false,
    };
    let (page, _) = patterns_page(loaded, &first);
    cost.set("output", loaded.groups.len() as u64)
        .set("candidates", set.tally.of(State::In).0)
        .set("disk_bytes", disk_bytes)
        .set("disk_peak_bytes", disk_bytes);
    let mut result = merged(
        head(
            &handle,
            set,
            loaded,
            parent.map(|parent| parent.handle.as_str()),
        ),
        page,
    );
    result["changed"] = changed;
    result["disclosure"] = worker.shared.disclosure(&set.snapshot);
    result["cost"] = cost.finish(worker);
    let result = wire::with_response_bytes(result);
    require_fit(&result)?;
    let held = 2 * result.len() as u64
        + (handle.capacity() + loaded.revision.len() + path.as_os_str().len()) as u64
        + parent.map_or(0, |parent| parent.handle.len() as u64)
        + ARTIFACT_FIXED_BYTES;
    worker.budget.hold(worker.base);
    worker
        .budget
        .require_whole(held, "keeping the description of a pattern refinement")?;
    worker.budget.hold(worker.base.saturating_add(held));
    let refinement = Refinement {
        handle,
        set: set.clone(),
        parent: parent.map(|parent| parent.handle.clone()),
        revision: loaded.revision.clone(),
        path,
        disk_bytes,
        result: result.clone(),
        held,
    };
    std::mem::forget(scratch);
    Ok(Done {
        result,
        commit: Some(Commit::Refinement(Arc::new(refinement))),
    })
}
