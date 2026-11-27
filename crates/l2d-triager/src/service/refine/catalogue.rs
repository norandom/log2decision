//! The catalogue of a filter selection and the patterns of a revision.

use std::sync::Arc;
use std::sync::atomic::Ordering;
use std::time::Instant;

use l2d_core::L2dError;
use l2d_core::patterns::refinement::PatternRefinement;
use l2d_core::patterns::{PatternCatalogue, PatternSettings};
use l2d_core::selections::{Member, SearchQuery, SearchSettings, SelectionSet};
use serde_json::Value;

use super::super::membership::State;
use super::super::ops::{Cost, Done, Scratch, Worker, registry};
use super::super::state::{Producer, Set, Snapshot};
use super::super::tables::require_disk;
use super::super::wire::{self, Fault};
use super::{MAX_PATTERN_MEMBERS, PREVIEW_IDS, pattern_row, publish, runtime, work_share};
use crate::scope::archive_summary_bytes;

/// The search of the project that gives the members of a filter selection.
fn query_of(set: &Set) -> Result<SearchQuery, Fault> {
    let refused = |what: &str| {
        Fault::refused(format!(
            "patterns are listed for a `filter` selection (literal, glob or regex) over a \
             whole snapshot, the form the project's pattern catalogue takes its members in; \
             `{}` is {what}. Select the filter in the snapshot and refine that",
            set.handle
        ))
    };
    if set.parent.is_some() {
        return Err(refused("a set inside another set"));
    }
    match &set.producer {
        Producer::Filter {
            syntax,
            query,
            case_insensitive,
        } => {
            let (text, insensitive) = (query.clone(), *case_insensitive);
            Ok(match *syntax {
                "literal" => SearchQuery::Literal { text, insensitive },
                "glob" => SearchQuery::Glob {
                    pattern: text,
                    insensitive,
                },
                _ => SearchQuery::Regex {
                    pattern: text,
                    insensitive,
                },
            })
        }
        _ => Err(refused("made by another producer")),
    }
}

fn count_scan(worker: &Worker<'_>, snapshot: &Snapshot) -> u64 {
    let unpacked = snapshot.scope.selected_bytes().unwrap_or_default().unpacked;
    let activity = &worker.shared.activity;
    activity.archive_scans.fetch_add(1, Ordering::Relaxed);
    activity
        .bytes_unpacked
        .fetch_add(unpacked, Ordering::Relaxed);
    unpacked
}

pub(super) fn patterns(
    worker: &mut Worker<'_>,
    set: &Arc<Set>,
    started: Instant,
) -> Result<Done, Fault> {
    let known = registry(worker.shared)
        .refinements()
        .find(|known| known.parent.is_none() && known.set.handle == set.handle)
        .cloned();
    if let Some(known) = known {
        // The catalogue of a selection is built once: nothing is read again.
        return Ok(Done {
            result: known.result.clone(),
            commit: None,
        });
    }
    let query = query_of(set)?;
    let (members, _) = set.tally.of(State::In);
    if members == 0 || members > MAX_PATTERN_MEMBERS {
        return Err(Fault::refused(format!(
            "the selection has {members} members, and a pattern catalogue is built for 1 to \
             {MAX_PATTERN_MEMBERS}; narrow the filter. Nothing was read"
        )));
    }
    let snapshot = set.snapshot.clone();
    let limits = worker.shared.config.patterns;
    let settings = PatternSettings {
        max_patterns: limits.max_patterns,
        max_text_bytes: limits.max_text_bytes,
        ..PatternSettings::default()
    };
    let config = &worker.shared.config;
    // The spooled originals, the membership stream and the refinement, each at most a
    // selected text of the longest kind written as JSON.
    let disk = members.saturating_mul(3 * (2 * settings.max_text_bytes as u64 + 512));
    require_disk(
        &config.work_root,
        disk,
        config.free_disk_bytes,
        "building a pattern catalogue",
    )?;
    let dir = worker.fresh_dir("refine");
    std::fs::create_dir_all(&dir).map_err(|error| runtime("creating", &dir, &error))?;
    let scratch = Scratch(dir.clone());
    worker.budget.note_spill();
    let base = worker.base;
    worker.budget.hold(base);
    let mut cost = Cost::new(started);

    // The members, as the project's archive search finds them.
    worker.check_cancel()?;
    let mut unpacked = count_scan(worker, &snapshot);
    let (selection, summary) = SelectionSet::search_archive(
        "triager",
        query,
        SearchSettings {
            max_members: MAX_PATTERN_MEMBERS,
        },
        &snapshot.path,
        &snapshot.zip,
        worker.budget,
    )?;
    let records = summary.input.records;
    let mut held = selection
        .held_bytes()
        .saturating_add(archive_summary_bytes(&summary));
    worker.budget.hold(base.saturating_add(held));
    drop(summary);
    held = selection.held_bytes();
    worker.budget.hold(base.saturating_add(held));
    // They must be the members of the selection, one for one: a catalogue of another
    // population would be stated under this selection's handle.
    let mut joined = 0u64;
    snapshot
        .scope
        .join_selection(&selection, worker.budget, |_, original| {
            let row = snapshot.scope.row_of(original.id.0)?;
            match row.map(|row| set.states.get(row)).transpose()? {
                Some(State::In) => {
                    joined += 1;
                    Ok(())
                }
                _ => Err(L2dError::Refused {
                    reason: format!(
                        "the project's search finds the record {}, which is no member of the \
                         selection; nothing was committed",
                        wire::record_id(original.id.0)
                    ),
                }),
            }
        })
        .map_err(L2dError::from)?;
    if joined != members {
        return Err(Fault::refused(format!(
            "the project's search finds {joined} of the {members} members of the selection; \
             nothing was committed"
        )));
    }
    worker.check_cancel()?;

    // The catalogue and its first refinement, as `l2d discover search` builds them.
    unpacked += count_scan(worker, &snapshot);
    let catalogue_dir = dir.join("catalogue");
    let catalogue = PatternCatalogue::build_archive(
        &selection,
        &snapshot.path,
        &snapshot.zip,
        &settings,
        &catalogue_dir,
        worker.budget,
    )?;
    held = held.saturating_add(catalogue.held_bytes());
    worker.budget.hold(base.saturating_add(held));
    worker.check_cancel()?;
    let loaded = PatternRefinement::from_catalogue(&catalogue, &catalogue_dir, worker.budget)?;
    let share = work_share(&loaded);
    worker
        .budget
        .require_whole(share, "working on a new pattern refinement and its output")?;
    worker
        .budget
        .hold(base.saturating_add(held).saturating_add(share));
    drop((selection, catalogue));
    let _ = std::fs::remove_dir_all(&catalogue_dir);
    worker.budget.hold(base.saturating_add(share));
    cost.set("archive_scans", 2)
        .set("bytes_unpacked", unpacked)
        .set("records_scanned", 2 * records)
        .set("distinct_originals", snapshot.scope.originals());
    std::mem::forget(scratch);
    publish(worker, set, &loaded, None, Some(dir), Value::Null, cost)
}

pub(super) fn counts_of(loaded: &PatternRefinement, pattern: usize) -> Value {
    loaded
        .groups
        .iter()
        .find(|group| group.id == pattern)
        .map_or(Value::Null, |group| Value::Object(pattern_row(group)))
}

pub(super) fn require_pattern(loaded: &PatternRefinement, pattern: u64) -> Result<usize, Fault> {
    loaded
        .groups
        .iter()
        .map(|group| group.id)
        .find(|id| *id as u64 == pattern)
        .ok_or_else(|| {
            Fault::new(
                "unknown_pattern",
                format!("this refinement revision has no pattern {pattern}"),
            )
        })
}

pub(super) fn record_ids(members: &[Member]) -> Vec<String> {
    members
        .iter()
        .filter_map(|member| match member {
            Member::Position(position) => Some(wire::record_id(*position)),
            Member::StoreId(_) => None,
        })
        .take(PREVIEW_IDS)
        .collect()
}
