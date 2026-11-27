//! Pattern and neighbour drill-down (triager task 2.1, requirements 2.4 and 6.2): the
//! project's pattern catalogue, its refinement and its direct exemplar retrieval,
//! bound to the immutable sets of the service.
//!
//! Nothing here groups, splits, matches or measures a distance itself. A catalogue is
//! `PatternCatalogue::build_archive` over the `SelectionSet` the project's archive
//! search gives for the filter of a selection; a refinement revision is
//! `PatternRefinement` (`from_catalogue`, `split`, `merge`, `proposed_regex`,
//! `preview_query`); neighbours are `l2d_decide::exploration::explore`. What this
//! module adds is the binding: the saved search must name exactly the members of the
//! selection it is listed for, every revision is its own handle with its parent, and a
//! pattern or a neighbourhood becomes a selection like every other, with the states
//! of every original of the snapshot.
//!
//! # Memory
//!
//! A refinement is kept as the file its own `save` writes, in a directory of the work
//! directory, and is loaded for every action: between jobs the service holds only its
//! description. An action holds, for as long as it runs, what the project's own
//! loader asks for the file (64 times its bytes and [`NATIVE_FIXED_BYTES`]) and then
//! what the discovery commands hold for a loaded refinement and its output (32 times
//! what it keeps and [`NATIVE_FIXED_BYTES`]); the project's operations ask for what
//! they need beside that themselves, and an action that does not fit is refused with
//! the figures. The encoder of a vector search is held as its source states.

use std::sync::Arc;
use std::time::Instant;

use l2d_core::selections::Member;
use serde_json::{Map, Value, json};

use super::ops::{Commit, Cost, Done, Listed, Worker, require_fit, select_listed};
use super::state::{Population, Producer, Refinement, Set};
use super::wire::{self, Fault, VERSION};

mod catalogue;
mod neighbours;
mod revision;

use catalogue::{counts_of, patterns, record_ids, require_pattern};
use neighbours::{NeighbourSearch, neighbours};
use revision::{head, load, merged, pattern_row, patterns_page, publish, runtime, work_share};

/// The fixed part of what the project's pattern operations ask the budget for.
const NATIVE_FIXED_BYTES: u64 = 4 * 1024 * 1024;
/// The most members of a selection a catalogue is built for: the cap of the
/// project's saved searches.
pub(crate) const MAX_PATTERN_MEMBERS: u64 = 100_000;
/// The most bytes of a template or a proposed query a result shows.
const MAX_TEMPLATE_BYTES: usize = 256;
/// The most the rows of one page of patterns take of a tool result, in both its
/// forms: what the response limit leaves beside the head of the result.
const PAGE_ROWS_TRANSPORT_BYTES: usize = wire::PAYLOAD_TRANSPORT_BYTES - 8 * 1024;
/// The most record handles a preview lists of each of its four groups.
const PREVIEW_IDS: usize = 10;
/// The most neighbours a search returns, and the most of them its result lists.
pub(crate) const MAX_NEIGHBOURS: u64 = 1_000;

/// Which members of the refinement a neighbour search considers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Within {
    Pattern,
    OtherPatterns,
    All,
}

impl Within {
    pub fn name(self) -> &'static str {
        match self {
            Within::Pattern => "pattern",
            Within::OtherPatterns => "other_patterns",
            Within::All => "all",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Method {
    CharacterTrigram,
    Vector,
}

impl Method {
    pub fn name(self) -> &'static str {
        match self {
            Method::CharacterTrigram => "character_trigram",
            Method::Vector => "vector",
        }
    }
}

/// One page of the patterns of a refinement.
pub(crate) struct Page {
    /// The pattern after which the page starts.
    pub after: Option<u64>,
    pub limit: usize,
    /// Whether the templates are shown: text of the source, counted as evidence.
    pub templates: bool,
}

pub(crate) enum RefineTask {
    /// Builds the catalogue of a filter selection and its first refinement.
    Patterns { set: Arc<Set> },
    List {
        refinement: Arc<Refinement>,
        page: Page,
    },
    Split {
        refinement: Arc<Refinement>,
        pattern: u64,
        regex: String,
    },
    Merge {
        refinement: Arc<Refinement>,
        patterns: Vec<usize>,
    },
    Preview {
        refinement: Arc<Refinement>,
        pattern: u64,
        regex: Option<String>,
    },
    Neighbours {
        refinement: Arc<Refinement>,
        /// The position of the exemplar.
        exemplar: u64,
        method: Method,
        within: Within,
        top_k: u64,
        radius: f64,
        /// The refinement of a wider selection to search as well.
        target: Option<Arc<Refinement>>,
    },
    /// The selection of the members of one pattern (`filter` with syntax `pattern`).
    Select {
        scope: Population,
        refinement: Arc<Refinement>,
        pattern: u64,
    },
}

pub(crate) fn run(worker: &mut Worker<'_>, task: &RefineTask) -> Result<Done, Fault> {
    let started = Instant::now();
    match task {
        RefineTask::Patterns { set } => patterns(worker, set, started),
        RefineTask::List { refinement, page } => {
            let (loaded, _) = load(worker, refinement, 0)?;
            let (rows, shown_bytes) = patterns_page(&loaded, page);
            let mut result = merged(
                head(
                    &refinement.handle,
                    &refinement.set,
                    &loaded,
                    refinement.parent.as_deref(),
                ),
                rows,
            );
            let snapshot = &refinement.set.snapshot;
            let mut disclosure = worker.shared.disclosure_after(snapshot, shown_bytes);
            disclosure["template_bytes"] = json!(shown_bytes);
            result["disclosure"] = disclosure;
            result["cost"] = Cost::new(started).finish(worker);
            let result = wire::with_response_bytes(result);
            require_fit(&result)?;
            // The result is whole and fits: only now is the allowance spent on it.
            if shown_bytes > 0 {
                worker.shared.disclose(snapshot, shown_bytes)?;
            }
            Ok(Done {
                result,
                commit: None,
            })
        }
        RefineTask::Split {
            refinement,
            pattern,
            regex,
        } => {
            let (loaded, _) = load(worker, refinement, 0)?;
            let id = require_pattern(&loaded, *pattern)?;
            let next = loaded.split(id, regex, worker.budget)?;
            let made = next.groups.iter().map(|group| group.id).max().unwrap_or(id);
            let changed = json!({
                "operation": "split",
                "pattern": id,
                "new_pattern": made,
                "before": counts_of(&loaded, id),
                "kept": counts_of(&next, id),
                "split_off": counts_of(&next, made),
            });
            let set = refinement.set.clone();
            publish(
                worker,
                &set,
                &next,
                Some(refinement),
                None,
                changed,
                Cost::new(started),
            )
        }
        RefineTask::Merge {
            refinement,
            patterns,
        } => {
            let (loaded, _) = load(worker, refinement, 0)?;
            for pattern in patterns {
                require_pattern(&loaded, *pattern as u64)?;
            }
            let next = loaded.merge(patterns, worker.budget)?;
            let kept = patterns.iter().copied().min().unwrap_or(0);
            let before: Vec<Value> = patterns
                .iter()
                .map(|pattern| counts_of(&loaded, *pattern))
                .collect();
            let changed = json!({
                "operation": "merge",
                "patterns": patterns,
                "pattern": kept,
                "before": before,
                "merged": counts_of(&next, kept),
            });
            let set = refinement.set.clone();
            publish(
                worker,
                &set,
                &next,
                Some(refinement),
                None,
                changed,
                Cost::new(started),
            )
        }
        RefineTask::Preview {
            refinement,
            pattern,
            regex,
        } => {
            let (loaded, _) = load(worker, refinement, 0)?;
            let id = require_pattern(&loaded, *pattern)?;
            let (query, proposed) = match regex {
                Some(regex) => (regex.clone(), false),
                None => (loaded.proposed_regex(id, worker.budget)?, true),
            };
            let preview = loaded.preview_query(id, &query, worker.budget)?;
            let (shown, clipped) = wire::display(&query, 4 * MAX_TEMPLATE_BYTES);
            let snapshot = &refinement.set.snapshot;
            let disclosed = if proposed { shown.len() as u64 } else { 0 };

            let group =
                |members: &[Member]| json!({"count": members.len(), "first": record_ids(members)});
            let mut disclosure = worker.shared.disclosure_after(snapshot, disclosed);
            disclosure["query_bytes"] = json!(disclosed);
            let result = wire::with_response_bytes(json!({
                "v": VERSION,
                "status": "ready",
                "preview": {
                    "refinement": refinement.handle,
                    "refinement_revision": preview.refinement_revision,
                    "pattern": id,
                    "regex": shown,
                    "regex_proposed": proposed,
                    "regex_sha256": l2d_core::input::content_sha256(query.as_bytes()),
                    "member_matches": group(&preview.member_matches),
                    "member_misses": group(&preview.member_misses),
                    "background_matches": group(&preview.background_matches),
                    "background_misses": group(&preview.background_misses),
                    "background_scope": preview.background_scope,
                },
                "set": refinement.set.handle,
                "snapshot": snapshot.handle,
                "clipping": {"clipped": clipped,
                             "fields": if clipped { json!(["preview.regex"]) } else { json!([]) }},
                "disclosure": disclosure,
                "cost": Cost::new(started).finish(worker),
            }));
            require_fit(&result)?;
            if proposed {
                // A proposed query is made of the literal tokens of the members: it
                // is counted as evidence, once the result is whole and fits.
                worker.shared.disclose(snapshot, disclosed)?;
            }
            Ok(Done {
                result,
                commit: None,
            })
        }
        RefineTask::Neighbours {
            refinement,
            exemplar,
            method,
            within,
            top_k,
            radius,
            target,
        } => neighbours(
            worker,
            &NeighbourSearch {
                refinement,
                exemplar: *exemplar,
                method: *method,
                within: *within,
                top_k: *top_k,
                radius: *radius,
                target: target.as_ref(),
            },
            started,
        ),
        RefineTask::Select {
            scope,
            refinement,
            pattern,
        } => {
            let (loaded, held) = load(worker, refinement, 0)?;
            let id = require_pattern(&loaded, *pattern)?;
            let listed = Listed {
                scope,
                producer: Producer::Pattern {
                    refinement: refinement.handle.clone(),
                    revision: refinement.revision.clone(),
                    pattern: *pattern,
                },
                with_values: false,
                reason: "outside_producer_coverage",
                extra: Map::new(),
                held,
                cost: Cost::new(started),
            };
            let (result, set) = select_listed(worker, listed, &mut |put| {
                loaded.rows.iter().try_for_each(|row| match row.member {
                    Member::Position(position) => {
                        put(position, u8::from(row.pattern == Some(id)), 0.0)
                    }
                    Member::StoreId(_) => Ok(()),
                })
            })?;
            Ok(Done {
                result,
                commit: set.map(Commit::Set),
            })
        }
    }
}
