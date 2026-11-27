//! The neighbours of an exemplar, found by its encoder.

use std::collections::BTreeMap;
use std::sync::Arc;
use std::sync::atomic::Ordering;
use std::time::Instant;

use l2d_core::selections::Member;
use l2d_core::{L2dError, MemoryBudget};
use l2d_decide::exploration::{self, CharacterTrigram, ExplorationEncoder, ExploreSettings};
use serde_json::{Map, json};

use super::super::membership::{ABSTAINED, State};
use super::super::ops::{Commit, Cost, Done, Listed, Worker, known_selection, select_listed};
use super::super::state::{Population, Producer, Refinement};
use super::super::wire::{self, DEFAULT_ROWS, Fault};
use super::{Method, Within, load};

/// The encoder of a neighbour search, open for as long as the search runs.
struct Encoder {
    budget_held: u64,
    encoder: Box<dyn ExplorationEncoder>,
}

fn open_encoder(worker: &mut Worker<'_>, method: Method, held: u64) -> Result<Encoder, Fault> {
    let shared = worker.shared;
    match method {
        Method::CharacterTrigram => Ok(Encoder {
            budget_held: 0,
            encoder: Box::new(CharacterTrigram),
        }),
        Method::Vector => {
            let source = shared.config.encoder.as_ref().ok_or_else(|| {
                Fault::unsupported(
                    "the neighbour method `vector` needs an encoder profile, and the host \
                     configured none; use `character_trigram`",
                )
            })?;
            let session = source.0.session_bytes();
            let budget: &mut MemoryBudget = worker.budget;
            budget.require_whole(session, "the encoder session of a neighbour search")?;
            let encoder = source.0.open(budget).map_err(|error| {
                // Why is the host's to read: the error names files of its profile
                // and runtime.
                eprintln!("triager: opening the encoder of a neighbour search failed: {error}");
                Fault::refused(format!(
                    "the encoder of the neighbour method `vector` could not be opened on this \
                     host ({}); the host's diagnostics state why. Nothing was encoded",
                    match error {
                        L2dError::Missing { .. } => "a file of its profile or runtime is missing",
                        L2dError::Refused { .. } => "it was refused",
                        L2dError::InvalidInput { .. } => "its configuration is not usable",
                        L2dError::Runtime { .. } => "it failed",
                    }
                ))
            })?;
            budget.hold(worker.base.saturating_add(held).saturating_add(session));
            Ok(Encoder {
                budget_held: session,
                encoder,
            })
        }
    }
}

pub(super) struct NeighbourSearch<'a> {
    pub(super) refinement: &'a Arc<Refinement>,
    pub(super) exemplar: u64,
    pub(super) method: Method,
    pub(super) within: Within,
    pub(super) top_k: u64,
    pub(super) radius: f64,
    pub(super) target: Option<&'a Arc<Refinement>>,
}

pub(super) fn neighbours(
    worker: &mut Worker<'_>,
    search: &NeighbourSearch<'_>,
    started: Instant,
) -> Result<Done, Fault> {
    let refinement = search.refinement;
    let snapshot = refinement.set.snapshot.clone();
    // The search is named before anything is loaded or encoded: asked again, it is
    // the selection it made, and no encoder is opened for it.
    let (method, profile) = match search.method {
        Method::CharacterTrigram => (
            CharacterTrigram.method().to_string(),
            CharacterTrigram.profile().to_string(),
        ),
        Method::Vector => {
            let source = worker.shared.config.encoder.as_ref().ok_or_else(|| {
                Fault::unsupported(
                    "the neighbour method `vector` needs an encoder profile, and the host \
                     configured none; use `character_trigram`",
                )
            })?;
            (
                source.0.method().to_string(),
                source.0.profile().to_string(),
            )
        }
    };
    let mut described = json!({
        "kind": "neighbours",
        "version": 1,
        "refinement": refinement.handle,
        "refinement_revision": refinement.revision,
        "exemplar": wire::record_id(search.exemplar),
        "method": search.method.name(),
        "native_method": method,
        "profile": profile,
        "within": search.within.name(),
        "top_k": search.top_k,
        "radius": search.radius,
    });
    if let Some(target) = search.target {
        described["target"] = json!(target.handle);
        described["target_revision"] = json!(target.revision);
    }
    let producer = Producer::Neighbours { described };
    let population = Population::All(snapshot);
    if let (_, Some(known)) = known_selection(worker, &population, &producer) {
        return Ok(Done {
            result: known.result.clone(),
            commit: None,
        });
    }
    let (seed, mut held) = load(worker, refinement, 0)?;
    let target = match search.target {
        Some(target) => {
            let (loaded, more) = load(worker, target, held)?;
            held = held.saturating_add(more);
            Some(loaded)
        }
        None => None,
    };
    let exemplar_row = seed
        .rows
        .iter()
        .position(|row| row.member == Member::Position(search.exemplar))
        .ok_or_else(|| {
            Fault::new(
                "record_not_in_scope",
                format!(
                    "`{}` is no member of the selection this refinement groups",
                    wire::record_id(search.exemplar)
                ),
            )
        })?;
    let settings = ExploreSettings {
        exemplar_row,
        scope: match search.within {
            Within::Pattern => exploration::Scope::WithinPattern,
            Within::OtherPatterns => exploration::Scope::AcrossPatterns,
            Within::All => exploration::Scope::AllPatterns,
        },
        top_k: search.top_k as usize,
        radius: search.radius,
        expected_profile: None,
    };
    let mut encoder = open_encoder(worker, search.method, held)?;
    if encoder.encoder.profile() != profile || encoder.encoder.method() != method {
        return Err(Fault::runtime(
            "the encoder that was opened states another profile than its source",
        ));
    }
    let report = exploration::explore(
        &seed,
        target.as_ref(),
        &settings,
        encoder.encoder.as_mut(),
        worker.budget,
    );
    let session = encoder.budget_held;
    drop(encoder);
    // What the search admitted for its report stays held; the session is let go.
    let report = report?;
    let held_now = worker.budget.held_bytes().saturating_sub(session);
    worker.budget.hold(held_now);
    let held = held_now.saturating_sub(worker.base);
    let encoded = match search.method {
        Method::Vector => report.eligible + 1,
        Method::CharacterTrigram => 0,
    };
    worker
        .shared
        .activity
        .rows_encoded
        .fetch_add(encoded, Ordering::Relaxed);

    // Every member the search could have returned is evaluated: a neighbour is in,
    // another member out, and one the encoder could not represent not evaluated.
    let mut listing: BTreeMap<u64, (u8, f32)> = BTreeMap::new();
    for row in seed
        .rows
        .iter()
        .chain(target.iter().flat_map(|target| &target.rows))
    {
        if let Member::Position(position) = row.member {
            listing.insert(position, (State::Out as u8, f32::NAN));
        }
    }
    listing.insert(search.exemplar, (State::In as u8, 0.0));
    let position_of = |member: &Member| match member {
        Member::Position(position) => Ok(*position),
        Member::StoreId(_) => Err(Fault::runtime("a neighbour of an archive names a store")),
    };
    for unsupported in &report.unsupported {
        listing.insert(
            position_of(&unsupported.member.row.member)?,
            (ABSTAINED, f32::NAN),
        );
    }
    let mut shown = Vec::new();
    for neighbour in &report.neighbours {
        let position = position_of(&neighbour.row.member)?;
        let distance = neighbour.distance.unwrap_or(f64::NAN);
        listing.insert(position, (State::In as u8, distance as f32));
        if shown.len() < DEFAULT_ROWS {
            shown.push(json!({
                "id": wire::record_id(position),
                "distance": distance,
                "outside_seed": neighbour.outside_saved_search,
            }));
        }
    }
    let mut extra = Map::new();
    extra.insert(
        "neighbours".into(),
        json!({
            "returned": report.neighbours.len(),
            "includes_exemplar": true,
            "listed": shown,
            "distance_range": report.distance_range,
            "within_radius_before_top_k": {
                "members": report.support.members,
                "occurrences": report.support.occurrences,
                "distinct_texts": report.support.distinct_texts,
            },
            "scanned": report.scanned,
            "eligible": report.eligible,
            "not_represented": report.unsupported.len(),
            "connectivity": "direct reach to the exemplar only",
        }),
    );
    let mut cost = Cost::new(started);
    cost.set("rows_encoded", encoded)
        .set("candidates", report.eligible);
    drop(report);
    let listed = Listed {
        scope: &population,
        producer,
        with_values: true,
        reason: "outside_producer_coverage",
        extra,
        held,
        cost,
    };
    let (result, set) = select_listed(worker, listed, &mut |put| {
        listing
            .iter()
            .try_for_each(|(position, (code, value))| put(*position, *code, *value))
    })?;
    Ok(Done {
        result,
        commit: set.map(Commit::Set),
    })
}
