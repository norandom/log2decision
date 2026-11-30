//! The overview of an artifact and the region counts of up to three named sets.

use std::sync::Arc;

use serde_json::{Map, Value, json};

use super::super::membership::{State, States, code_in};
use super::super::state::{Population, Producer, Set, Shared};
use super::super::tables::BLOCK_ROWS;
use super::super::wire::{self, Fault, MAX_REGION_SETS, applied_limits};
use super::{Named, dependencies, fits, head, warm_cost};
use crate::scope::RowBlock;

/// The artifact as the call that made it returned it, and what the server did so far.
pub(crate) fn overview(shared: &Shared, population: &Population) -> Result<String, Fault> {
    let mut result = head("overview", population);
    let (originals, occurrences) = population.size();
    result.insert(
        "members".into(),
        json!({"distinct_originals": originals, "occurrences": occurrences}),
    );
    if let Population::Of(set) = population
        && let Some(matching) = super::facets::matching(set)
    {
        // A field or time view counts its occurrences that pass its drills apart from
        // every occurrence of its originals.
        result.insert("occurrences".into(), matching);
    }
    if let Population::Of(set) = population {
        // Where the set keeps its membership and scores, and what they take.
        result.insert(
            "tables".into(),
            json!({
                "on_disk": set.states.is_on_disk(),
                "disk_bytes": set.disk_bytes(),
                "memory_bytes": set.states.held_bytes(),
                "shares_scores": set.scores.is_some() && !set.owns_scores,
            }),
        );
    }
    let (mut dependencies_total, mut dependencies_listed) = (0u64, 0u64);
    if let Population::Of(set) = population
        && let Producer::Venn {
            scorer_revision, ..
        } = &set.producer
    {
        // Found now, not when the set was made: the score sets of this snapshot by
        // the scorer revision the policy scored with. C is not independent of them
        // (requirement 2.2), whichever was selected first.
        // Nothing is collected: the sets are counted as the registry is walked,
        // and the eight with the lowest handles are kept by reference, so the
        // list is the same however the registry orders its sets.
        let registry = super::ops::registry(shared);
        let mut lowest: Vec<&Arc<Set>> = Vec::with_capacity(wire::MAX_SETS + 1);
        for other in registry.sets() {
            let depends = other.snapshot.handle == set.snapshot.handle
                && matches!(&other.producer, Producer::Score { scorer, .. }
                    if scorer.revision == *scorer_revision);
            if !depends {
                continue;
            }
            dependencies_total += 1;
            let at = lowest.partition_point(|kept| kept.handle < other.handle);
            if at < wire::MAX_SETS {
                lowest.insert(at, other);
                lowest.truncate(wire::MAX_SETS);
            }
        }
        dependencies_listed = lowest.len() as u64;
        let revision = wire::display(scorer_revision, 160).0;
        let found: Vec<Value> = lowest
            .iter()
            .map(|other| {
                let model = match &other.producer {
                    Producer::Score { model, .. } => wire::display(model, 128).0,
                    _ => String::new(),
                };
                json!({"set": other.handle, "model": model, "shared": "scorer_revision",
                       "scorer_revision": revision})
            })
            .collect();
        result.insert("dependencies_total".into(), json!(dependencies_total));
        result.insert("dependencies".into(), Value::Array(found));
    }
    result.insert("activity".into(), shared.activity());
    result.insert("session".into(), shared.session());
    result.insert(
        "disclosure".into(),
        shared.disclosure(population.snapshot()),
    );
    result.insert("applied_limits".into(), applied_limits(0));
    // A list of dependencies that is shorter than their number says so.
    result.insert(
        "clipping".into(),
        if dependencies_total > dependencies_listed {
            json!({"clipped": true, "fields": ["dependencies"]})
        } else {
            json!({"clipped": false})
        },
    );
    result.insert("page".into(), Value::Null);
    result.insert("cost".into(), warm_cost(0));
    // The creating result is spliced in as it was returned, not parsed again.
    let artifact = match population {
        Population::All(snapshot) => &snapshot.result,
        Population::Of(set) => &set.result,
    };
    let payload = wire::settle_response_bytes(&mut Value::Object(result), &|mut payload| {
        payload.pop();
        payload.push_str(",\"artifact\":");
        payload.push_str(artifact);
        payload.push('}');
        payload
    });
    fits(&payload)?;
    Ok(payload)
}

/// The regions of up to three named sets within a population: every fully evaluated
/// combination, "none" included, and apart from them the combinations that hold a
/// set that was not evaluated. Both units; the counts add up to the population.
pub(crate) fn regions(population: &Population, sets: &Named) -> Result<String, Fault> {
    if sets.is_empty() || sets.len() > MAX_REGION_SETS {
        return Err(Fault::invalid(format!(
            "the regions view takes 1 to {MAX_REGION_SETS} named `sets`"
        )));
    }
    let snapshot = population.snapshot();
    let combinations = 3usize.pow(sets.len() as u32);
    let mut counts = vec![(0u64, 0u64); combinations];
    let rows = snapshot.scope.originals();
    let mut within = vec![0u8; States::BLOCK_BYTES];
    let mut codes: Vec<Vec<u8>> = sets
        .iter()
        .map(|_| vec![0u8; States::BLOCK_BYTES])
        .collect();
    let mut block = RowBlock::new();
    let mut first = 0;
    while first < rows {
        let in_block = population.read_block(first, &mut within)?;
        for ((_, set), codes) in sets.iter().zip(&mut codes) {
            set.states.read_block(first, codes)?;
        }
        let mut at = 0;
        while at < in_block {
            let run = snapshot.scope.rows(first + at as u64, false, &mut block)? as usize;
            for at in at..(at + run).min(in_block) {
                if code_in(&within, at) != State::In as u8 {
                    continue;
                }
                let mut combination = 0;
                for codes in codes.iter().rev() {
                    combination = combination * 3 + State::of(code_in(codes, at)) as usize;
                }
                counts[combination].0 += 1;
                counts[combination].1 += block.occurrences(first + at as u64);
            }
            at += run;
        }
        first += BLOCK_ROWS;
    }
    let (mut known, mut unknown) = (Vec::new(), Vec::new());
    let mut not_evaluated = (0u64, 0u64);
    let mut total = (0u64, 0u64);
    // In before out, the first set varying slowest: in/in, in/out, out/in, out/out.
    let order = [State::In, State::Out, State::Unknown];
    let mut digits = vec![0usize; sets.len()];
    loop {
        let states: Vec<State> = digits.iter().map(|digit| order[*digit]).collect();
        let at = states
            .iter()
            .rev()
            .fold(0, |at, state| at * 3 + *state as usize);
        let membership: Map<String, Value> = sets
            .iter()
            .zip(&states)
            .map(|((name, _), state)| (name.clone(), json!(state.name())))
            .collect();
        let (originals, occurrences) = counts[at];
        total.0 += originals;
        total.1 += occurrences;
        let region = json!({
            "membership": membership,
            "distinct_originals": originals,
            "occurrences": occurrences,
        });
        if states.contains(&State::Unknown) {
            not_evaluated.0 += originals;
            not_evaluated.1 += occurrences;
            if originals > 0 {
                unknown.push(region);
            }
        } else {
            known.push(region);
        }
        let mut place = sets.len();
        loop {
            if place == 0 {
                break;
            }
            place -= 1;
            digits[place] += 1;
            if digits[place] < 3 {
                break;
            }
            digits[place] = 0;
        }
        if digits.iter().all(|digit| *digit == 0) {
            break;
        }
    }
    if total != population.size() {
        return Err(Fault::runtime(
            "the regions do not add up to their parent population",
        ));
    }
    let named: Map<String, Value> = sets
        .iter()
        .map(|(name, set)| (name.clone(), json!(set.handle)))
        .collect();
    let mut result = head("regions", population);
    result.insert("sets".into(), Value::Object(named));
    result.insert("dependencies".into(), Value::Array(dependencies(sets)));
    result.insert(
        "parent".into(),
        json!({"handle": population.handle(), "distinct_originals": total.0, "occurrences": total.1}),
    );
    result.insert("regions".into(), Value::Array(known));
    result.insert("unknown_regions".into(), Value::Array(unknown));
    result.insert(
        "unknown".into(),
        json!({"distinct_originals": not_evaluated.0, "occurrences": not_evaluated.1}),
    );
    result.insert(
        "complete".into(),
        json!(not_evaluated.0 == 0 && snapshot.scope.completeness().complete),
    );
    result.insert("cost".into(), warm_cost(rows));
    result.insert("applied_limits".into(), applied_limits(0));
    result.insert("clipping".into(), json!({"clipped": false}));
    result.insert("page".into(), Value::Null);
    let payload = wire::with_response_bytes(Value::Object(result));
    fits(&payload)?;
    Ok(payload)
}
