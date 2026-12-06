//! Reading committed artifacts: the overview, the region counts, a page of records
//! and the evidence of one record.
//!
//! These read the membership a selection or view keeps, in memory or on disk, and the
//! snapshot's relation; none of them reads the source, except an excerpt, which is one
//! admitted read of the source on the worker. Totals come from the committed counts,
//! never from a page. What a call builds stays within the adapter's fixed share
//! ([`super::ADAPTER_FIXED_BYTES`]): at most [`MAX_ROWS`](crate::service::wire::MAX_ROWS)
//! rows, one response, and the blocks a table is read through ([`READ_BLOCK_BYTES`]).
//!
//! The rows of a relation are in the order of the record IDs, so a page is the next
//! members after its cursor: it reads the codes of its population from the cursor on
//! and the rows of the members it returns, not the relation.

use std::sync::Arc;

use serde_json::{Map, Value, json};

use super::membership::{State, States};
use super::state::{Origin, Population, Set, Snapshot};
use super::tables::Scores;
use super::wire::{self, Fault, MAX_PATH_BYTES, PAYLOAD_TRANSPORT_BYTES, VERSION};
use crate::scope::{Locator, Original, RowBlock};

// The children keep their paths `super::<module>::...` of the service's modules:
// these imports make them resolve through this module.
use super::{facets, ops, process, project, recommend};

mod evidence;
mod explain;
mod overview;
mod records;

use explain::explain;

pub(crate) use evidence::{
    EXCERPT_TRANSPORT_BYTES, evidence, evidence_with_excerpt, excerpt_limit,
};
pub(crate) use explain::{EVIDENCE_DEFAULT, EVIDENCE_FIELDS, EvidenceTask, find_record};
pub(crate) use overview::{overview, regions};
pub(crate) use records::{FINAL_FIELDS, RECORD_FIELDS, RecordsRequest, final_records, records};

/// The named sets of an inspect request, resolved.
pub(crate) type Named = Vec<(String, Arc<Set>)>;

/// The most a read of committed tables holds at a time on a calling thread: a block
/// of the population and of three sets and a run of rows for the regions, or a block
/// of scores and of a parent for a rank.
pub(crate) const READ_BLOCK_BYTES: u64 =
    4 * States::BLOCK_BYTES as u64 + RowBlock::BYTES + Scores::BLOCK_BYTES as u64;

fn locator(snapshot: &Snapshot, original: &Original) -> (Value, bool) {
    match original.first {
        Locator::ArchiveLine { line, .. } => {
            // An entry name is data from the archive: shown escaped and bounded.
            let (path, _) = snapshot.summary.locate(original.id.0).unwrap_or(("", line));
            let (shown, clipped) = wire::display(path, MAX_PATH_BYTES);
            (json!({"entry": shown, "line": line}), clipped)
        }
        Locator::FileRecord { position } => (json!({"record": position}), false),
        Locator::StoreRow { seq } => (json!({"seq": seq}), false),
    }
}

fn coverage(population: &Population) -> Value {
    match population {
        Population::All(snapshot) => {
            let completeness = snapshot.scope.completeness();
            json!({
                "unit": "distinct_originals",
                "evaluated": completeness.originals,
                "not_evaluated": 0,
                "source_complete": completeness.complete,
            })
        }
        Population::Of(set) => {
            let (unknown, _) = set.tally.of(State::Unknown);
            json!({
                "unit": "distinct_originals",
                "evaluated": set.tally.parent().0 - unknown,
                "not_evaluated": unknown,
                "source_complete": set.snapshot.scope.completeness().complete,
            })
        }
    }
}

/// The named sets that are not independent of each other: a Venn recommendation and
/// every score set made by the scorer revision its policy scored with (requirement
/// 2.2). Empty when no such pair is named.
fn dependencies(sets: &Named) -> Vec<Value> {
    let mut found = Vec::new();
    for (name, set) in sets {
        // Also of sets a receipt retained.
        let Origin::Venn { scorer_revision } = Origin::of(&set.producer) else {
            continue;
        };
        let scorer_revision = &scorer_revision;
        for (other, scored) in sets {
            if matches!(Origin::of(&scored.producer), Origin::Score { scorer_revision: revision }
                if revision == *scorer_revision)
            {
                found.push(json!({
                    "set": name,
                    "depends_on": other,
                    "shared": "scorer_revision",
                    "scorer_revision": wire::display(scorer_revision, 160).0,
                    "meaning": "the policy scored with the scorer of this set: their \
                                agreement is not independent evidence",
                }));
            }
        }
    }
    found
}

/// What every inspect result states first.
pub(crate) fn head(view: &str, population: &Population) -> Map<String, Value> {
    let mut head = Map::new();
    head.insert("v".into(), json!(VERSION));
    head.insert("status".into(), json!("ready"));
    head.insert("view".into(), json!(view));
    head.insert("handle".into(), json!(population.handle()));
    head.insert("kind".into(), json!(population.kind()));
    head.insert("snapshot".into(), json!(population.snapshot().handle));
    head.insert("revision".into(), json!(population.revision()));
    head.insert("coverage".into(), coverage(population));
    head
}

/// What a read of committed tables cost: no source, no score, and the rows of the
/// index it read.
fn warm_cost(index_rows_read: u64) -> Value {
    json!({"archive_scans": 0, "rows_scored": 0, "index_rows_read": index_rows_read,
           "response_bytes": 0})
}

fn fits(payload: &str) -> Result<(), Fault> {
    if wire::transport_bytes(payload) > PAYLOAD_TRANSPORT_BYTES {
        return Err(Fault::runtime(
            "an inspect result does not fit the response limit",
        ));
    }
    Ok(())
}
