//! Triager task 2.1 through the service: pattern, neighbour and recommendation
//! drill-down (requirements 2.2, 2.3, 2.4, 3.2, 4.4 and 6.2).
//!
//! What the service returns is compared with what the project's own operations give
//! when they are called directly on the same archive: the archive search, the pattern
//! catalogue, its refinement, the exemplar retrieval and the saved policy report.
//! The issued-batch protocol is driven by the test as its model client.

#[path = "../support/mod.rs"]
mod support;

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;
use std::sync::Arc;

use l2d_core::patterns::refinement::PatternRefinement;
use l2d_core::patterns::{PatternCatalogue, PatternSettings};
use l2d_core::selections::{Member, SearchQuery, SearchSettings, SelectionSet};
use l2d_core::{L2dError, MemoryBudget, ZipInputSettings};
use l2d_decide::exploration::{
    self, CharacterTrigram, ExplorationEncoder, ExploreSettings, Representation,
};
use l2d_triager::service::{DisclosureProfile, EncoderSource, Encoders};
use serde_json::{Value, json};
use support::{Host, HostOptions, Orig, auth_entries, count, oracle, record_id};

mod batches;
mod evidence;
mod neighbours;
mod patterns;
mod venn;

fn zip_settings() -> ZipInputSettings {
    ZipInputSettings {
        entries: vec!["*.log".into()],
        ..ZipInputSettings::default()
    }
}

fn budget() -> MemoryBudget {
    support::budget(&HostOptions::default())
}

/// The refinement `l2d discover search` builds for `query` over `archive`, made with
/// the project's operations and nothing of the service.
fn native_refinement(archive: &Path, query: SearchQuery, work: &Path) -> PatternRefinement {
    let mut budget = budget();
    let zip = zip_settings();
    let (selection, _) = SelectionSet::search_archive(
        "triager",
        query,
        SearchSettings::default(),
        archive,
        &zip,
        &mut budget,
    )
    .unwrap();
    let catalogue = PatternCatalogue::build_archive(
        &selection,
        archive,
        &zip,
        &PatternSettings::default(),
        work,
        &mut budget,
    )
    .unwrap();
    PatternRefinement::from_catalogue(&catalogue, work, &mut budget).unwrap()
}

fn positions(members: &[Member]) -> Vec<String> {
    members
        .iter()
        .map(|member| match member {
            Member::Position(position) => record_id(*position),
            Member::StoreId(id) => panic!("a store member {id}"),
        })
        .collect()
}

/// The record IDs of the rows of `refinement` in `pattern`.
fn members_of(refinement: &PatternRefinement, pattern: usize) -> Vec<String> {
    let mut ids: Vec<String> = refinement
        .rows
        .iter()
        .filter(|row| row.pattern == Some(pattern))
        .map(|row| positions(std::slice::from_ref(&row.member)).remove(0))
        .collect();
    ids.sort();
    ids
}

fn record_ids(host: &Host, handle: &str) -> Vec<String> {
    host.all_records(handle, json!({}), 100)
        .iter()
        .map(|row| row["id"].as_str().unwrap().to_string())
        .collect()
}

fn refine(host: &Host, target: (&str, &str), action: Value) -> Value {
    host.ok(
        "triager_refine",
        json!({"v": 1, target.0: target.1, "action": action}),
    )
}

/// Every pattern of a refinement, read page by page.
fn all_patterns(host: &Host, refinement: &str, limit: u64) -> Vec<Value> {
    let mut rows = Vec::new();
    let mut after: Option<u64> = None;
    loop {
        let mut action = json!({"kind": "list", "limit": limit});
        if let Some(after) = after {
            action["after"] = json!(after);
        }
        let page = refine(host, ("refinement", refinement), action);
        rows.extend(page["patterns"].as_array().unwrap().iter().cloned());
        match page["page"]["next_after"].as_u64() {
            Some(next) => after = Some(next),
            None => return rows,
        }
    }
}

fn pattern_set(host: &Host, scope: &str, refinement: &str, pattern: u64) -> Value {
    host.ok(
        "triager_select",
        json!({"v": 1, "scope": scope, "producer": {
            "kind": "filter", "syntax": "pattern", "refinement": refinement, "pattern": pattern}}),
    )
}

fn issued(host: &Host, scope: &str, mut producer: Value) -> Value {
    producer["kind"] = json!("recommend");
    producer["method"] = json!("issued_batch");
    host.ok(
        "triager_select",
        json!({"v": 1, "scope": scope, "producer": producer}),
    )
}

fn issued_err(host: &Host, scope: &str, mut producer: Value) -> (String, String) {
    producer["kind"] = json!("recommend");
    producer["method"] = json!("issued_batch");
    host.err(
        "triager_select",
        json!({"v": 1, "scope": scope, "producer": producer}),
    )
}

fn batch_ids(batch: &Value) -> Vec<String> {
    batch["records"]
        .as_array()
        .unwrap()
        .iter()
        .map(|record| record["id"].as_str().unwrap().to_string())
        .collect()
}
