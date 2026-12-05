//! Triager task 1.2: the shared operations behind the MCP adapter and the CLI
//! (requirements 1.2, 2.1, 2.3, 4.1, 4.2, 4.3, 4.4, 6.1 and 6.2), driven through
//! `Service::call` as both adapters drive them, and compared with an oracle computed
//! from the archive's lines and with the existing selection search.

#[path = "../support/mod.rs"]
mod support;

use std::collections::BTreeSet;
use std::time::Duration;

use l2d_core::resource::{BusyChoice, ResourceGuard};
use l2d_core::selections::{Member, SearchQuery, SearchSettings, SelectionSet};
use l2d_core::{MemoryBudget, MemorySettings, ZipInputSettings};
use l2d_triager::scope::IndexPlacement;
use l2d_triager::service::{
    DisclosureProfile, MAX_EXCERPT_BYTES, MAX_RESULT_BYTES, MAX_ROWS, transport_bytes,
};
use serde_json::{Value, json};
use support::{
    GIB, Host, HostOptions, Orig, auth_entries, count, ids, occurrences, oracle, record_id,
    score_of, top_k,
};

mod access;
mod jobs;
mod reduction;
mod requests;
mod sets;

fn row_ids(rows: &[Value]) -> Vec<String> {
    rows.iter()
        .map(|row| row["id"].as_str().unwrap().to_string())
        .collect()
}

fn minus(a: &[Orig], b: &[Orig]) -> Vec<Orig> {
    let b: BTreeSet<u64> = b.iter().map(|original| original.position).collect();
    a.iter()
        .filter(|original| !b.contains(&original.position))
        .cloned()
        .collect()
}
