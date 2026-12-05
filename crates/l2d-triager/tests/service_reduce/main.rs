//! Triager task 1.3, requirements 2.3, 4.3, 6.1, 6.3 and 6.4 on the small fixture:
//! prepared results are reused, warm drilling reads no source and scores nothing, and
//! every job states its cost in the units of the scale gate. The same checks run on
//! the multi-million fixture through `tools/triager-scale`.

#[path = "../support/mod.rs"]
mod support;

use serde_json::{Value, json};
use support::{
    Host, HostOptions, Orig, auth_entries, count, ids, occurrences, oracle, score_of, top_k,
};

mod cost;
mod reuse;

fn row_ids(rows: &[Value]) -> Vec<String> {
    rows.iter()
        .map(|row| row["id"].as_str().unwrap().to_string())
        .collect()
}

/// The work counters of the server: what a warm call must leave unchanged.
fn work(host: &Host, snapshot: &str) -> Value {
    let activity = host.activity(snapshot);
    json!({
        "archive_scans": activity["archive_scans"],
        "bytes_unpacked": activity["bytes_unpacked"],
        "rows_scored": activity["rows_scored"],
        "scorer_loads": activity["scorer_loads"],
    })
}
