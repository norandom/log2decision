//! Triager task 2.1, the findings of review round 1 as tests: a batch cut by bytes is
//! issued whole or not at all, a collected set reads the same whatever its run does
//! later, nothing of a host file or a host path reaches a response, the dependency of
//! a Venn set does not depend on what was selected before it, and the bounds of the
//! protocol the first round left untested.

#[path = "../support/mod.rs"]
mod support;

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

use l2d_core::{L2dError, MemoryBudget, ZipInputSettings};
use l2d_decide::exploration::ExplorationEncoder;
use l2d_triager::service::{
    DisclosureProfile, EncoderSource, Encoders, HostConfig, Service, TablePlacement,
};
use serde_json::{Value, json};
use support::{
    Host, HostOptions, MIB, Orig, TestScorers, auth_entries, count, oracle, write_archive,
};

mod bounds;
mod disclosure;
mod issue;
mod venn;

/// One entry of sign-in failures whose texts are 60 to 200 bytes long.
fn long_entries() -> Vec<(String, Vec<String>)> {
    let lines = (0..700)
        .map(|index| {
            format!(
                "login failed user=u{index:03} detail={}",
                "x".repeat(30 + (index * 37) % 140)
            )
        })
        .collect();
    vec![("app/long.log".into(), lines)]
}

fn issued_args(scope: &str, mut producer: Value) -> Value {
    producer["kind"] = json!("recommend");
    producer["method"] = json!("issued_batch");
    json!({"v": 1, "scope": scope, "producer": producer})
}

fn issued(host: &Host, scope: &str, producer: Value) -> Value {
    host.ok("triager_select", issued_args(scope, producer))
}

fn batch_ids(batch: &Value) -> Vec<String> {
    batch["records"]
        .as_array()
        .unwrap()
        .iter()
        .map(|record| record["id"].as_str().unwrap().to_string())
        .collect()
}

fn ids_of(host: &Host, handle: &str) -> Vec<String> {
    host.all_records(handle, json!({}), 100)
        .iter()
        .map(|row| row["id"].as_str().unwrap().to_string())
        .collect()
}

fn disclosure(host: &Host, snapshot: &str) -> Value {
    host.ok(
        "triager_inspect",
        json!({"v": 1, "handle": snapshot, "view": "overview"}),
    )["disclosure"]
        .clone()
}

/// A host whose configuration `edit` changes before the service starts.
fn host_with(
    entries: &[(String, Vec<String>)],
    options: HostOptions,
    edit: impl FnOnce(&mut HostConfig, &Path),
) -> Host {
    let dir = tempfile::tempdir().unwrap();
    write_archive(&dir.path().join("private.zip"), entries);
    write_archive(&dir.path().join("public.zip"), entries);
    let mut config = support::config(dir.path(), "project-one", &options);
    edit(&mut config, dir.path());
    let service = Service::start(
        config,
        support::budget(&options),
        Box::new(TestScorers {
            delay: options.delay,
        }),
    )
    .unwrap();
    Host { dir, service }
}

/// A saved policy report as `l2d triage` writes one with an incompatible profile:
/// every decision is routed to review as unsupported. `source_path` is the path the
/// report says its IDs were derived from.
fn policy_report(
    source_path: &str,
    content_sha256: &Value,
    entries: &[String],
    decided: &[&Orig],
) -> Value {
    let mut rows: Vec<(String, &Orig)> = decided
        .iter()
        .map(|original| (l2d_store::log_id(source_path, &original.text), *original))
        .collect();
    rows.sort_by(|a, b| a.0.cmp(&b.0));
    let decisions: Vec<Value> = rows
        .iter()
        .enumerate()
        .map(|(index, (id, original))| {
            json!({
                "input": {"id": id, "text": original.text, "group": null},
                "score": {"kind": "mark-set", "revision": "rev-1",
                          "comparison_class_assumed": true,
                          "diagnostic_ratio": 0.75, "actionable_ratio": null},
                "vector": null, "queue": "Review", "reason": "Unsupported",
                "explanation": "incompatible exploration profile; actionable ratio withheld",
                "allocation": match index { 0 => json!("UnknownConflict"),
                                            1 | 2 => json!("General"), _ => Value::Null },
            })
        })
        .collect();
    let zip = ZipInputSettings {
        entries: entries.to_vec(),
        ..ZipInputSettings::default()
    };
    json!({
        "format": 1,
        "query_source": {
            "path": source_path,
            "content_sha256": content_sha256,
            "archive_entries": entries,
            "interpretation": l2d_core::marks::InputInterpretation::archive(&zip),
        },
        "policy": {
            "version": "test-v1", "selection_provenance": "synthetic test", "low": 0.2, "high": 0.8,
            "corroboration": 1,
            "reach": {"radius": 0.2, "top_k": 2, "minimum_labelled_support": 1,
                      "expected_profile": "expected"},
            "require_calibration": false, "review_budget": 4, "unknown_slots": 1,
            "audit_slots": 1, "audit_seed": 5
        },
        "eligibility": l2d_decide::policy::ELIGIBILITY,
        "allocation_rule": l2d_decide::policy::ALLOCATION,
        "scorer_revision": "rev-1", "evidence_revision": "history-v1",
        "actual_profile": "incompatible",
        "calibration": "Missing",
        "qualification": "Exploratory; qualification incomplete. Policy mechanics and local support do not establish deployment quality.",
        "decisions": decisions,
        "unknown": {"configured": 1, "selected": 1, "unused": 0},
        "general": {"configured": 2, "selected": 2, "unused": 0},
        "audit": {"configured": 1, "selected": 0, "unused": 1},
        "deferred": decided.len() - 3
    })
}

fn venn_args(scope: &str, policy: &str) -> Value {
    json!({"v": 1, "scope": scope, "producer": {
        "kind": "recommend", "method": "venn", "policy": policy,
        "membership": "investigate_or_review"}})
}
