//! Requirement 4.4: under the public-development profile private evidence cannot reach
//! issued batches, and the allowance bounds them.

use super::*;

/// Requirement 4.4: under the public-development profile a private source cannot
/// reach an issued batch or a pattern template, and batches stop at the evidence
/// allowance of the session; under the local profile the local client is issued the
/// private source.
#[test]
fn private_evidence_cannot_reach_issued_batches_and_the_allowance_bounds_them() {
    let entries = auth_entries();
    let options = HostOptions {
        profile: DisclosureProfile::PublicDevelopment,
        evidence_allowance_bytes: 100,
        ..HostOptions::default()
    };
    let host = Host::new(&entries, options);
    // The private source is not opened by reference or by path: no handle of it
    // exists that a batch could be issued for.
    let mine = host.dir.path().join("allowed").join("mine.zip");
    for source in [
        json!({"ref": "private"}),
        json!({"path": mine.to_string_lossy()}),
    ] {
        let (code, message) = host.err("triager_open", json!({"v": 1, "source": source}));
        assert_eq!(code, "disclosure_refused", "{message}");
    }
    assert!(!host.work().join("snapshot-1").exists());
    let snapshot = host.open("public-fixture")["snapshot"]
        .as_str()
        .unwrap()
        .to_string();
    let b = host.select_filter(&snapshot, "literal", "login failed");
    let b_set = b["set"].as_str().unwrap();
    // The allowance of 100 bytes holds three excerpts of the fixture, not eight.
    let batch = issued(
        &host,
        b_set,
        json!({"action": "issue", "limit": 8, "projection": ["excerpt"]}),
    );
    let records = batch["records"].as_array().unwrap();
    let disclosed: u64 = records
        .iter()
        .map(|record| record["excerpt"].as_str().unwrap().len() as u64)
        .sum();
    assert!(
        !records.is_empty() && records.len() < 8,
        "{}",
        records.len()
    );
    assert!(disclosed <= 100);
    assert_eq!(batch["clipping"]["rows_by_allowance"], true);
    assert_eq!(
        batch["disclosure"]["remaining_evidence_bytes"],
        100 - disclosed
    );
    let (code, message) = issued_err(
        &host,
        b_set,
        json!({"action": "issue", "limit": 8, "projection": ["excerpt"]}),
    );
    assert_eq!(code, "disclosure_refused", "{message}");
    // Templates and proposed queries are text of the source and count the same way.
    let p = refine(&host, ("set", b_set), json!({"kind": "patterns"}));
    let (code, _) = host.err(
        "triager_refine",
        json!({"v": 1, "refinement": p["refinement"],
               "action": {"kind": "list", "projection": ["template"]}}),
    );
    assert_eq!(code, "disclosure_refused");
    // Counts, handles and memberships stay available.
    let listed = refine(
        &host,
        ("refinement", p["refinement"].as_str().unwrap()),
        json!({"kind": "list"}),
    );
    assert!(
        listed["patterns"]
            .as_array()
            .unwrap()
            .iter()
            .all(|row| row.get("template").is_none())
    );
    let ids = issued(
        &host,
        b_set,
        json!({"action": "issue", "run": "ids", "limit": 5}),
    );
    assert_eq!(ids["records"].as_array().unwrap().len(), 5);

    // The local profile: the client is the local analyst or a local model, and the
    // private source is issued to it without an allowance.
    let local = Host::new(&entries, HostOptions::default());
    let snapshot = local.open("private")["snapshot"]
        .as_str()
        .unwrap()
        .to_string();
    let b = local.select_filter(&snapshot, "literal", "login failed");
    let batch = issued(
        &local,
        b["set"].as_str().unwrap(),
        json!({"action": "issue", "limit": 8, "projection": ["excerpt"]}),
    );
    assert_eq!(batch["records"].as_array().unwrap().len(), 8);
    assert_eq!(batch["disclosure"]["profile"], "private_local");
    assert_eq!(batch["disclosure"]["source_class"], "private");
    assert_eq!(batch["disclosure"]["remaining_evidence_bytes"], Value::Null);
}
