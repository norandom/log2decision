//! Findings 1 and 2 and the allowance: a batch cut by bytes is issued whole, a failed
//! or refused issue changes nothing, and a collected set reads the same after its run
//! issued another batch.

use super::*;

/// Finding 1: a batch that the response limit cuts is returned, whatever the offset it
/// starts at and however long the name of its run is; the run goes on exactly after
/// the last record the client was given, and the allowance and the counters count
/// what was returned and nothing else.
#[test]
fn a_batch_cut_by_bytes_is_issued_at_every_offset_and_run_name_length() {
    const ALLOWANCE: u64 = 100 * MIB;
    let entries = long_entries();
    let options = HostOptions {
        profile: DisclosureProfile::PublicDevelopment,
        evidence_allowance_bytes: ALLOWANCE,
        ..HostOptions::default()
    };
    let host = Host::new(&entries, options);
    let snapshot = host.open("public-fixture")["snapshot"]
        .as_str()
        .unwrap()
        .to_string();
    let b = host.select_filter(&snapshot, "literal", "login failed");
    let b_set = b["set"].as_str().unwrap();
    let ids = ids_of(&host, b_set);
    assert_eq!(ids.len(), 700);
    let (mut disclosed, mut rows, mut cut) = (0u64, 0u64, 0);
    for offset in 1..=40usize {
        let run = format!("{}{offset:02}", "n".repeat((offset * 13) % 62));
        let mut next = 0;
        for limit in [offset, 100, 3] {
            let batch = issued(
                &host,
                b_set,
                json!({"action": "issue", "run": run, "limit": limit, "projection": ["excerpt"]}),
            );
            let got = batch_ids(&batch);
            assert!(!got.is_empty() && got.len() <= limit, "{run} limit {limit}");
            assert_eq!(got, ids[next..next + got.len()], "{run} limit {limit}");
            if limit == 100 {
                assert_eq!(batch["clipping"]["rows_by_bytes"], true, "{run}");
                assert!(got.len() < 100);
                cut += 1;
            }
            next += got.len();
            assert_eq!(batch["issued"]["run_total"], next as u64, "{run}");
            let bytes: u64 = batch["records"]
                .as_array()
                .unwrap()
                .iter()
                .map(|record| record["excerpt"].as_str().unwrap().len() as u64)
                .sum();
            assert_eq!(batch["disclosure"]["excerpt_bytes"], bytes);
            disclosed += bytes;
            rows += got.len() as u64;
            assert_eq!(
                batch["disclosure"]["remaining_evidence_bytes"],
                ALLOWANCE - disclosed,
                "{run} limit {limit}"
            );
        }
    }
    assert_eq!(cut, 40);
    let activity = host.activity(&snapshot);
    assert_eq!(activity["genai_rows_issued"], rows);
    assert_eq!(activity["evidence_bytes_disclosed"], disclosed);
    assert_eq!(
        disclosure(&host, &snapshot)["remaining_evidence_bytes"],
        ALLOWANCE - disclosed
    );
}

/// Finding 1, the other half: an `issue` that fails changes nothing. The source is
/// replaced under the service, so the read for the excerpts fails; the allowance,
/// the counter, the run and what is collected from it are as before, and once the
/// source is back the run goes on after its first batch.
#[test]
fn a_failed_issue_leaves_the_allowance_the_counters_and_the_run_unchanged() {
    let entries = long_entries();
    let options = HostOptions {
        profile: DisclosureProfile::PublicDevelopment,
        evidence_allowance_bytes: MIB,
        ..HostOptions::default()
    };
    let host = Host::new(&entries, options);
    let archive = host.dir.path().join("public.zip");
    let snapshot = host.open("public-fixture")["snapshot"]
        .as_str()
        .unwrap()
        .to_string();
    let b = host.select_filter(&snapshot, "literal", "login failed");
    let b_set = b["set"].as_str().unwrap();
    let ids = ids_of(&host, b_set);
    let issue = json!({"action": "issue", "limit": 5, "projection": ["excerpt"]});
    let first = issued(&host, b_set, issue.clone());
    assert_eq!(batch_ids(&first), ids[..5]);
    let before = (disclosure(&host, &snapshot), host.activity(&snapshot));

    let original = std::fs::read(&archive).unwrap();
    write_archive(&archive, &auth_entries());
    for limit in [5, 100] {
        let mut failing = issue.clone();
        failing["limit"] = json!(limit);
        let (code, message) = host.err("triager_select", issued_args(b_set, failing));
        assert_eq!(code, "refused", "{message}");
    }
    let after = (disclosure(&host, &snapshot), host.activity(&snapshot));
    assert_eq!(after.0, before.0);
    for counter in ["genai_rows_issued", "evidence_bytes_disclosed"] {
        assert_eq!(after.1[counter], before.1[counter], "{counter}");
    }
    std::fs::write(&archive, original).unwrap();
    let second = issued(&host, b_set, issue);
    assert_eq!(batch_ids(&second), ids[5..10]);
    assert_eq!(second["issued"]["batch_index"], 1);
    let collected = issued(
        &host,
        b_set,
        json!({"action": "submit", "batch": second["batch"], "expected_revision": 1,
               "model": "dev/model@1", "prompt_revision": "p1",
               "items": [{"id": ids[5], "outcome": "pass"}]}),
    );
    assert_eq!(collected["run_coverage"]["issued"], 10);
    assert_eq!(collected["producer"]["batches"], 2);
}

/// Finding 2: what a collected set says of a record is bound to the batches it was
/// collected over. A later batch of the run changes neither the evidence under the
/// earlier handle nor the set a retry of the earlier submission returns.
#[test]
fn a_collected_set_reads_the_same_after_its_run_issued_another_batch() {
    let entries = auth_entries();
    let host = Host::new(&entries, HostOptions::default());
    let snapshot = host.open("private")["snapshot"]
        .as_str()
        .unwrap()
        .to_string();
    let b = host.select_filter(&snapshot, "literal", "user=");
    let b_set = b["set"].as_str().unwrap();
    let ids = ids_of(&host, b_set);
    let batch = issued(&host, b_set, json!({"action": "issue", "limit": 4}));
    let submit = json!({"action": "submit", "batch": batch["batch"], "expected_revision": 1,
                        "model": "dev/model@1", "prompt_revision": "p1",
                        "items": [{"id": ids[0], "outcome": "recommend", "reason": "first"}]});
    let c1 = issued(&host, b_set, submit.clone());
    let c1_set = c1["set"].as_str().unwrap();
    let evidence = |record: &str| {
        let mut read = host.ok(
            "triager_inspect",
            json!({"v": 1, "handle": b_set, "view": "evidence", "record": record,
                   "sets": {"c": c1_set}}),
        );
        // What the server did so far is no part of what the set says.
        read.as_object_mut().unwrap().remove("cost");
        read
    };
    let before: Vec<Value> = [0, 2, 6].iter().map(|at| evidence(&ids[*at])).collect();
    assert_eq!(
        before[1]["explanation"][1]["recommendation"]["outcome"],
        "omitted"
    );
    assert_eq!(
        before[2]["explanation"][1]["recommendation"]["outcome"],
        "not_issued"
    );
    let later = issued(&host, b_set, json!({"action": "issue", "limit": 4}));
    assert_eq!(batch_ids(&later), ids[4..8]);
    let after: Vec<Value> = [0, 2, 6].iter().map(|at| evidence(&ids[*at])).collect();
    assert_eq!(after, before, "the earlier set changed under its handle");
    // The same payload again, now that the run has more batches: the set it made.
    let retry = issued(&host, b_set, submit);
    assert_eq!(retry["set"], c1_set);
    assert_eq!(retry["revision"], c1["revision"]);
    assert_eq!(host.activity(&snapshot)["genai_rows_submitted"], 1);
    // What is collected now covers both batches and is another set.
    let now = issued(&host, b_set, json!({"action": "collect"}));
    assert_ne!(now["set"], c1_set);
    assert_eq!(now["run_coverage"]["issued"], 8);
    assert_eq!(c1["run_coverage"]["issued"], 4);
}

/// Review round 2: an `issue` that is refused because the evidence allowance does
/// not cover its first record changes nothing: the allowance, the counters and the
/// run are as before, and what is collected covers the first batch only.
#[test]
fn an_issue_the_allowance_refuses_leaves_everything_as_it_was() {
    let entries = long_entries();
    let options = HostOptions {
        profile: DisclosureProfile::PublicDevelopment,
        // The first three excerpts take 291 bytes; the fourth has 171.
        evidence_allowance_bytes: 300,
        ..HostOptions::default()
    };
    let host = Host::new(&entries, options);
    let snapshot = host.open("public-fixture")["snapshot"]
        .as_str()
        .unwrap()
        .to_string();
    let b = host.select_filter(&snapshot, "literal", "login failed");
    let b_set = b["set"].as_str().unwrap();
    let ids = ids_of(&host, b_set);
    let issue = |limit: u64| json!({"action": "issue", "limit": limit, "projection": ["excerpt"]});
    let first = issued(&host, b_set, issue(3));
    assert_eq!(batch_ids(&first), ids[..3]);
    assert_eq!(first["disclosure"]["excerpt_bytes"], 291);
    assert_eq!(first["disclosure"]["remaining_evidence_bytes"], 9);
    let before = (disclosure(&host, &snapshot), host.activity(&snapshot));
    assert_eq!(before.1["genai_rows_issued"], 3);
    for limit in [1, 5, 100] {
        let (code, message) = host.err("triager_select", issued_args(b_set, issue(limit)));
        assert_eq!(code, "disclosure_refused", "{message}");
        assert!(message.contains("9 bytes left"), "{message}");
    }
    let after = (disclosure(&host, &snapshot), host.activity(&snapshot));
    assert_eq!(after.0, before.0);
    for counter in ["genai_rows_issued", "evidence_bytes_disclosed"] {
        assert_eq!(after.1[counter], before.1[counter], "{counter}");
    }
    assert_eq!(after.0["remaining_evidence_bytes"], 9);
    // The run holds its first batch and nothing of the refused ones.
    let collected = issued(
        &host,
        b_set,
        json!({"action": "submit", "batch": first["batch"], "expected_revision": 1,
               "model": "dev/model@1", "prompt_revision": "p1",
               "items": [{"id": ids[0], "outcome": "recommend"}]}),
    );
    assert_eq!(collected["producer"]["batches"], 1);
    assert_eq!(collected["run_coverage"]["issued"], 3);
    assert_eq!(collected["run_coverage"]["omitted"], 2);
    assert_eq!(
        collected["run_coverage"]["not_issued"],
        ids.len() as u64 - 3
    );
    let evidence = host.ok(
        "triager_inspect",
        json!({"v": 1, "handle": b_set, "view": "evidence", "record": ids[3],
               "sets": {"c": collected["set"]}}),
    );
    assert_eq!(
        evidence["explanation"][1]["recommendation"]["outcome"],
        "not_issued"
    );
}
