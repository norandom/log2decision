//! The issued-batch protocol on an explicit scope: partial and later submissions are
//! taken, duplicate and foreign ones refused.

use super::*;

/// Requirements 2.2, 3.2, 4.4 and 6.2: the issued-batch protocol on an explicit
/// public fixture with the test as its model client: bounded batches under the
/// evidence allowance, a partial submission, a later revision, and duplicate, foreign,
/// stale and mismatching submissions refused whole.
#[test]
fn issued_batches_take_partial_and_later_submissions_and_refuse_duplicate_and_foreign_ones() {
    let entries = auth_entries();
    let universe = oracle(&entries, ".log");
    let options = HostOptions {
        profile: DisclosureProfile::PublicDevelopment,
        evidence_allowance_bytes: 64 * 1024,
        ..HostOptions::default()
    };
    let host = Host::new(&entries, options);
    let snapshot = host.open("public-fixture")["snapshot"]
        .as_str()
        .unwrap()
        .to_string();
    let a = host.select_filter(&snapshot, "literal", "user=");
    let b = host.select_filter(&snapshot, "literal", "login ok");
    let d = host.ok(
        "triager_compose",
        json!({"v": 1, "mode": "view", "snapshot": snapshot,
               "sets": {"a": a["set"], "b": b["set"]}, "expr": {"difference": ["a", "b"]}}),
    );
    let d_view = d["view"].as_str().unwrap().to_string();
    let d_ids = record_ids(&host, &d_view);
    let d_members = d_ids.len() as u64;
    assert!(d_members >= 20, "{d_members}");
    let text_of = |id: &str| -> &str {
        &universe
            .iter()
            .find(|original| original.id() == id)
            .unwrap()
            .text
    };

    // A batch: the next members of D by record ID, with their excerpts, counted
    // against the allowance.
    let before = host.activity(&snapshot);
    let g1 = issued(
        &host,
        &d_view,
        json!({"action": "issue", "limit": 8, "projection": ["excerpt"]}),
    );
    let g1_ids = batch_ids(&g1);
    assert_eq!(g1_ids, d_ids[..8]);
    assert_eq!(g1["revision"], 1);
    assert_eq!(g1["issued"]["not_issued"], d_members - 8);
    let mut disclosed = 0;
    for record in g1["records"].as_array().unwrap() {
        let text = text_of(record["id"].as_str().unwrap());
        assert_eq!(record["excerpt"], text);
        disclosed += text.len() as u64;
    }
    assert_eq!(g1["disclosure"]["excerpt_bytes"], disclosed);
    assert_eq!(g1["disclosure"]["source_class"], "public_fixture");
    assert_eq!(
        g1["disclosure"]["remaining_evidence_bytes"],
        64 * 1024 - disclosed
    );
    assert_eq!(g1["cost"]["archive_scans"], 1);
    let after = host.activity(&snapshot);
    assert_eq!(after["genai_rows_issued"], 8);
    assert_eq!(after["rows_scored"], before["rows_scored"]);
    let g1_handle = g1["batch"].as_str().unwrap().to_string();

    let submit = |batch: &str, revision: u64, model: &str, items: Value| {
        json!({"action": "submit", "batch": batch, "expected_revision": revision,
               "model": model, "prompt_revision": "p1", "items": items})
    };
    let item = |id: &str, outcome: &str| {
        json!({"id": id, "outcome": outcome,
                                                 "reason": format!("{outcome} by the test model")})
    };

    // Refused whole, before anything is taken: an ID twice, an ID of another batch,
    // an ID outside D, an outcome that is none, a revision that is not the batch's.
    let (code, _) = issued_err(
        &host,
        &d_view,
        submit(
            &g1_handle,
            1,
            "dev/model@1",
            json!([item(&g1_ids[0], "recommend"), item(&g1_ids[0], "pass")]),
        ),
    );
    assert_eq!(code, "duplicate_item");
    let (code, message) = issued_err(
        &host,
        &d_view,
        submit(
            &g1_handle,
            1,
            "dev/model@1",
            json!([item(&g1_ids[0], "recommend"), item(&d_ids[9], "recommend")]),
        ),
    );
    assert_eq!(code, "foreign_item", "{message}");
    assert!(message.contains(&d_ids[9]), "{message}");
    let outside_d = universe
        .iter()
        .find(|original| !d_ids.contains(&original.id()))
        .unwrap();
    let (code, _) = issued_err(
        &host,
        &d_view,
        submit(
            &g1_handle,
            1,
            "dev/model@1",
            json!([item(&outside_d.id(), "recommend")]),
        ),
    );
    assert_eq!(code, "foreign_item");
    let (code, _) = issued_err(
        &host,
        &d_view,
        submit(
            &g1_handle,
            1,
            "dev/model@1",
            json!([item(&g1_ids[0], "maybe")]),
        ),
    );
    assert_eq!(code, "invalid_arguments");
    let (code, _) = issued_err(
        &host,
        &d_view,
        submit(
            &g1_handle,
            2,
            "dev/model@1",
            json!([item(&g1_ids[0], "recommend")]),
        ),
    );
    assert_eq!(code, "stale_revision");
    // A submission fills coverage only in the scope its batch was issued for.
    let (code, _) = issued_err(
        &host,
        a["set"].as_str().unwrap(),
        submit(
            &g1_handle,
            1,
            "dev/model@1",
            json!([item(&g1_ids[0], "recommend")]),
        ),
    );
    assert_eq!(code, "run_mismatch");
    assert_eq!(host.activity(&snapshot)["genai_rows_submitted"], 0);
    let (code, _) = issued_err(&host, &d_view, json!({"action": "collect"}));
    assert_eq!(code, "refused", "nothing was submitted yet");

    // A partial submission: five of eight judged, three omitted.
    let partial = submit(
        &g1_handle,
        1,
        "dev/model@1",
        json!([
            item(&g1_ids[0], "recommend"),
            item(&g1_ids[1], "recommend"),
            item(&g1_ids[2], "pass"),
            item(&g1_ids[3], "abstain"),
            item(&g1_ids[4], "recommend")
        ]),
    );
    let c1 = issued(&host, &d_view, partial.clone());
    let c1_set = c1["set"].as_str().unwrap().to_string();
    assert_eq!(count(&c1, "counts", "parent"), d_members);
    assert_eq!(count(&c1, "counts", "in"), 3);
    assert_eq!(count(&c1, "counts", "out"), 1);
    assert_eq!(count(&c1, "counts", "unknown"), d_members - 4);
    assert_eq!(c1["coverage"]["reasons"][0]["reason"], "abstained");
    assert_eq!(c1["coverage"]["reasons"][0]["distinct_originals"], 1);
    assert_eq!(c1["run_coverage"]["omitted"], 3);
    assert_eq!(c1["run_coverage"]["not_issued"], d_members - 8);
    assert_eq!(c1["producer"]["model"]["name"], "dev/model@1");
    assert_eq!(c1["producer"]["model"]["identity"], "caller_reported");
    assert_eq!(c1["producer"]["prompt_revision"], "p1");
    assert_eq!(c1["accepted"]["batch_revision"], 2);
    assert_eq!(host.activity(&snapshot)["genai_rows_submitted"], 5);
    assert_eq!(
        record_ids(&host, &c1_set),
        [g1_ids[0].clone(), g1_ids[1].clone(), g1_ids[4].clone()]
    );
    // The same payload again is a retry: the same selection, nothing taken twice.
    let retry = issued(&host, &d_view, partial);
    assert_eq!(retry["set"], c1_set.as_str());
    assert_eq!(host.activity(&snapshot)["genai_rows_submitted"], 5);
    // Another model for the same run is refused.
    let (code, _) = issued_err(
        &host,
        &d_view,
        submit(
            &g1_handle,
            2,
            "other/model@2",
            json!([item(&g1_ids[5], "pass")]),
        ),
    );
    assert_eq!(code, "run_mismatch");

    // A later revision judges what was omitted, and judges one record differently:
    // that record is not evaluated from then on.
    let c2 = issued(
        &host,
        &d_view,
        submit(
            &g1_handle,
            2,
            "dev/model@1",
            json!([
                item(&g1_ids[5], "recommend"),
                item(&g1_ids[6], "pass"),
                item(&g1_ids[7], "pass"),
                item(&g1_ids[1], "pass")
            ]),
        ),
    );
    let c2_set = c2["set"].as_str().unwrap().to_string();
    assert_ne!(c2_set, c1_set);
    assert_eq!(count(&c2, "counts", "in"), 3);
    assert_eq!(count(&c2, "counts", "out"), 3);
    assert_eq!(c2["run_coverage"]["conflicting"], 1);
    assert_eq!(c2["run_coverage"]["omitted"], 0);
    assert_eq!(
        record_ids(&host, &c2_set),
        [g1_ids[0].clone(), g1_ids[4].clone(), g1_ids[5].clone()]
    );
    // The earlier revision is unchanged.
    assert_eq!(
        record_ids(&host, &c1_set),
        [g1_ids[0].clone(), g1_ids[1].clone(), g1_ids[4].clone()]
    );
    let explain = |set: &str, id: &str| {
        host.ok(
            "triager_inspect",
            json!({"v": 1, "handle": d_view, "view": "evidence", "record": id,
                   "sets": {"c": set}}),
        )["explanation"][1]
            .clone()
    };
    let conflicting = explain(&c2_set, &g1_ids[1]);
    assert_eq!(conflicting["state"], "not_evaluated");
    assert_eq!(
        conflicting["recommendation"]["outcome"],
        "conflicting_submissions"
    );
    assert_eq!(
        conflicting["recommendation"]["judgments"]
            .as_array()
            .unwrap()
            .len(),
        2
    );
    let earlier = explain(&c1_set, &g1_ids[1]);
    assert_eq!(earlier["state"], "in");
    assert_eq!(earlier["recommendation"]["outcome"], "recommend");
    assert_eq!(
        earlier["recommendation"]["judgments"][0]["reason"],
        "recommend by the test model"
    );
    // A suggestion is not a review, and says so (requirement 3.2).
    assert!(
        earlier["recommendation"]["kind"]
            .as_str()
            .unwrap()
            .contains("not a reviewed outcome")
    );
    assert_eq!(explain(&c1_set, &g1_ids[3])["reason"], "abstained");
    assert_eq!(
        explain(&c1_set, &g1_ids[6])["recommendation"]["outcome"],
        "omitted"
    );
    assert_eq!(
        explain(&c1_set, &d_ids[12])["recommendation"]["outcome"],
        "not_issued"
    );

    // The next batch goes on after the first; the run is collected into one set.
    let g2 = issued(
        &host,
        &d_view,
        json!({"action": "issue", "limit": 6, "projection": ["excerpt"]}),
    );
    let g2_ids = batch_ids(&g2);
    assert_eq!(g2_ids, d_ids[8..14]);
    assert_ne!(g2["batch"], g1["batch"]);
    let c3 = issued(
        &host,
        &d_view,
        submit(
            g2["batch"].as_str().unwrap(),
            1,
            "dev/model@1",
            json!([item(&g2_ids[0], "recommend"), item(&g2_ids[1], "pass")]),
        ),
    );
    let collected = issued(&host, &d_view, json!({"action": "collect"}));
    assert_eq!(
        collected["set"], c3["set"],
        "collecting adds nothing to the last submission"
    );
    assert_eq!(count(&collected, "counts", "in"), 4);
    assert_eq!(count(&collected, "counts", "out"), 4);
    assert_eq!(collected["run_coverage"]["issued"], 14);
    assert_eq!(collected["run_coverage"]["not_issued"], d_members - 14);
    assert_eq!(collected["producer"]["batches"], 2);
    assert_eq!(collected["producer"]["submissions"], 3);
    let reference = collected["producer"]["submissions_ref"].as_str().unwrap();
    let bound = issued(
        &host,
        &d_view,
        json!({"action": "collect", "submissions_ref": reference}),
    );
    assert_eq!(bound["set"], collected["set"]);
    let (code, _) = issued_err(
        &host,
        &d_view,
        json!({"action": "collect",
               "submissions_ref": c1["producer"]["submissions_ref"]}),
    );
    assert_eq!(code, "stale_revision");
    // C in the set algebra: what the model did not judge stays unknown in D ∩ C.
    let reduced = host.ok(
        "triager_compose",
        json!({"v": 1, "mode": "view", "snapshot": snapshot, "scope": d_view,
               "sets": {"c": collected["set"]}, "expr": "c"}),
    );
    assert_eq!(count(&reduced, "counts", "in"), 4);
    assert_eq!(count(&reduced, "counts", "unknown"), d_members - 8);

    // Bounds of the protocol.
    let (code, _) = issued_err(&host, &snapshot, json!({"action": "issue"}));
    assert_eq!(
        code, "invalid_arguments",
        "a whole snapshot is no candidate scope"
    );
    let (code, _) = issued_err(
        &host,
        &d_view,
        json!({"action": "issue", "run": "other", "limit": 101}),
    );
    assert_eq!(code, "invalid_arguments");
    let (code, _) = issued_err(&host, &d_view, json!({"action": "collect", "run": "none"}));
    assert_eq!(code, "unknown_run");
    let (code, message) = host.err(
        "triager_select",
        json!({"v": 1, "scope": d_view, "producer": {"kind": "recommend", "method": "local_model"}}),
    );
    assert_eq!(code, "unsupported_operation", "{message}");
    // A run without excerpts discloses nothing and reads no source.
    let scans = host.activity(&snapshot)["archive_scans"].clone();
    let ids_only = issued(
        &host,
        &d_view,
        json!({"action": "issue", "run": "ids", "limit": 100}),
    );
    assert_eq!(batch_ids(&ids_only), d_ids);
    assert_eq!(ids_only["disclosure"]["excerpt_bytes"], 0);
    assert_eq!(host.activity(&snapshot)["archive_scans"], scans);
    let (code, _) = issued_err(&host, &d_view, json!({"action": "issue", "run": "ids"}));
    assert_eq!(code, "run_exhausted");
}
