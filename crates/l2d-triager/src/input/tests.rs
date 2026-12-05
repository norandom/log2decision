//! Tests of the report input: policy membership, unsupported reservations, retained
//! decisions and source joins, input bounds, and the walkthrough.

use super::*;
use serde_json::{Value, json};
use std::io::Write;

fn budget() -> MemoryBudget {
    MemoryBudget::observe_with(&l2d_core::MemorySettings::default(), || Ok(4_u64 << 30)).unwrap()
}

fn report() -> Value {
    let source_path = "/cases/auth.csv";
    let text = "authentication challenge rejected";
    json!({
        "format": 1,
        "query_source": {
            "path": source_path, "content_sha256": "0".repeat(64),
            "archive_entries": null, "interpretation": {"kind":"file_rows_v1","sha256":"1".repeat(64)}
        },
        "policy": {
            "version":"test-v1", "selection_provenance":"synthetic test", "low":0.2,"high":0.8,
            "corroboration":1,"reach":{"radius":0.2,"top_k":2,"minimum_labelled_support":1,"expected_profile":"expected"},
            "require_calibration":false,"review_budget":4,"unknown_slots":1,"audit_slots":1,"audit_seed":5
        },
        "eligibility": l2d_decide::policy::ELIGIBILITY, "allocation_rule": l2d_decide::policy::ALLOCATION,
        "scorer_revision":"scorer-v1", "evidence_revision":"history-v1", "actual_profile":"incompatible",
        "calibration":"Missing",
        "qualification": "Exploratory; qualification incomplete. Policy mechanics and local support do not establish deployment quality.",
        "decisions": [{
            "input":{"id":l2d_store::log_id(source_path, text),"text":text,"group":"/auth/login"},
            "score":{"kind":"mark-set","revision":"scorer-v1","comparison_class_assumed":true,"diagnostic_ratio":0.75,"actionable_ratio":null},
            "vector": null,"queue":"Review","reason":"Unsupported",
            "explanation":"incompatible exploration profile; actionable ratio withheld", "allocation":"UnknownConflict"
        }],
        "unknown":{"configured":1,"selected":1,"unused":0}, "general":{"configured":2,"selected":0,"unused":2},
        "audit":{"configured":1,"selected":0,"unused":1},"deferred":0
    })
}

#[test]
fn default_and_explicit_policy_keep_score_coverage_and_units_distinct() {
    let bytes = serde_json::to_vec(&report()).unwrap();
    let path = tempfile::NamedTempFile::new().unwrap();
    path.as_file().write_all(&bytes).unwrap();
    let budget = budget();
    let before = budget.usage().report().counted_peak_bytes;
    let plain = load_report(path.path(), &budget).unwrap();
    assert!(budget.usage().report().counted_peak_bytes >= before + 32 * bytes.len() as u64);
    let row = &plain.records[0];
    assert_eq!(plain.source_revision, content_sha256(&bytes));
    assert!(!plain.occurrences_known);
    assert!(row.occurrences.is_empty());
    assert_eq!(row.score, 0.75);
    assert_eq!(row.recommendation, Recommendation::Unknown);
    assert!(row.reason.contains("Actionable ratio withheld"));
    assert!(row.reason.contains("Endpoint group: /auth/login"));
    assert!(plain.provenance.contains("history-v1"));
    let venn =
        load_report_with_membership(path.path(), &budget, PolicyMembership::InvestigateOrReview)
            .unwrap();
    assert_eq!(venn.records[0].recommendation, Recommendation::In);
    assert!(venn.title.contains("Venn Investigate or Review"));
    assert_eq!(venn.source_revision, plain.source_revision);
}

/// Parent task 2.23: a report allocated with a separate unsupported reservation.
#[test]
fn a_report_with_a_separate_unsupported_reservation_projects_the_same_records() {
    let mut value = report();
    value["policy"]["unsupported_slots"] = json!(1);
    value["allocation_rule"] = json!(l2d_decide::policy::ALLOCATION_SEPARATE_UNSUPPORTED);
    value["decisions"][0]["allocation"] = json!("Unsupported");
    value["unsupported"] = json!({"configured":1,"selected":1,"unused":0});
    value["unknown"] = json!({"configured":1,"selected":0,"unused":1});
    value["general"] = json!({"configured":1,"selected":0,"unused":1});
    let shared = project(
        &serde_json::to_vec(&report()).unwrap(),
        PolicyMembership::InvestigateOrReview,
    )
    .unwrap();
    let separate = project(
        &serde_json::to_vec(&value).unwrap(),
        PolicyMembership::InvestigateOrReview,
    )
    .unwrap();
    assert_eq!(separate.records.len(), 1);
    assert_eq!(separate.records[0].id, shared.records[0].id);
    assert_eq!(separate.records[0].score, shared.records[0].score);
    assert_eq!(separate.records[0].recommendation, Recommendation::In);
    // The rule and the stated capacity must agree.
    value["allocation_rule"] = json!(l2d_decide::policy::ALLOCATION);
    assert!(
        project(
            &serde_json::to_vec(&value).unwrap(),
            PolicyMembership::InvestigateOrReview
        )
        .is_err()
    );
}

#[test]
fn validates_retained_decisions_and_source_join_before_projection() {
    let bad = [
        ("/decisions/0/queue", json!("LowPriority")),
        ("/decisions/0/score/revision", json!("changed")),
        ("/decisions/0/input/text", json!("different original")),
        ("/query_source/content_sha256", json!("unbound")),
        ("/audit/selected", json!(2)),
    ];
    for (pointer, change) in bad {
        let mut value = report();
        *value.pointer_mut(pointer).unwrap() = change;
        assert!(
            project(
                &serde_json::to_vec(&value).unwrap(),
                PolicyMembership::InvestigateOrReview
            )
            .is_err(),
            "{pointer}"
        );
    }
    let mut legacy = report();
    legacy.as_object_mut().unwrap().remove("query_source");
    let dataset = project(
        &serde_json::to_vec(&legacy).unwrap(),
        PolicyMembership::NoRecommendations,
    )
    .unwrap();
    assert!(dataset.provenance.contains("Report-local IDs"));
}

#[test]
fn refuses_input_size_or_working_set_before_json_decoding() {
    let path = tempfile::NamedTempFile::new().unwrap();
    path.as_file().set_len(MAX_REPORT_BYTES + 1).unwrap();
    assert!(
        load_report(path.path(), &budget())
            .err()
            .unwrap()
            .to_string()
            .contains("maximum")
    );
    path.as_file().set_len(16).unwrap();
    let mut limited = budget();
    limited.hold(limited.usable_bytes() - 1024);
    assert!(matches!(
        load_report(path.path(), &limited),
        Err(L2dError::Refused { .. })
    ));
}

#[test]
fn walkthrough_retains_real_event_times_and_an_explained_abstention() {
    let set = demo();
    assert!(set.occurrences_known);
    assert_eq!(set.records.len(), 12);
    assert_eq!(
        set.records
            .iter()
            .map(|r| r.occurrences.len())
            .sum::<usize>(),
        20
    );
    assert_eq!(set.records[2].id, "R03");
    assert_eq!(
        set.records[2].occurrences[1].time.as_deref(),
        Some("2026-11-18T08:46:00Z")
    );
    assert_eq!(set.records[7].recommendation, Recommendation::Unknown);
    assert!(set.records[7].reason.contains("abstained"));
    assert!(set.records[8].reason.contains("Outside"));
}
