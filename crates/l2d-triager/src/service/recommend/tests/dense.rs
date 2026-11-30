//! A saved policy report in its densest form, for the test of the read's charge.

use serde_json::{Value, json};

/// A saved report of `decisions` decisions in its densest form: no white space
/// and the shortest texts, so that what it parses to is as large against its
/// bytes as a valid report gets.
pub(super) fn dense_report(decisions: usize) -> Vec<u8> {
    let rows: Vec<Value> = (0..decisions)
        .map(|index| {
            json!({
                "input": {"id": format!("{index:08x}"), "text": "a", "group": null},
                "score": {"kind": "mark-set", "revision": "r",
                          "comparison_class_assumed": true,
                          "diagnostic_ratio": 0.5, "actionable_ratio": null},
                "vector": null, "queue": "Review", "reason": "Unsupported",
                "explanation": "incompatible exploration profile; actionable ratio withheld",
                "allocation": match index { 0 => json!("UnknownConflict"),
                                            1 | 2 => json!("General"), _ => Value::Null },
            })
        })
        .collect();
    serde_json::to_vec(&json!({
        "format": 1,
        "policy": {
            "version": "v", "selection_provenance": "p", "low": 0.2, "high": 0.8,
            "corroboration": 1,
            "reach": {"radius": 0.2, "top_k": 2, "minimum_labelled_support": 1,
                      "expected_profile": "expected"},
            "require_calibration": false, "review_budget": 4, "unknown_slots": 1,
            "audit_slots": 1, "audit_seed": 5
        },
        "eligibility": l2d_decide::policy::ELIGIBILITY,
        "allocation_rule": l2d_decide::policy::ALLOCATION,
        "scorer_revision": "r", "evidence_revision": "h", "actual_profile": "other",
        "calibration": "Missing",
        "qualification": "Exploratory; qualification incomplete. Policy mechanics and local support do not establish deployment quality.",
        "decisions": rows,
        "unknown": {"configured": 1, "selected": 1, "unused": 0},
        "general": {"configured": 2, "selected": 2, "unused": 0},
        "audit": {"configured": 1, "selected": 0, "unused": 1},
        "deferred": decisions - 3
    }))
    .unwrap()
}
