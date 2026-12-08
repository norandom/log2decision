//! Saved reports: the actual workflow keeps both signals, saves, reloads and replays
//! every member, and a reload refuses decisions, evidence or an allocation that do not
//! agree.

use super::*;

#[test]
fn actual_workflow_preserves_both_signals_reloads_and_replays_all_members() {
    let f = fixture();
    let mut b = budget();
    let history = MarkHistory::from_store(&f.store, &f.bad, Some(&f.good), &mut b).unwrap();
    let mut p = policy();
    p.reach.radius = 0.15;
    p.low = 0.49;
    p.high = 0.51;
    let rows = inputs();
    let report = triage_policy(
        &rows,
        &f.store,
        &history,
        &f.scorer,
        None,
        &p,
        &mut CharacterTrigram,
        &mut b,
    )
    .unwrap();
    assert!(matches!(report.calibration, CalibrationEvidence::Missing));
    assert_eq!(report.decisions.len(), 3);
    let unsupported = &report.decisions[2];
    assert_eq!(unsupported.reason, Reason::Unsupported);
    assert!(unsupported.score.actionable_ratio.is_none());
    assert_eq!(
        unsupported.score.diagnostic_ratio,
        f.scorer.ratio(&rows[2].text)
    );
    for row in &report.decisions {
        let vector = row.vector.as_ref().unwrap();
        assert_eq!(row.score.revision, vector.scorer_revision);
        assert!(!row.explanation.is_empty());
        assert!(vector.calibrated.is_none());
    }
    let path = f.paths.root.join("policy.json");
    report.save(&path, &b).unwrap();
    println!("persisted policy fixture: {}", path.display());
    let loaded = PolicyReport::load(
        &path,
        1_000_000,
        &p,
        f.scorer.revision(),
        CharacterTrigram.profile(),
        history.metadata_revision(),
        &mut b,
    )
    .unwrap();
    assert_eq!(
        serde_json::to_value(&report).unwrap(),
        serde_json::to_value(&loaded).unwrap()
    );
    let mut reversed = rows;
    reversed.reverse();
    let replay = triage_policy(
        &reversed,
        &f.store,
        &history,
        &f.scorer,
        None,
        &p,
        &mut CharacterTrigram,
        &mut b,
    )
    .unwrap();
    report.require_same_decisions(&replay, &b).unwrap();
    reversed[0].text.push_str(" changed input");
    let changed_input = triage_policy(
        &reversed,
        &f.store,
        &history,
        &f.scorer,
        None,
        &p,
        &mut CharacterTrigram,
        &mut b,
    )
    .unwrap();
    assert!(report.require_same_decisions(&changed_input, &b).is_err());
    assert!(report.save(&path, &b).is_err());
    assert!(
        PolicyReport::load(
            &path,
            1,
            &p,
            f.scorer.revision(),
            CharacterTrigram.profile(),
            history.metadata_revision(),
            &mut b
        )
        .is_err()
    );
    assert!(
        PolicyReport::load(
            &path,
            1_000_000,
            &p,
            "changed",
            CharacterTrigram.profile(),
            history.metadata_revision(),
            &mut b
        )
        .is_err()
    );
    let mut changed = p.clone();
    changed.audit_seed += 1;
    assert!(
        PolicyReport::load(
            &path,
            1_000_000,
            &changed,
            f.scorer.revision(),
            CharacterTrigram.profile(),
            history.metadata_revision(),
            &mut b
        )
        .is_err()
    );
}

#[test]
fn reload_rejects_inconsistent_decisions_evidence_and_allocation() {
    use serde_json::json;
    let f = fixture();
    let mut b = budget();
    let history = MarkHistory::from_store(&f.store, &f.bad, Some(&f.good), &mut b).unwrap();
    let p = policy();
    let report = triage_policy(
        &inputs(),
        &f.store,
        &history,
        &f.scorer,
        None,
        &p,
        &mut CharacterTrigram,
        &mut b,
    )
    .unwrap();
    let path = f.paths.root.join("corrupt.json");
    let original = serde_json::to_value(&report).unwrap();
    let load = |revision: &str, budget: &mut MemoryBudget| {
        PolicyReport::load(
            &path,
            1_000_000,
            &p,
            f.scorer.revision(),
            CharacterTrigram.profile(),
            revision,
            budget,
        )
    };
    report.save(&path, &b).unwrap();
    assert!(load("stale-history", &mut b).is_err());
    let held = b.held_bytes();
    for (pointer, replacement) in [
        ("/deferred", json!(100)),
        ("/decisions/0/allocation", json!("LowPriorityAudit")),
        ("/decisions/0/score/revision", json!("other")),
        ("/decisions/0/score/actionable_ratio", json!(0.123)),
        ("/decisions/0/vector/evidence_revision", json!("stale")),
        ("/decisions/0/vector/bad/count", json!(333)),
        ("/decisions/0/reason", json!("LowCorroborated")),
        (
            "/decisions/0/input/id",
            original["decisions"][1]["input"]["id"].clone(),
        ),
    ] {
        let mut doc = original.clone();
        *doc.pointer_mut(pointer).unwrap() = replacement;
        std::fs::write(&path, serde_json::to_vec(&doc).unwrap()).unwrap();
        assert!(
            load(history.metadata_revision(), &mut b).is_err(),
            "accepted {pointer}"
        );
        assert_eq!(b.held_bytes(), held);
    }
}
