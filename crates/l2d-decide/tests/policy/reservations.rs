//! Reservations of review slots: deferred records are kept and empty pools take no
//! capacity, and a separate unsupported reservation (task 2.23) saves, reloads and
//! refuses the other allocation rule.

use super::*;

#[test]
fn reservations_keep_deferred_records_and_empty_pools_do_not_steal_capacity() {
    let f = fixture();
    let mut b = budget();
    let history = MarkHistory::from_store(&f.store, &f.bad, Some(&f.good), &mut b).unwrap();
    let mut p = policy();
    p.low = 0.99;
    p.high = 1.0;
    p.reach.radius = 0.15;
    let mut rows = inputs();
    for i in 3..12 {
        let mut r = rows[1].clone();
        r.id = format!("{i:02}");
        rows.push(r);
    }
    let out = triage_policy(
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
    assert_eq!(out.decisions.len(), 12);
    assert_eq!(out.audit.selected, 1);
    assert!(
        out.decisions
            .iter()
            .any(|r| r.allocation == Some(Allocation::LowPriorityAudit))
    );
    assert_eq!(
        out.deferred,
        12 - out.unknown.selected - out.general.selected - out.audit.selected
    );
    assert_eq!(
        out.unknown.configured + out.general.configured + out.audit.configured,
        p.review_budget
    );
    let only_good = vec![rows[1].clone()];
    let out = triage_policy(
        &only_good,
        &f.store,
        &history,
        &f.scorer,
        None,
        &p,
        &mut CharacterTrigram,
        &mut b,
    )
    .unwrap();
    assert_eq!(out.unknown.unused, 1);
    assert_eq!(out.general.unused, 2);
    assert_eq!(out.audit.selected, 1);
    let duplicate = vec![rows[0].clone(), rows[0].clone()];
    let held = b.held_bytes();
    assert!(
        triage_policy(
            &duplicate,
            &f.store,
            &history,
            &f.scorer,
            None,
            &p,
            &mut CharacterTrigram,
            &mut b
        )
        .is_err()
    );
    assert_eq!(b.held_bytes(), held);
    p.review_budget = 1;
    assert!(p.validate().is_err());
}

/// Task 2.23: a stated unsupported capacity selects the second allocation revision.
#[test]
fn separate_unsupported_reservation_saves_reloads_and_refuses_the_other_rule() {
    use l2d_decide::policy::{ALLOCATION, ALLOCATION_SEPARATE_UNSUPPORTED};
    let f = fixture();
    let mut b = budget();
    let history = MarkHistory::from_store(&f.store, &f.bad, Some(&f.good), &mut b).unwrap();
    let mut p = policy();
    p.reach.radius = 0.15;
    p.low = 0.49;
    p.high = 0.51;
    p.unsupported_slots = Some(1);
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
    assert_eq!(report.allocation_rule, ALLOCATION_SEPARATE_UNSUPPORTED);
    assert_eq!(report.decisions[2].reason, Reason::Unsupported);
    assert_eq!(
        report.decisions[2].allocation,
        Some(Allocation::Unsupported)
    );
    let counts = report.unsupported.as_ref().unwrap();
    assert_eq!(
        (counts.configured, counts.selected, counts.unused),
        (1, 1, 0)
    );
    assert_eq!(report.general.configured, 1);
    let selected = report
        .decisions
        .iter()
        .filter(|r| r.allocation.is_some())
        .count();
    assert_eq!(report.deferred, report.decisions.len() - selected);

    let path = f.paths.root.join("policy-separate.json");
    report.save(&path, &b).unwrap();
    let load = |p: &TriagePolicy, b: &mut MemoryBudget| {
        PolicyReport::load(
            &path,
            1_000_000,
            p,
            f.scorer.revision(),
            CharacterTrigram.profile(),
            history.metadata_revision(),
            b,
        )
    };
    let loaded = load(&p, &mut b).unwrap();
    let saved = serde_json::to_value(&report).unwrap();
    assert_eq!(saved, serde_json::to_value(&loaded).unwrap());
    let mut shared = p.clone();
    shared.unsupported_slots = None;
    assert!(load(&shared, &mut b).is_err());

    let tampered = |edit: &dyn Fn(&mut serde_json::Value)| {
        let mut value = saved.clone();
        edit(&mut value);
        serde_json::from_value::<PolicyReport>(value)
            .unwrap()
            .validate_saved()
    };
    tampered(&|_| {}).unwrap();
    assert!(tampered(&|v| v["allocation_rule"] = ALLOCATION.into()).is_err());
    assert!(
        tampered(&|v| {
            v.as_object_mut().unwrap().remove("unsupported");
        })
        .is_err()
    );
    assert!(tampered(&|v| v["decisions"][2]["allocation"] = "UnknownConflict".into()).is_err());

    // The shared reservation keeps its rule and its saved form.
    let old = triage_policy(
        &rows,
        &f.store,
        &history,
        &f.scorer,
        None,
        &shared,
        &mut CharacterTrigram,
        &mut b,
    )
    .unwrap();
    assert_eq!(old.allocation_rule, ALLOCATION);
    assert_eq!(
        old.decisions[2].allocation,
        Some(Allocation::UnknownConflict)
    );
    let value = serde_json::to_value(&old).unwrap();
    assert!(value.get("unsupported").is_none());
    assert!(value["policy"].get("unsupported_slots").is_none());
    let mut wrong = value.clone();
    wrong["allocation_rule"] = ALLOCATION_SEPARATE_UNSUPPORTED.into();
    assert!(
        serde_json::from_value::<PolicyReport>(wrong)
            .unwrap()
            .validate_saved()
            .is_err()
    );
}
