//! Memory: the limits cover queues, saving, reloading and replay, also with the
//! separate unsupported reservation (with `memory_limits`, which only these use), and a
//! batch keeps its returned evidence and reuses retrieval scratch.

use super::*;

#[test]
fn memory_limits_cover_queues_persistence_reload_and_replay() {
    memory_limits(None);
}

#[test]
fn memory_limits_also_cover_the_separate_unsupported_reservation() {
    memory_limits(Some(1));
}

fn memory_limits(unsupported_slots: Option<usize>) {
    let f = fixture();
    let mut b = budget();
    let history = MarkHistory::from_store(&f.store, &f.bad, Some(&f.good), &mut b).unwrap();
    let mut p = policy();
    p.unsupported_slots = unsupported_slots;
    let out = triage_policy(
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
    let path = f.paths.root.join("memory-policy.json");
    out.save(&path, &b).unwrap();
    let mut small = budget();
    small.hold(small.usable_bytes() - 1);
    let held = small.held_bytes();
    assert!(
        triage_policy(
            &inputs(),
            &f.store,
            &history,
            &f.scorer,
            None,
            &p,
            &mut CharacterTrigram,
            &mut small
        )
        .is_err()
    );
    assert!(
        out.save(&f.paths.root.join("refused-policy.json"), &small)
            .is_err()
    );
    assert!(!f.paths.root.join("refused-policy.json").exists());
    assert!(
        PolicyReport::load(
            &path,
            1_000_000,
            &p,
            f.scorer.revision(),
            CharacterTrigram.profile(),
            history.metadata_revision(),
            &mut small
        )
        .is_err()
    );
    assert!(out.require_same_decisions(&out, &small).is_err());
    assert_eq!(small.held_bytes(), held);
}

#[test]
fn a_batch_keeps_the_returned_evidence_and_reuses_retrieval_scratch() {
    let f = fixture();
    let mut b = MemoryBudget::observe_with(
        &MemorySettings {
            memory_limit_bytes: Some(128 * 1024 * 1024),
            ..MemorySettings::default()
        },
        || Ok(8 * 1024 * 1024 * 1024),
    )
    .unwrap();
    let history = MarkHistory::from_store(&f.store, &f.bad, Some(&f.good), &mut b).unwrap();
    let rows: Vec<_> = (0..12)
        .map(|i| PolicyInput {
            id: format!("original-{i}"),
            ..inputs()[i % 3].clone()
        })
        .collect();
    let held = b.held_bytes();
    let report = triage_policy(
        &rows,
        &f.store,
        &history,
        &f.scorer,
        None,
        &policy(),
        &mut CharacterTrigram,
        &mut b,
    )
    .unwrap();
    let retained = b.held_bytes() - held;
    println!("12 query outputs retained {retained} bytes with a 128 MiB limit");
    assert_eq!(report.decisions.len(), rows.len());
    assert!(retained > 0 && retained < 8 * 1024 * 1024);
    drop(report);
    b.hold(held);
    let evidence = close_enough(
        &history,
        &rows[0].text,
        rows[0].group.as_deref(),
        &f.scorer,
        None,
        &settings(),
        &mut CharacterTrigram,
        &mut b,
    )
    .unwrap();
    assert!(!evidence.neighbours.is_empty());
    assert!(b.held_bytes() > held && b.held_bytes() - held < 1024 * 1024);
    drop(evidence);
    b.hold(b.usable_bytes() - 1);
    let constrained = b.held_bytes();
    assert!(
        close_enough(
            &history,
            &rows[0].text,
            None,
            &f.scorer,
            None,
            &settings(),
            &mut CharacterTrigram,
            &mut b
        )
        .is_err()
    );
    assert_eq!(b.held_bytes(), constrained);
}
