//! Routing and the evidence behind it: a fitted mark score with bad vector evidence
//! goes to investigate, every routing branch is explained by retrieved evidence, and an
//! immutable input history routes without a store and refuses the wrong source.

use super::*;

#[test]
fn fitted_mark_score_with_bad_vector_evidence_routes_to_investigate() {
    let f = fixture();
    let mut b = budget();
    let history = MarkHistory::from_store(&f.store, &f.bad, Some(&f.good), &mut b).unwrap();
    let near = close_enough(
        &history,
        "GET /endpoint value=BAD attack item=new",
        Some("endpoint0"),
        &f.scorer,
        None,
        &settings(),
        &mut CharacterTrigram,
        &mut b,
    )
    .unwrap();
    assert!(near.close_enough);
    assert!(near.bad.count >= 2);
    let rows = [PolicyInput {
        id: "new".into(),
        text: "GET /endpoint value=BAD attack item=new".into(),
        group: Some("endpoint0".into()),
    }];
    let out = triage_policy(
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
    assert_eq!(
        (out.decisions[0].queue, out.decisions[0].reason),
        (Queue::Investigate, Reason::HighCorroborated)
    );
}

#[test]
fn routing_branches_are_explained_by_real_retrieved_evidence() {
    let f = fixture();
    let mut b = budget();
    let history = MarkHistory::from_store(&f.store, &f.bad, Some(&f.good), &mut b).unwrap();
    let cases = [
        (0.0, 0.01, false, 0.15, Reason::HighCorroborated),
        (0.99, 1.0, false, 0.15, Reason::Disagreement),
        (0.0, 1.0, false, 0.15, Reason::Uncertain),
        (0.0, 0.01, true, 0.15, Reason::Uncertain),
        (0.0, 0.01, false, 2.0, Reason::Disagreement),
    ];
    for (low, high, require_calibration, radius, want) in cases {
        let mut p = policy();
        p.low = low;
        p.high = high;
        p.require_calibration = require_calibration;
        p.reach.radius = radius;
        let out = triage_policy(
            &inputs()[..1],
            &f.store,
            &history,
            &f.scorer,
            None,
            &p,
            &mut CharacterTrigram,
            &mut b,
        )
        .unwrap();
        assert_eq!(out.decisions[0].reason, want);
        assert!(!out.decisions[0].explanation.is_empty());
    }
}

#[test]
fn immutable_input_history_routes_without_a_store_and_rejects_wrong_source_adapter() {
    use l2d_core::{InputAdapter, LinesAdapter};
    use l2d_decide::policy::PolicySource;
    let f = fixture();
    let mut b = budget();
    let file = f.paths.root.join("input.txt");
    let text = (0..16)
        .map(|i| {
            format!(
                "GET /endpoint value={} item={i}\n",
                if i < 8 { "BAD attack" } else { "GOOD benign" }
            )
        })
        .collect::<String>();
    std::fs::write(&file, text).unwrap();
    let (logs, summary, _) = LinesAdapter.read_with(&file, &mut b).unwrap();
    let bad = MarkSet::mark(
        "bad",
        Label::Bad,
        MarkQuery::Phrase {
            phrase: "BAD".into(),
        },
        &logs,
        &summary,
        &b,
    )
    .unwrap();
    let good = MarkSet::mark(
        "good",
        Label::Good,
        MarkQuery::Phrase {
            phrase: "GOOD".into(),
        },
        &logs,
        &summary,
        &b,
    )
    .unwrap();
    let scorer = fit_from_marks(
        &bad,
        Some(&good),
        RedactionInput::File {
            logs: &logs,
            summary: &summary,
        },
        &MarkFitSettings {
            baseline: BaselineSettings {
                buckets: 1024,
                ..Default::default()
            },
            group_key: None,
        },
        &mut b,
    )
    .unwrap()
    .scorer;
    let history = MarkHistory::from_input(&logs, &summary, &bad, Some(&good), &mut b).unwrap();
    let out = triage_policy(
        &inputs(),
        PolicySource::InputSnapshot,
        &history,
        &scorer,
        None,
        &policy(),
        &mut CharacterTrigram,
        &mut b,
    )
    .unwrap();
    assert_eq!(out.decisions[0].queue, Queue::Investigate);
    assert_eq!(out.evidence_revision, history.metadata_revision());
    assert!(
        triage_policy(
            &inputs(),
            &f.store,
            &history,
            &scorer,
            None,
            &policy(),
            &mut CharacterTrigram,
            &mut b
        )
        .is_err()
    );
    let store_history = MarkHistory::from_store(&f.store, &f.bad, Some(&f.good), &mut b).unwrap();
    assert!(
        triage_policy(
            &inputs(),
            PolicySource::InputSnapshot,
            &store_history,
            &f.scorer,
            None,
            &policy(),
            &mut CharacterTrigram,
            &mut b
        )
        .is_err()
    );
}
