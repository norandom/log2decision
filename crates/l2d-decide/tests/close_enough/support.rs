//! Grouping, de-selection and labelled support: the supported ratio is the saved
//! scorer's, not a vote; assumed background never supplies support, duplicates and
//! template-only support do not inflate it, and opposite marks support symmetrically.

use super::*;

#[test]
fn store_groups_deselects_and_supported_ratio_is_saved_scorer_not_vote() {
    let mut f = fixture();
    let mut b = budget();
    let path = f.scorer.save(&f.paths, "score").unwrap();
    let saved = BaselineScorer::load(&path).unwrap();
    let history = MarkHistory::from_store(&f.store, &f.bad, Some(&f.good), &mut b).unwrap();
    let groups = group_marks(&history, &settings(), &mut CharacterTrigram, &mut b).unwrap();
    assert_eq!(groups.groups.len(), 1);
    assert_eq!(groups.groups[0].size, 6);
    assert_eq!(groups.groups[0].distinct_texts, 6);
    assert_eq!(groups.groups[0].occurrences, 905);
    assert!(groups.groups[0].representative.text.contains("BAD"));
    assert!(groups.groups[0].distance_range[1] > 0.);
    assert!(groups.method.contains("character-trigram"));
    let query = "GET /endpoint value=BAD attack item=new";
    let near = close_enough(
        &history,
        query,
        Some("endpoint0"),
        &saved,
        None,
        &settings(),
        &mut CharacterTrigram,
        &mut b,
    )
    .unwrap();
    assert!(near.close_enough);
    assert_eq!(near.ratio, Some(saved.ratio(query)));
    assert_eq!(near.scorer, "mark-set");
    assert_eq!(near.bad.count, 6);
    assert!(near.bad.mean_distance.unwrap() > 0.);
    assert_eq!(near.unknown_group, 1);
    assert!(near.same_group > 0 && near.cross_group > 0);
    assert_ne!(
        near.ratio.unwrap(),
        near.bad.count as f32 / (near.bad.count + near.good.count) as f32
    );
    let far = close_enough(
        &history,
        "zzzzzzzzzzzzzz",
        None,
        &saved,
        None,
        &settings(),
        &mut CharacterTrigram,
        &mut b,
    )
    .unwrap();
    assert!(!far.close_enough);
    assert!(far.ratio.is_none());
    assert!(far.reason.unwrap().contains("not close enough"));
    groups
        .deselect(0, &mut f.bad, Some(&f.store), &mut b)
        .unwrap();
    assert_eq!(f.bad.selected_count(), 0);
    assert_eq!(f.bad.deselected_id_count(), 6);
    let serialized = f.bad.to_file_bytes().unwrap();
    let restored =
        MarkSet::from_file_bytes(&serialized, std::path::Path::new("marks.json"), "bad").unwrap();
    assert_eq!(restored.deselected_id_count(), 6);
    let changed = MarkHistory::from_store(&f.store, &f.bad, Some(&f.good), &mut b).unwrap();
    assert!(
        close_enough(
            &changed,
            query,
            None,
            &saved,
            None,
            &settings(),
            &mut CharacterTrigram,
            &mut b
        )
        .unwrap_err()
        .to_string()
        .contains("scorer marks differ")
    );
}
#[test]
fn assumed_background_never_supplies_labelled_support() {
    let f = fixture();
    let mut b = budget();
    let scorer = fit(&f.store, &f.bad, None);
    let history = MarkHistory::from_store(&f.store, &f.bad, None, &mut b).unwrap();
    let mut s = settings();
    s.radius = 1.;
    s.minimum_labelled_support = 7;
    let out = close_enough(
        &history,
        "GET /endpoint value=BAD attack item=new",
        None,
        &scorer,
        None,
        &s,
        &mut CharacterTrigram,
        &mut b,
    )
    .unwrap();
    assert_eq!(out.bad.count, 6);
    assert_eq!(out.good.count, 0);
    assert_eq!(out.assumed_background, 10);
    assert!(out.ratio.is_none());
    assert!(
        out.neighbours
            .iter()
            .filter(|h| h.provenance == Provenance::AssumedBackground)
            .all(|h| h.label.is_none())
    );
}
#[test]
fn duplicate_texts_and_occurrences_do_not_inflate_support_and_conflicts_are_excluded() {
    let mut f = fixture();
    let mut b = budget();
    let duplicate = LogRecord {
        text: "GET /endpoint value=BAD attack item=0".into(),
        label: Label::Unknown,
        group: Some("elsewhere".into()),
        first_position: 0,
        occurrences: 1000,
    };
    add(&mut f.store, "duplicate", &[duplicate]);
    f.bad = MarkSet::mark_store(
        "bad",
        Label::Bad,
        MarkQuery::Phrase {
            phrase: "BAD".into(),
        },
        &f.store,
        &mut b,
    )
    .unwrap();
    let history = MarkHistory::from_store(&f.store, &f.bad, None, &mut b).unwrap();
    let scorer = fit(&f.store, &f.bad, None);
    let mut s = settings();
    s.radius = 1.;
    s.minimum_labelled_support = 7;
    let out = close_enough(
        &history,
        "new",
        Some("endpoint0"),
        &scorer,
        None,
        &s,
        &mut CharacterTrigram,
        &mut b,
    )
    .unwrap();
    assert_eq!(out.bad.count, 6);
    assert!(out.ratio.is_none());
    assert!(out.unknown_group >= 2);
    let opposite = MarkSet::mark_store(
        "conflicting",
        Label::Good,
        MarkQuery::Phrase {
            phrase: "item=0".into(),
        },
        &f.store,
        &mut b,
    )
    .unwrap();
    let conflicting = MarkHistory::from_store(&f.store, &f.bad, Some(&opposite), &mut b).unwrap();
    assert_eq!(conflicting.excluded_members(), 2);
    let groups = group_marks(&conflicting, &settings(), &mut CharacterTrigram, &mut b).unwrap();
    assert_eq!(groups.groups.iter().map(|g| g.size).sum::<usize>(), 5);
}
#[test]
fn template_only_benign_support_abstains_but_exact_original_has_payload_evidence() {
    let f = fixture();
    let mut b = budget();
    let mut good = f.good.clone();
    let ids: Vec<_> = good.selected_ids().map(Result::unwrap).collect();
    // Restrict this mark set to one real endpoint, leaving multiple distinct originals.
    for id in ids {
        let frame = f
            .store
            .text_search(&l2d_store::Filter::default(), usize::MAX)
            .unwrap();
        let index = frame
            .column("id")
            .unwrap()
            .str()
            .unwrap()
            .iter()
            .position(|v| v == Some(&id))
            .unwrap();
        if frame.column("group").unwrap().str().unwrap().get(index) != Some("endpoint0") {
            good.deselect_ids(&[id], &b).unwrap();
        }
    }
    let scorer = fit(&f.store, &good, None);
    let history = MarkHistory::from_store(&f.store, &good, None, &mut b).unwrap();
    let mut s = settings();
    s.radius = 0.3;
    let out = close_enough(
        &history,
        "GET /endpoint value=GOOD benign item=newpayload",
        Some("endpoint0"),
        &scorer,
        None,
        &s,
        &mut CharacterTrigram,
        &mut b,
    )
    .unwrap();
    assert!(out.ratio.is_none());
    assert!(out.reason.unwrap().contains("template-only"));
    let query = "GET /endpoint value=GOOD benign item=6";
    let exact = close_enough(
        &history,
        query,
        Some("endpoint0"),
        &scorer,
        None,
        &s,
        &mut CharacterTrigram,
        &mut b,
    )
    .unwrap();
    assert_eq!(exact.ratio, Some(scorer.ratio(query)));
    assert!(exact.neighbours.iter().any(|h| h.exact_original_match));
}

#[test]
fn opposite_reviewed_marks_support_symmetrically_and_background_cannot_crowd_them_out() {
    let f = fixture();
    let mut b = budget();
    let mut s = settings();
    s.top_k = 2;
    s.minimum_labelled_support = 2;
    s.radius = 1.;
    for (marks, other) in [(&f.bad, &f.good), (&f.good, &f.bad)] {
        let scorer = fit(&f.store, marks, Some(other));
        let history = MarkHistory::from_store(&f.store, marks, Some(other), &mut b).unwrap();
        let query = "GET /endpoint value=BAD attack item=new";
        let out = close_enough(
            &history,
            query,
            Some("endpoint0"),
            &scorer,
            None,
            &s,
            &mut CharacterTrigram,
            &mut b,
        )
        .unwrap();
        assert_eq!(out.ratio, Some(scorer.ratio(query)));
        assert_eq!(out.bad.count, 2);
        if marks.label() == Label::Good {
            assert!(
                out.neighbours
                    .iter()
                    .filter(|h| h.label.is_some())
                    .all(|h| h.provenance == Provenance::ReviewedOpposite)
            );
        }
    }
    let history = MarkHistory::from_store(&f.store, &f.bad, Some(&f.good), &mut b).unwrap();
    let query = "GET /endpoint value=unreviewed item=12";
    let out = close_enough(
        &history,
        query,
        Some("newendpoint"),
        &f.scorer,
        None,
        &s,
        &mut CharacterTrigram,
        &mut b,
    )
    .unwrap();
    assert_eq!(out.assumed_background, 2);
    assert_eq!(out.bad.count + out.good.count, 2);
    assert_eq!(out.neighbours.len(), 4);
    assert!(out.close_enough);
}
