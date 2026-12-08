//! Refusals: a calibration is bound to the real mark set, scorer kind and revision; a
//! stale store, another profile and a short budget are refused without losing the prior
//! hold.

use super::*;

#[test]
fn calibration_is_bound_to_real_mark_set_kind_and_revision() {
    let f = fixture();
    let mut b = budget();
    let history = MarkHistory::from_store(&f.store, &f.bad, Some(&f.good), &mut b).unwrap();
    assert_eq!(f.scorer.kind(), ScorerKind::MarkSet);
    let points = points_frame(
        &(0..20)
            .map(|i| CalibrationPoint {
                ratio: if i < 10 { 0.1 } else { 0.9 },
                label: if i < 10 { Label::Good } else { Label::Bad },
                group: None,
            })
            .collect::<Vec<_>>(),
    )
    .unwrap();
    let calibrate = |kind, revision: &str| {
        ConformalCalibrator::fit_with(
            &points,
            kind,
            revision,
            &CalibrationSettings::default(),
            &budget(),
        )
        .unwrap()
    };
    let proper = calibrate(ScorerKind::MarkSet, f.scorer.revision());
    let old = calibrate(ScorerKind::Baseline, f.scorer.revision());
    let wrong = calibrate(
        ScorerKind::MarkSet,
        "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb",
    );
    let query = "GET /endpoint value=BAD attack item=new";
    let out = close_enough(
        &history,
        query,
        Some("endpoint0"),
        &f.scorer,
        Some(Calibration {
            calibrator: &proper,
            error_rate: 0.2,
        }),
        &settings(),
        &mut CharacterTrigram,
        &mut b,
    )
    .unwrap();
    assert_eq!(
        out.calibrated,
        Some(
            proper
                .predict(f.scorer.ratio(query), Some("endpoint0"), 0.2)
                .unwrap()
        )
    );
    for calibrator in [&old, &wrong] {
        assert!(
            close_enough(
                &history,
                query,
                None,
                &f.scorer,
                Some(Calibration {
                    calibrator,
                    error_rate: 0.2
                }),
                &settings(),
                &mut CharacterTrigram,
                &mut b
            )
            .is_err()
        );
    }
    let path = proper.save(&f.paths, "calibration").unwrap();
    let loaded = ConformalCalibrator::load(&path).unwrap();
    assert_eq!(loaded.scorer_kind(), ScorerKind::MarkSet);
}
#[test]
fn stale_store_profile_and_budget_refuse_without_losing_prior_hold() {
    let mut f = fixture();
    let mut b = budget();
    let history = MarkHistory::from_store(&f.store, &f.bad, Some(&f.good), &mut b).unwrap();
    let held = b.held_bytes();
    let mut s = settings();
    s.expected_profile = "unrelated".into();
    assert!(group_marks(&history, &s, &mut CharacterTrigram, &mut b).is_err());
    assert_eq!(b.held_bytes(), held);
    b.hold(b.usable_bytes() - 1);
    let held = b.held_bytes();
    assert!(group_marks(&history, &settings(), &mut CharacterTrigram, &mut b).is_err());
    assert_eq!(b.held_bytes(), held);
    b.hold(0);
    let duplicate = LogRecord {
        text: "GET /endpoint value=BAD attack item=0".into(),
        label: Label::Unknown,
        group: Some("endpoint0".into()),
        first_position: 0,
        occurrences: 1,
    };
    add(&mut f.store, "first", &[duplicate]);
    assert!(history.require_store(&f.store, &mut b).is_err());
}
