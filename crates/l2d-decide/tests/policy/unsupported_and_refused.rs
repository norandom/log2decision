//! What the policy cannot use is explicit: a missing or wrong calibration, another
//! profile, unsupported representations, empty pools and invalid error rates; stale
//! metadata and runtime failures are refused without a result; with the encoders only
//! these tests use.

use super::*;

#[test]
fn missing_and_wrong_scorer_calibration_are_explicit_and_profile_mismatch_is_unsupported() {
    let f = fixture();
    let mut b = budget();
    let history = MarkHistory::from_store(&f.store, &f.bad, Some(&f.good), &mut b).unwrap();
    let points = points_frame(
        &(0..40)
            .map(|i| CalibrationPoint {
                ratio: if i < 20 { 0.1 } else { 0.9 },
                label: if i < 20 { Label::Good } else { Label::Bad },
                group: None,
            })
            .collect::<Vec<_>>(),
    )
    .unwrap();
    let wrong = ConformalCalibrator::fit(
        &points,
        ScorerKind::Baseline,
        f.scorer.revision(),
        &CalibrationSettings::default(),
    )
    .unwrap();
    let p = policy();
    let out = triage_policy(
        &inputs(),
        &f.store,
        &history,
        &f.scorer,
        Some(Calibration {
            calibrator: &wrong,
            error_rate: 0.1,
        }),
        &p,
        &mut CharacterTrigram,
        &mut b,
    )
    .unwrap();
    assert!(matches!(
        out.calibration,
        CalibrationEvidence::Invalid { .. }
    ));
    assert!(
        out.decisions
            .iter()
            .all(|r| r.vector.as_ref().unwrap().calibrated.is_none())
    );
    let right = ConformalCalibrator::fit(
        &points,
        ScorerKind::MarkSet,
        f.scorer.revision(),
        &CalibrationSettings::default(),
    )
    .unwrap();
    let out = triage_policy(
        &inputs(),
        &f.store,
        &history,
        &f.scorer,
        Some(Calibration {
            calibrator: &right,
            error_rate: 0.1,
        }),
        &p,
        &mut CharacterTrigram,
        &mut b,
    )
    .unwrap();
    assert!(matches!(
        out.calibration,
        CalibrationEvidence::Compatible { .. }
    ));
    assert!(
        out.decisions[0]
            .vector
            .as_ref()
            .unwrap()
            .calibrated
            .is_some()
    );
    let mut incompatible = p;
    let path = f.paths.root.join("calibrated-policy.json");
    out.save(&path, &b).unwrap();
    let loaded = PolicyReport::load(
        &path,
        1_000_000,
        &incompatible,
        f.scorer.revision(),
        CharacterTrigram.profile(),
        history.metadata_revision(),
        &mut b,
    )
    .unwrap();
    out.require_same_decisions(&loaded, &b).unwrap();
    incompatible.reach.expected_profile = "different-profile".into();
    let out = triage_policy(
        &inputs(),
        &f.store,
        &history,
        &f.scorer,
        None,
        &incompatible,
        &mut CharacterTrigram,
        &mut b,
    )
    .unwrap();
    assert!(out.decisions.iter().all(|r| r.reason == Reason::Unsupported
        && r.score.actionable_ratio.is_none()
        && r.explanation.contains("profile")));
}

struct BrokenEncoder;
impl ExplorationEncoder for BrokenEncoder {
    fn unsupported_reason(&self) -> &str {
        "fixture unsupported"
    }
    fn profile(&self) -> &str {
        CharacterTrigram.profile()
    }
    fn scratch_bytes(&self) -> u64 {
        1024
    }
    fn encode(&mut self, _: &str) -> Result<Option<Representation>, l2d_core::L2dError> {
        Err(l2d_core::L2dError::Refused {
            reason: "real runtime failure".into(),
        })
    }
}
struct UnsupportedEncoder;
impl ExplorationEncoder for UnsupportedEncoder {
    fn profile(&self) -> &str {
        CharacterTrigram.profile()
    }
    fn unsupported_reason(&self) -> &str {
        "fixture original cannot be represented"
    }
    fn scratch_bytes(&self) -> u64 {
        1024
    }
    fn encode(&mut self, _: &str) -> Result<Option<Representation>, l2d_core::L2dError> {
        Ok(None)
    }
}
struct MutatingEncoder {
    connection: rusqlite::Connection,
    mutated: bool,
}
impl ExplorationEncoder for MutatingEncoder {
    fn unsupported_reason(&self) -> &str {
        "fixture unsupported"
    }
    fn profile(&self) -> &str {
        CharacterTrigram.profile()
    }
    fn scratch_bytes(&self) -> u64 {
        CharacterTrigram.scratch_bytes()
    }
    fn encode(&mut self, text: &str) -> Result<Option<Representation>, l2d_core::L2dError> {
        if !self.mutated {
            self.connection
                .execute("UPDATE logs SET group_key='changed'", [])
                .unwrap();
            self.mutated = true;
        }
        CharacterTrigram.encode(text)
    }
}

#[test]
fn stale_metadata_before_or_during_run_and_runtime_failures_refuse_without_result() {
    let f = fixture();
    let mut b = budget();
    let history = MarkHistory::from_store(&f.store, &f.bad, Some(&f.good), &mut b).unwrap();
    let held = b.held_bytes();
    let err = triage_policy(
        &inputs(),
        &f.store,
        &history,
        &f.scorer,
        None,
        &policy(),
        &mut BrokenEncoder,
        &mut b,
    )
    .unwrap_err();
    assert!(err.to_string().contains("real runtime failure"));
    assert_eq!(b.held_bytes(), held);
    let connection = rusqlite::Connection::open(f.store.path()).unwrap();
    let mut encoder = MutatingEncoder {
        connection,
        mutated: false,
    };
    let err = triage_policy(
        &inputs(),
        &f.store,
        &history,
        &f.scorer,
        None,
        &policy(),
        &mut encoder,
        &mut b,
    )
    .unwrap_err();
    assert!(err.to_string().contains("store changed during"));
    assert_eq!(b.held_bytes(), held);
    let err = triage_policy(
        &inputs(),
        &f.store,
        &history,
        &f.scorer,
        None,
        &policy(),
        &mut CharacterTrigram,
        &mut b,
    )
    .unwrap_err();
    assert!(err.to_string().contains("metadata changed"));
    assert_eq!(b.held_bytes(), held);
}

#[test]
fn unsupported_representations_empty_pools_and_invalid_calibration_rates_are_explicit() {
    let f = fixture();
    let mut b = budget();
    let history = MarkHistory::from_store(&f.store, &f.bad, Some(&f.good), &mut b).unwrap();
    let p = policy();
    let out = triage_policy(
        &inputs(),
        &f.store,
        &history,
        &f.scorer,
        None,
        &p,
        &mut UnsupportedEncoder,
        &mut b,
    )
    .unwrap();
    assert!(out.decisions.iter().all(|r| r.reason == Reason::Unsupported
        && r.score.actionable_ratio.is_none()
        && r.explanation.contains("cannot be represented")));
    assert_eq!(out.unknown.selected, 1);
    assert_eq!(out.general.selected, 2);
    assert_eq!(out.audit.unused, 1);
    let out = triage_policy(
        &[],
        &f.store,
        &history,
        &f.scorer,
        None,
        &p,
        &mut CharacterTrigram,
        &mut b,
    )
    .unwrap();
    assert_eq!(out.deferred, 0);
    assert_eq!(
        out.unknown.unused + out.general.unused + out.audit.unused,
        4
    );
    let points = points_frame(
        &(0..40)
            .map(|i| CalibrationPoint {
                ratio: if i < 20 { 0.1 } else { 0.9 },
                label: if i < 20 { Label::Good } else { Label::Bad },
                group: None,
            })
            .collect::<Vec<_>>(),
    )
    .unwrap();
    for (revision, rate) in [(f.scorer.revision(), -0.1), ("changed-revision", 0.1)] {
        let c = ConformalCalibrator::fit(
            &points,
            ScorerKind::MarkSet,
            revision,
            &CalibrationSettings::default(),
        )
        .unwrap();
        let out = triage_policy(
            &inputs(),
            &f.store,
            &history,
            &f.scorer,
            Some(Calibration {
                calibrator: &c,
                error_rate: rate,
            }),
            &p,
            &mut CharacterTrigram,
            &mut b,
        )
        .unwrap();
        assert!(matches!(
            out.calibration,
            CalibrationEvidence::Invalid { .. }
        ));
        assert!(
            out.decisions
                .iter()
                .all(|r| r.vector.as_ref().unwrap().calibrated.is_none())
        );
    }
}
