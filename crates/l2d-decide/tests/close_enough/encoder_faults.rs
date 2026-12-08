//! Encoders that fail: invalid representations of exemplars, candidates and queries are
//! reported, runtime errors propagate and restore the hold, and an unsupported original
//! is not truncated or scored; with the encoders only these tests use.

use super::*;

struct Unsupported;

#[derive(Clone, Copy)]
enum RepresentationFault {
    Zero,
    Nan,
    Infinity,
    Runtime,
}
struct FaultEncoder {
    text: String,
    fault: RepresentationFault,
    calls: Vec<String>,
}
impl ExplorationEncoder for FaultEncoder {
    fn profile(&self) -> &str {
        "fault-fixture"
    }
    fn scratch_bytes(&self) -> u64 {
        1024
    }
    fn unsupported_reason(&self) -> &str {
        "original is too long"
    }
    fn encode(&mut self, text: &str) -> Result<Option<Representation>, l2d_core::L2dError> {
        self.calls.push(text.into());
        let values = if text == self.text {
            match self.fault {
                RepresentationFault::Zero => vec![0., 0.],
                RepresentationFault::Nan => vec![f32::NAN, 0.],
                RepresentationFault::Infinity => vec![f32::INFINITY, 0.],
                RepresentationFault::Runtime => {
                    return Err(l2d_core::L2dError::Refused {
                        // Same variant and validation-like wording: classification
                        // must follow the typed boundary, not inspect error messages.
                        reason: "encoder runtime exploded: zero vector is unsupported".into(),
                    });
                }
            }
        } else {
            vec![1., 0.]
        };
        Ok(Some(Representation::Vector(values)))
    }
}
fn fault_settings() -> ReachSettings {
    ReachSettings {
        expected_profile: "fault-fixture".into(),
        ..settings()
    }
}
fn marked_in_stable_order(f: &Fixture) -> Vec<(String, String)> {
    let frame = f
        .store
        .text_search(&l2d_store::Filter::default(), usize::MAX)
        .unwrap();
    let ids = frame.column("id").unwrap().str().unwrap();
    let texts = frame.column("text").unwrap().str().unwrap();
    let mut rows: Vec<_> = ids
        .iter()
        .zip(texts.iter())
        .filter_map(|(id, text)| {
            let id = id.unwrap();
            f.bad
                .is_selected_id(id)
                .unwrap()
                .then(|| (id.to_owned(), text.unwrap().to_owned()))
        })
        .collect();
    rows.sort();
    rows
}

#[test]
fn invalid_grouping_exemplars_and_candidates_are_reported_without_losing_valid_members() {
    let f = fixture();
    let mut b = budget();
    let history = MarkHistory::from_store(&f.store, &f.bad, Some(&f.good), &mut b).unwrap();
    let rows = marked_in_stable_order(&f);
    for fault in [
        RepresentationFault::Zero,
        RepresentationFault::Nan,
        RepresentationFault::Infinity,
    ] {
        for index in [0, 1] {
            let mut encoder = FaultEncoder {
                text: rows[index].1.clone(),
                fault,
                calls: vec![],
            };
            let prior = b.held_bytes();
            let groups = group_marks(&history, &fault_settings(), &mut encoder, &mut b).unwrap();
            assert_eq!(groups.groups.len(), 1);
            assert_eq!(groups.groups[0].size, 5);
            assert_eq!(
                groups.unsupported,
                vec![l2d_core::selections::Member::StoreId(rows[index].0.clone())]
            );
            assert_eq!(groups.unsupported_details.len(), 1);
            let reason = &groups.unsupported_details[0].reason;
            assert!(
                reason.contains(if matches!(fault, RepresentationFault::Zero) {
                    "zero vector"
                } else {
                    "non-finite"
                })
            );
            assert!(!reason.contains("too long"));
            assert_ne!(groups.groups[0].representative.text, rows[index].1);
            assert_eq!(
                encoder
                    .calls
                    .iter()
                    .filter(|text| *text == &rows[index].1)
                    .count(),
                1,
                "unsupported members are not retried as exemplars"
            );
            drop(groups);
            b.hold(prior);
        }
    }
}

#[test]
fn invalid_proximity_candidates_do_not_abort_or_inflate_labelled_support() {
    let f = fixture();
    let mut b = budget();
    let history = MarkHistory::from_store(&f.store, &f.bad, Some(&f.good), &mut b).unwrap();
    let rows = marked_in_stable_order(&f);
    for fault in [
        RepresentationFault::Zero,
        RepresentationFault::Nan,
        RepresentationFault::Infinity,
    ] {
        let mut encoder = FaultEncoder {
            text: rows[0].1.clone(),
            fault,
            calls: vec![],
        };
        let prior = b.held_bytes();
        let query = "query";
        let out = close_enough(
            &history,
            query,
            None,
            &f.scorer,
            None,
            &fault_settings(),
            &mut encoder,
            &mut b,
        )
        .unwrap();
        assert_eq!(out.unsupported, 1);
        assert_eq!(out.unsupported_details.len(), 1);
        let reason = &out.unsupported_details[0].reason;
        assert!(
            reason.contains(if matches!(fault, RepresentationFault::Zero) {
                "zero vector"
            } else {
                "non-finite"
            })
        );
        assert!(!reason.contains("too long"));
        assert_eq!(out.bad.count, 5);
        assert_eq!(out.good.count, 6);
        assert_eq!(out.ratio, Some(f.scorer.ratio(query)));
        assert!(out.neighbours.iter().all(|hit| hit.text != rows[0].1));
        drop(out);
        b.hold(prior);
    }
}

#[test]
fn invalid_query_returns_specific_unsupported_reason_and_no_ratio() {
    let f = fixture();
    let mut b = budget();
    let history = MarkHistory::from_store(&f.store, &f.bad, Some(&f.good), &mut b).unwrap();
    for (fault, reason) in [
        (RepresentationFault::Zero, "zero vector"),
        (RepresentationFault::Nan, "non-finite"),
        (RepresentationFault::Infinity, "non-finite"),
    ] {
        let mut encoder = FaultEncoder {
            text: "query".into(),
            fault,
            calls: vec![],
        };
        let prior = b.held_bytes();
        let out = close_enough(
            &history,
            "query",
            None,
            &f.scorer,
            None,
            &fault_settings(),
            &mut encoder,
            &mut b,
        )
        .unwrap();
        assert!(!out.close_enough);
        assert!(out.ratio.is_none());
        assert!(out.calibrated.is_none());
        assert!(out.neighbours.is_empty());
        let explanation = out.reason.as_deref().unwrap();
        assert!(explanation.contains("unsupported query") && explanation.contains(reason));
        assert!(!explanation.contains("too long"));
        assert_eq!(encoder.calls, ["query"]);
        drop(out);
        b.hold(prior);
    }
}

#[test]
fn encoder_runtime_errors_still_propagate_and_restore_both_apis_incoming_hold() {
    let f = fixture();
    let mut b = budget();
    let history = MarkHistory::from_store(&f.store, &f.bad, Some(&f.good), &mut b).unwrap();
    let rows = marked_in_stable_order(&f);
    let prior = b.held_bytes();
    for index in [0, 1] {
        let mut encoder = FaultEncoder {
            text: rows[index].1.clone(),
            fault: RepresentationFault::Runtime,
            calls: vec![],
        };
        let error = group_marks(&history, &fault_settings(), &mut encoder, &mut b).unwrap_err();
        assert!(error.to_string().contains("encoder runtime exploded"));
        assert_eq!(b.held_bytes(), prior);
    }
    for text in ["query", rows[0].1.as_str()] {
        let mut encoder = FaultEncoder {
            text: text.into(),
            fault: RepresentationFault::Runtime,
            calls: vec![],
        };
        let error = close_enough(
            &history,
            "query",
            None,
            &f.scorer,
            None,
            &fault_settings(),
            &mut encoder,
            &mut b,
        )
        .unwrap_err();
        assert!(error.to_string().contains("encoder runtime exploded"));
        assert_eq!(b.held_bytes(), prior);
    }
}

impl ExplorationEncoder for Unsupported {
    fn profile(&self) -> &str {
        "unsupported"
    }
    fn scratch_bytes(&self) -> u64 {
        1
    }
    fn unsupported_reason(&self) -> &str {
        "original beyond pinned profile"
    }
    fn encode(&mut self, _: &str) -> Result<Option<Representation>, l2d_core::L2dError> {
        Ok(None)
    }
}
#[test]
fn unsupported_original_is_not_truncated_or_scored() {
    let f = fixture();
    let mut b = budget();
    let history = MarkHistory::from_store(&f.store, &f.bad, Some(&f.good), &mut b).unwrap();
    let mut s = settings();
    s.expected_profile = "unsupported".into();
    let groups = group_marks(&history, &s, &mut Unsupported, &mut b).unwrap();
    assert!(groups.groups.is_empty());
    assert_eq!(groups.unsupported.len(), 6);
    let out = close_enough(
        &history,
        "long-original",
        None,
        &f.scorer,
        None,
        &s,
        &mut Unsupported,
        &mut b,
    )
    .unwrap();
    assert!(out.ratio.is_none());
    assert!(out.reason.unwrap().contains("unsupported query"));
}
