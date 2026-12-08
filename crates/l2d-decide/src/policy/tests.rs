//! The unit tests of the policy: a failed save stays invisible and can be retried, the
//! route of every routing case and of an unusable ratio, the allocation of review slots
//! with and without a separate unsupported reservation, the check of that reservation,
//! and the saved form of a policy.

use super::*;
#[test]
fn failed_stream_is_invisible_and_can_be_retried() {
    let directory = std::env::temp_dir().join(format!(
        "venn-publish-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    std::fs::create_dir(&directory).unwrap();
    let path = directory.join("report.json");
    let budget = MemoryBudget::observe_with(&Default::default(), || Ok(1 << 30)).unwrap();
    let failed = save_with(&path, &budget, |file| {
        file.write_all(b"partial")?;
        assert!(!path.exists(), "reader saw partially written report");
        Err(std::io::Error::other("injected stream failure"))
    });
    assert!(failed.is_err());
    assert!(!path.exists());
    assert_eq!(std::fs::read_dir(&directory).unwrap().count(), 0);
    save_with(&path, &budget, |file| file.write_all(b"complete")).unwrap();
    assert!(save_with(&path, &budget, |file| file.write_all(b"replacement")).is_err());
    assert_eq!(std::fs::read(&path).unwrap(), b"complete");
    std::fs::remove_file(path).unwrap();
    std::fs::remove_dir(directory).unwrap();
}

fn policy(unsupported_slots: Option<usize>) -> TriagePolicy {
    TriagePolicy {
        version: "unit".into(),
        selection_provenance: "unit fixture; exploratory only".into(),
        low: 0.4,
        high: 0.6,
        corroboration: 1,
        reach: ReachSettings {
            radius: 0.5,
            top_k: 3,
            minimum_labelled_support: 1,
            expected_profile: "unit-profile".into(),
        },
        require_calibration: false,
        review_budget: 6,
        unknown_slots: 2,
        unsupported_slots,
        audit_slots: 1,
        audit_seed: 5,
    }
}

fn queue_of(reason: Reason) -> Queue {
    match reason {
        Reason::HighCorroborated => Queue::Investigate,
        Reason::LowCorroborated => Queue::LowPriority,
        _ => Queue::Review,
    }
}

fn row(id: &str, reason: Reason) -> PolicyDecision {
    let ratio = (reason != Reason::Unsupported).then_some(0.5);
    PolicyDecision {
        input: PolicyInput {
            id: id.into(),
            text: id.into(),
            group: None,
        },
        score: ScoreEvidence {
            kind: ScorerKind::MarkSet,
            revision: "unit".into(),
            comparison_class_assumed: false,
            diagnostic_ratio: 0.5,
            actionable_ratio: ratio,
        },
        vector: None,
        queue: queue_of(reason),
        reason,
        explanation: String::new(),
        allocation: None,
    }
}

/// Three disagreements, three unsupported, one investigate and one low priority,
/// in ID order as `triage_policy` supplies them.
fn panel() -> Vec<PolicyDecision> {
    vec![
        row("d1", Reason::Disagreement),
        row("d2", Reason::Disagreement),
        row("d3", Reason::Disagreement),
        row("h1", Reason::HighCorroborated),
        row("l1", Reason::LowCorroborated),
        row("u1", Reason::Unsupported),
        row("u2", Reason::Unsupported),
        row("u3", Reason::Unsupported),
    ]
}

fn pools(rows: &[PolicyDecision]) -> Vec<(&str, Option<Allocation>)> {
    rows.iter()
        .map(|r| (r.input.id.as_str(), r.allocation))
        .collect()
}

#[test]
fn every_routing_case_reaches_exactly_one_documented_route() {
    let mut seen = std::collections::BTreeMap::new();
    for required in [false, true] {
        let mut p = policy(None);
        p.require_calibration = required;
        for supported in [false, true] {
            for good in [false, true] {
                for bad in [false, true] {
                    for calibrated in [false, true] {
                        // The low and high bands include their thresholds.
                        for (band, ratio) in [(-1, 0.4), (0, 0.5), (1, 0.6)] {
                            let got = p.route_facts(Facts {
                                ratio: Some(ratio),
                                supported,
                                bad,
                                good,
                                calibrated,
                            });
                            // Precedence as written in the policy contract.
                            let expected = if !supported {
                                Reason::Unsupported
                            } else if (good && bad) || (bad && band < 0) || (good && band > 0) {
                                Reason::Disagreement
                            } else if required && !calibrated {
                                Reason::Uncertain
                            } else if band > 0 && bad {
                                Reason::HighCorroborated
                            } else if band < 0 && good {
                                Reason::LowCorroborated
                            } else {
                                Reason::Uncertain
                            };
                            assert_eq!(
                                got,
                                (queue_of(expected), expected),
                                "required={required} supported={supported} good={good} bad={bad} calibrated={calibrated} band={band}"
                            );
                            *seen.entry(format!("{:?}", got.1)).or_insert(0usize) += 1;
                        }
                    }
                }
            }
        }
    }
    // Counted by hand from the precedence: 96 cases, every route reachable.
    let expected: std::collections::BTreeMap<String, usize> = [
        ("Disagreement", 20),
        ("HighCorroborated", 3),
        ("LowCorroborated", 3),
        ("Uncertain", 22),
        ("Unsupported", 48),
    ]
    .into_iter()
    .map(|(k, v)| (k.to_string(), v))
    .collect();
    assert_eq!(seen, expected);
    assert_eq!(seen.values().sum::<usize>(), 96);
}

#[test]
fn an_unusable_ratio_is_unsupported_whatever_the_evidence() {
    let p = policy(None);
    for ratio in [None, Some(f32::NAN), Some(-0.1), Some(1.1)] {
        let got = p.route_facts(Facts {
            ratio,
            supported: true,
            bad: true,
            good: false,
            calibrated: true,
        });
        assert_eq!(got, (Queue::Review, Reason::Unsupported));
    }
}

#[test]
fn shared_reservation_is_unchanged_without_an_unsupported_capacity() {
    let p = policy(None);
    assert_eq!(p.allocation_rule(), ALLOCATION);
    let mut rows = panel();
    let out = allocate(&mut rows, &p);
    // Disagreements precede unsupported records, so they take both shared slots.
    // An unsupported record is reviewed only if the general pool reaches it.
    assert_eq!(
        pools(&rows),
        [
            ("d1", Some(Allocation::UnknownConflict)),
            ("d2", Some(Allocation::UnknownConflict)),
            ("d3", Some(Allocation::General)),
            ("h1", Some(Allocation::General)),
            ("l1", Some(Allocation::LowPriorityAudit)),
            ("u1", Some(Allocation::General)),
            ("u2", None),
            ("u3", None),
        ]
    );
    assert!(out.unsupported.is_none());
    assert_eq!(out.unknown, count(2, 2));
    assert_eq!(out.general, count(3, 3));
    assert_eq!(out.audit, count(1, 1));
    assert_eq!(out.deferred, 2);
}

#[test]
fn unsupported_records_receive_their_own_slots_while_disagreements_fill_theirs() {
    let p = policy(Some(2));
    p.validate().unwrap();
    assert_eq!(p.allocation_rule(), ALLOCATION_SEPARATE_UNSUPPORTED);
    let mut rows = panel();
    let out = allocate(&mut rows, &p);
    assert_eq!(
        pools(&rows),
        [
            ("d1", Some(Allocation::UnknownConflict)),
            ("d2", Some(Allocation::UnknownConflict)),
            ("d3", None),
            ("h1", Some(Allocation::General)),
            ("l1", Some(Allocation::LowPriorityAudit)),
            ("u1", Some(Allocation::Unsupported)),
            ("u2", Some(Allocation::Unsupported)),
            ("u3", None),
        ]
    );
    assert_eq!(out.unsupported, Some(count(2, 2)));
    assert_eq!(out.unknown, count(2, 2));
    assert_eq!(out.general, count(1, 1));
    assert_eq!(out.audit, count(1, 1));
    assert_eq!(out.deferred, 2);
}

#[test]
fn overflow_from_both_reservations_competes_in_the_general_pool() {
    let mut p = policy(Some(1));
    p.unknown_slots = 1;
    p.review_budget = 7;
    let mut rows = panel();
    let out = allocate(&mut rows, &p);
    // General holds four: investigate, then disagreements, then unsupported.
    assert_eq!(
        pools(&rows),
        [
            ("d1", Some(Allocation::UnknownConflict)),
            ("d2", Some(Allocation::General)),
            ("d3", Some(Allocation::General)),
            ("h1", Some(Allocation::General)),
            ("l1", Some(Allocation::LowPriorityAudit)),
            ("u1", Some(Allocation::Unsupported)),
            ("u2", Some(Allocation::General)),
            ("u3", None),
        ]
    );
    assert_eq!(out.general, count(4, 4));
    assert_eq!(out.deferred, 1);
}

#[test]
fn an_empty_unsupported_pool_leaves_its_capacity_unused() {
    let p = policy(Some(2));
    let mut rows: Vec<_> = panel()
        .into_iter()
        .filter(|r| r.reason != Reason::Unsupported)
        .collect();
    let out = allocate(&mut rows, &p);
    assert_eq!(out.unsupported, Some(count(2, 0)));
    // No reassignment: the third disagreement stays deferred.
    assert_eq!(out.unknown, count(2, 2));
    assert_eq!(out.general, count(1, 1));
    assert_eq!(rows[2].allocation, None);
    assert_eq!(out.deferred, 1);
}

#[test]
fn unsupported_capacity_must_be_positive_and_fit_the_budget() {
    policy(Some(3)).validate().unwrap();
    assert!(policy(Some(0)).validate().is_err());
    assert!(policy(Some(4)).validate().is_err());
    assert!(policy(Some(usize::MAX)).validate().is_err());
}

#[test]
fn a_policy_without_the_capacity_keeps_its_saved_form() {
    let old = serde_json::to_value(policy(None)).unwrap();
    assert!(old.get("unsupported_slots").is_none());
    let back: TriagePolicy = serde_json::from_value(old).unwrap();
    assert_eq!(back, policy(None));
    let new = serde_json::to_value(policy(Some(2))).unwrap();
    assert_eq!(new["unsupported_slots"], 2);
    let back: TriagePolicy = serde_json::from_value(new).unwrap();
    assert_eq!(back, policy(Some(2)));
}
