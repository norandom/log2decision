use super::super::membership::{State, States};
use super::super::ops::SCAN_FIXED_BYTES;
use super::super::state::{Batch, RunState, Submission, disclosable};
use super::super::wire::{MAX_EXCERPT_BYTES, PAYLOAD_TRANSPORT_BYTES, VERSION};
use super::issue::batch_bytes;
use super::submit::judged;
use super::venn::{QUEUES, REASONS, decision_indices, policy_charge, read_policy, venn_value};
use super::*;
use crate::service::DisclosureProfile;
use crate::service::membership::ABSTAINED;
use dense::dense_report;
use l2d_decide::policy::PolicyReport;
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::fs::File;

mod dense;

/// Requirement 4.4: under the public-development profile nothing of a source the
/// host did not declare a public fixture is issued or shown, whatever is left of
/// the allowance; the local profile is not limited.
#[test]
fn a_private_source_is_never_disclosable_to_a_development_client() {
    let development = DisclosureProfile::PublicDevelopment;
    for bytes in [0, 1, 1024] {
        let refused = disclosable(development, false, u64::MAX, bytes).unwrap_err();
        assert_eq!(refused.code, "disclosure_refused");
        assert!(refused.message.contains("not declared a public fixture"));
    }
    assert!(disclosable(development, true, 100, 100).is_ok());
    let over = disclosable(development, true, 100, 101).unwrap_err();
    assert_eq!(over.code, "disclosure_refused");
    assert!(over.message.contains("101") && over.message.contains("100"));
    assert!(disclosable(DisclosureProfile::PrivateLocal, false, 0, 1 << 20).is_ok());
}

/// What a batch, a submission and the collecting of a full run are asked of the
/// budget is at least what they allocate: the heap is measured while each is
/// built as the service builds it.
#[test]
fn a_batch_a_submission_and_a_collection_allocate_no_more_than_they_ask_for() {
    let handle = crate::service::wire::handle("batch", "project", &["run", "0"]);
    let (batch, peak) = crate::test_heap::measure(|| {
        let mut positions = Vec::with_capacity(MAX_ROWS);
        positions.extend(0..MAX_ROWS as u64);
        Batch {
            handle: handle.clone(),
            positions,
            input_sha256: format!("{:x}", Sha256::new().finalize()),
            revision: 1,
        }
    });
    assert!(
        peak <= batch_bytes(&batch),
        "a batch allocates {peak} bytes and asks for {}",
        batch_bytes(&batch)
    );
    let judgments: Vec<Judgment> = (0..MAX_ROWS as u64)
        .map(|position| Judgment {
            position,
            code: 1,
            reason: "r".repeat(MAX_REASON_BYTES),
        })
        .collect();
    let digest = format!("{:x}", Sha256::new().finalize());
    let asked = submission_bytes(&digest, &judgments);
    assert!(asked >= (MAX_ROWS * MAX_REASON_BYTES) as u64);
    let (kept, peak) = crate::test_heap::measure(|| Submission {
        batch: 0,
        digest: digest.clone(),
        batches_then: 0,
        judgments: judgments
            .iter()
            .map(|judgment| Judgment {
                position: judgment.position,
                code: judgment.code,
                reason: judgment.reason.clone(),
            })
            .collect(),
    });
    assert!(
        peak <= asked,
        "a submission allocates {peak} bytes and asks for {asked}"
    );
    // A run at its bounds: every batch full and every record judged twice.
    let mut state = RunState::default();
    for batch in 0..MAX_BATCHES {
        for _ in 0..2 {
            state.submissions.push(Submission {
                batch,
                digest: String::new(),
                batches_then: 0,
                judgments: (0..MAX_ROWS)
                    .map(|at| Judgment {
                        position: (batch * MAX_ROWS + at) as u64,
                        code: 1,
                        reason: String::new(),
                    })
                    .collect(),
            });
        }
    }
    let upto = state.submissions.len();
    let (all, peak) = crate::test_heap::measure(|| judged(&state, upto, None));
    assert_eq!(all.len(), MAX_BATCHES * MAX_ROWS);
    assert!(
        peak <= COLLECT_BYTES,
        "collecting a full run allocates {peak} bytes and asks for {COLLECT_BYTES}"
    );
    drop(kept);
}

/// The saved report of the 96-record panel of parent task 2.22, made by the
/// project's own `l2d triage` with the NPU encoder: every route, reason and
/// allocation it holds is what a Venn set keeps of it. Run with `--ignored`; the
/// report is read from `L2D_TRIAGER_POLICY_REPORT` or the task's artefact.
#[test]
#[ignore = "reads a saved policy report of parent task 2.22 from the build artefacts"]
fn the_routes_of_a_real_saved_report_survive_what_a_venn_set_keeps() {
    let path = std::env::var_os("L2D_TRIAGER_POLICY_REPORT").map_or_else(
        || {
            std::path::PathBuf::from(
                r"D:\BuildArtifacts\log2decision\foreground-2.22\run01\policy-cli-fmy7e_ck\policy-report.json",
            )
        },
        std::path::PathBuf::from,
    );
    let bytes = std::fs::read(&path).unwrap();
    // Counted from the file as JSON, without the product's types.
    let raw: Value = serde_json::from_slice(&bytes).unwrap();
    let snake = |name: &str| {
        let mut out = String::new();
        for character in name.chars() {
            if character.is_ascii_uppercase() && !out.is_empty() {
                out.push('_');
            }
            out.push(character.to_ascii_lowercase());
        }
        out
    };
    let mut expected: BTreeMap<(String, String, String), u64> = BTreeMap::new();
    for decision in raw["decisions"].as_array().unwrap() {
        let allocation = decision["allocation"]
            .as_str()
            .map_or("deferred".to_string(), snake);
        *expected
            .entry((
                snake(decision["queue"].as_str().unwrap()),
                snake(decision["reason"].as_str().unwrap()),
                allocation,
            ))
            .or_default() += 1;
    }
    let report: PolicyReport = serde_json::from_slice(&bytes).unwrap();
    let report = report.validate_saved().unwrap();
    let mut kept: BTreeMap<(String, String, String), u64> = BTreeMap::new();
    for decision in &report.decisions {
        let (queue, reason, allocation) = decision_indices(decision);
        let detail = venn_detail(venn_value(
            queue,
            reason,
            allocation,
            decision.score.actionable_ratio.is_some(),
            decision.score.comparison_class_assumed,
        ))
        .unwrap();
        assert_eq!(
            detail["actionable_ratio"] == "present",
            decision.score.actionable_ratio.is_some()
        );
        let allocation = detail["allocation"].as_str().unwrap_or("deferred");
        *kept
            .entry((
                detail["route"].as_str().unwrap().to_string(),
                detail["reason"].as_str().unwrap().to_string(),
                allocation.to_string(),
            ))
            .or_default() += 1;
    }
    assert_eq!(kept, expected);
    let routes: std::collections::BTreeSet<&str> =
        kept.keys().map(|(route, _, _)| route.as_str()).collect();
    assert_eq!(routes.len(), 3, "the report holds every route: {kept:?}");
    eprintln!("{} decisions: {kept:?}", report.decisions.len());
}

/// Reading a dense policy report, validating it and listing a state for every
/// decision allocates no more than the read is charged (review round 1, finding
/// 5). The heap is counted while the service's own function reads the file.
#[test]
fn the_read_of_a_dense_policy_report_stays_within_its_charge() {
    const DECISIONS: usize = 12_000;
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("dense.json");
    std::fs::write(&path, dense_report(DECISIONS)).unwrap();
    let len = std::fs::metadata(&path).unwrap().len();
    assert!(len > 2 * 1024 * 1024, "{len}");
    let file = File::open(&path).unwrap();
    let ((report, listing), peak) = crate::test_heap::measure(|| {
        let (report, _) = read_policy("dense", file, len).unwrap();
        let mut listing: Vec<(u64, u8, f32)> = Vec::with_capacity(report.decisions.len());
        for decision in &report.decisions {
            let (queue, reason, allocation) = decision_indices(decision);
            listing.push((0, 1, venn_value(queue, reason, allocation, false, true)));
        }
        (report, listing)
    });
    assert_eq!(listing.len(), DECISIONS);
    assert_eq!(report.decisions.len(), DECISIONS);
    let charge = policy_charge(len);
    eprintln!(
        "a report of {len} bytes and {DECISIONS} decisions: heap peak {peak} bytes = {:.2} x \
         its bytes; charged {charge}",
        peak as f64 / len as f64
    );
    assert!(
        peak > len,
        "the measurement saw less than the file itself: {peak}"
    );
    assert!(
        peak <= charge,
        "reading a report of {len} bytes allocated {peak} bytes and is charged {charge}"
    );
}

/// Making a full batch of excerpts of the greatest length, the records the
/// response limit then cuts included, allocates no more than the share `issue`
/// asks for beside its read of the source (review round 1, finding 5). Every
/// result it returns fits the limit, and what it says of the batch is what the
/// batch holds.
#[test]
fn a_full_batch_of_excerpts_is_made_within_its_share_and_fits() {
    let long = "e".repeat(MAX_EXCERPT_BYTES + 50);
    let frame = || {
        json!({
            "v": VERSION, "status": "ready", "batch": "batch-0123456789abcdef0123456789abcdef",
            "revision": 1, "run": {"name": "n".repeat(64), "handle": "run-0123456789abcdef"},
            "scope": "set-0123456789abcdef0123456789abcdef",
            "snapshot": "snap-0123456789abcdef0123456789abcdef",
            "cost": {"archive_scans": 1, "elapsed_ms": 123_456, "candidates": 1_000_000},
            "disclosure": {"profile": "public_development", "source_class": "public_fixture",
                           "excerpts": true, "remaining_evidence_bytes": u64::MAX},
            "batch_index": 63,
        })
    };
    let (assembled, peak) = crate::test_heap::measure(|| {
        let mut wanted: Vec<(u64, u64)> = Vec::with_capacity(MAX_ROWS);
        wanted.extend((0..MAX_ROWS as u64).map(|at| ((7 << 40) | at, at * 3)));
        let texts: Vec<Option<(String, bool)>> = (0..MAX_ROWS)
            .map(|_| Some(wire::display(&long, MAX_EXCERPT_BYTES)))
            .collect();
        assemble(
            frame(),
            &wanted,
            &texts,
            Some(u64::MAX / 2),
            6_300,
            1_000_000,
        )
        .unwrap()
    });
    let share = making_share(MAX_ROWS, true) - SCAN_FIXED_BYTES - States::BLOCK_BYTES as u64;
    eprintln!("a full batch: heap peak {peak} bytes; share {share}");
    assert!(
        peak <= share,
        "making a full batch allocated {peak} bytes and asks for {share}"
    );
    let result: Value = serde_json::from_str(&assembled.result).unwrap();
    let records = result["records"].as_array().unwrap();
    assert!(wire::transport_bytes(&assembled.result) <= PAYLOAD_TRANSPORT_BYTES);
    assert!(!records.is_empty() && records.len() < MAX_ROWS);
    assert_eq!(records.len(), assembled.positions.len());
    assert_eq!(assembled.last_row, (records.len() as u64 - 1) * 3);
    assert_eq!(
        assembled.disclosed,
        (records.len() * MAX_EXCERPT_BYTES) as u64
    );
    assert_eq!(result["issued"]["this_batch"], records.len());
    assert_eq!(result["issued"]["run_total"], 6_300 + records.len() as u64);
    assert_eq!(result["clipping"]["rows_by_bytes"], true);
    assert_eq!(result["disclosure"]["excerpt_bytes"], assembled.disclosed);
    assert_eq!(
        result["disclosure"]["remaining_evidence_bytes"],
        u64::MAX / 2 - assembled.disclosed
    );
    // One more record would not have fitted: the batch is cut where it must be.
    let room = PAYLOAD_TRANSPORT_BYTES - wire::transport_bytes(&assembled.result);
    assert!(
        room < 2 * (MAX_EXCERPT_BYTES + 40),
        "{room} bytes were left unused"
    );
    // Every count of wanted records and every allowance gives a result that fits,
    // or none when not even one record does.
    let wanted: Vec<(u64, u64)> = (0..MAX_ROWS as u64).map(|at| (at, at)).collect();
    for step in 0..120usize {
        let texts: Vec<Option<(String, bool)>> = (0..MAX_ROWS)
            .map(|at| Some(("t".repeat(1 + (at * 31 + step * 17) % 400), false)))
            .collect();
        let take = 1 + step % MAX_ROWS;
        let allowance = (step % 7 != 0).then_some((step as u64 * 211) % 30_000);
        match assemble(
            frame(),
            &wanted[..take],
            &texts[..take],
            allowance,
            0,
            5_000,
        ) {
            Some(made) => {
                assert!(wire::transport_bytes(&made.result) <= PAYLOAD_TRANSPORT_BYTES);
                assert!(
                    allowance.is_none_or(|left| made.disclosed <= left),
                    "{step}"
                );
                let shown: u64 = texts[..made.positions.len()]
                    .iter()
                    .map(|text| text.as_ref().unwrap().0.len() as u64)
                    .sum();
                assert_eq!(made.disclosed, shown, "{step}");
            }
            None => assert!(
                allowance.is_some_and(|left| (texts[0].as_ref().unwrap().0.len() as u64) > left),
                "{step}: no record although the first one fits"
            ),
        }
    }
}

#[test]
fn a_venn_value_keeps_route_reason_and_allocation() {
    let mut seen = std::collections::BTreeSet::new();
    for (queue, route) in QUEUES.iter().enumerate() {
        for (reason, named) in REASONS.iter().enumerate() {
            for allocation in 0..5 {
                for flags in 0..4 {
                    let value =
                        venn_value(queue, reason, allocation, flags & 1 == 1, flags & 2 == 2);
                    assert!(seen.insert(value.to_bits()), "{value}");
                    let detail = venn_detail(value).unwrap();
                    assert_eq!(detail["route"], *route);
                    assert_eq!(detail["reason"], *named);
                    assert_eq!(detail["deferred_by_policy"], allocation == 0);
                    assert_eq!(
                        detail["actionable_ratio"],
                        if flags & 1 == 1 {
                            "present"
                        } else {
                            "withheld"
                        }
                    );
                    assert_eq!(
                        detail["comparison_class"],
                        if flags & 2 == 2 {
                            "assumed"
                        } else {
                            "explicit"
                        }
                    );
                }
            }
        }
    }
    for none in [0.0, 0.5, 301.0, f32::NAN, -1.0] {
        assert!(venn_detail(none).is_none());
    }
}

#[test]
fn two_submissions_that_judge_a_record_differently_leave_it_not_evaluated() {
    let judgment = |position, code| Judgment {
        position,
        code,
        reason: String::new(),
    };
    let submission = |judgments| Submission {
        batch: 0,
        digest: String::new(),
        batches_then: 0,
        judgments,
    };
    let state = RunState {
        submissions: vec![
            submission(vec![judgment(1, 1), judgment(2, 0), judgment(3, ABSTAINED)]),
            submission(vec![judgment(1, 1), judgment(2, 1), judgment(4, 0)]),
            submission(vec![judgment(2, 0)]),
        ],
        ..RunState::default()
    };
    let first = judged(&state, 1, None);
    assert_eq!(first[&1], (1, 1.0));
    assert_eq!(first[&2], (0, 2.0));
    assert_eq!(first[&3], (ABSTAINED, 3.0));
    assert!(!first.contains_key(&4));
    // The same judgment again is no conflict; another one is, and stays one.
    let all = judged(&state, 3, None);
    assert_eq!(all[&1], (1, 1.0));
    assert_eq!(all[&2], (State::Unknown as u8, CONFLICT));
    assert_eq!(all[&4], (0, 2.0));
}
