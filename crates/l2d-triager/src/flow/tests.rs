//! Tests of the workflow: audit pools, host and SPL searches, digests and memory across
//! mask words, receipts and replay; drills, allocation and history are tested in the
//! child `drills`.

use super::*;
use l2d_core::MemorySettings;
use std::mem::size_of;

fn memory() -> MemoryBudget {
    MemoryBudget::observe_with(&MemorySettings::default(), || Ok(4_u64 << 30)).unwrap()
}

/// Requirement 5.4: the audit pool orders by the policy's 64-bit key, as the
/// service's `seeded_hash` pools and the walkthrough oracle do; a receipt of the
/// earlier 32-bit key is refused by name.
#[test]
fn the_audit_pool_uses_the_policy_key_of_the_service() {
    let mut flow = Workflow::with_budget(
        crate::input::demo(),
        8,
        Search {
            kind: SearchKind::Glob,
            query: "*login*".into(),
        },
        memory(),
    )
    .unwrap();
    flow.drill(Step::Region(Region::AOnly)).unwrap();
    flow.drill(Step::Allocate(Budget {
        general: 2,
        unfamiliar: 1,
        audit: 1,
        ..Default::default()
    }))
    .unwrap();
    let ordered: Vec<_> = flow
        .view()
        .members
        .iter()
        .map(|m| (flow.dataset().records[m.record].id.as_str(), m.allocation))
        .collect();
    assert_eq!(
        ordered,
        [
            ("R03", Some(Pool::General)),
            ("R04", Some(Pool::General)),
            ("R08", Some(Pool::Unfamiliar)),
            ("R06", Some(Pool::Audit)),
        ]
    );
    assert!(l2d_decide::policy::audit_key("R06", 5) < l2d_decide::policy::audit_key("R07", 5));
    let mut receipt = flow.receipt();
    receipt.version = 1;
    let refused = Workflow::reopen_with_budget(crate::input::demo(), &receipt, memory())
        .err()
        .unwrap();
    assert!(refused.contains("32-bit key"), "{refused}");
}

fn location(host: &str, hour: &str, count: u64) -> Occurrence {
    Occurrence {
        host: Some(host.into()),
        time: Some(format!("2026-11-18T{hour}:10:00Z")),
        count,
    }
}

fn data() -> Dataset {
    let records = [
        (
            "c",
            "login",
            0.5,
            Recommendation::Out,
            vec![location("red", "10", 6)],
        ),
        (
            "a",
            "token *",
            0.5,
            Recommendation::In,
            vec![
                location("red", "10", 1_000_000_000),
                location("red", "11", 1),
                location("blue", "10", 3),
            ],
        ),
        (
            "b",
            "refresh",
            0.5,
            Recommendation::Unknown,
            vec![location("blue", "10", 2)],
        ),
    ]
    .into_iter()
    .map(|(id, text, score, recommendation, occurrences)| Record {
        id: id.into(),
        text: text.into(),
        score,
        recommendation,
        reason: "retained evidence".into(),
        occurrences,
    })
    .collect();
    Dataset {
        title: "exercise".into(),
        source_revision: "rev1".into(),
        provenance: "test".into(),
        occurrences_known: true,
        c_producer: CProducer::Fixture,
        records,
    }
}

fn open(data: Dataset) -> Workflow {
    Workflow::with_budget(
        data,
        2,
        Search {
            kind: SearchKind::Glob,
            query: "*login*".into(),
        },
        memory(),
    )
    .unwrap()
}

fn spl(query: &str) -> Search {
    Search {
        kind: SearchKind::Spl,
        query: query.into(),
    }
}

#[test]
fn host_query_preserves_only_matching_groups_through_drills_allocation_and_replay() {
    let mut flow = open(data());
    let search = flow.drill(Step::Search(spl("host=blue OR id=c"))).unwrap();
    assert_eq!(
        flow.view().counts,
        Counts {
            originals: 3,
            occurrences: 11
        }
    );
    assert_eq!(flow.view().hosts[&Some("red".into())].occurrences, 6);
    assert_eq!(flow.view().hosts[&Some("blue".into())].occurrences, 5);
    assert_eq!(flow.view().hours.len(), 1);
    assert_eq!(flow.view().regions[&Region::AOnly].occurrences, 5);
    flow.drill(Step::Region(Region::AOnly)).unwrap();
    assert!(!flow.view().hosts.contains_key(&Some("red".into())));
    flow.drill(Step::Search(spl("id=a"))).unwrap();
    flow.drill(Step::Hour(Some("2026-11-18T10:00Z".into())))
        .unwrap();
    assert_eq!(
        flow.view().counts,
        Counts {
            originals: 1,
            occurrences: 3
        }
    );
    flow.drill(Step::Allocate(Budget::default())).unwrap();
    let receipt: Receipt =
        serde_json::from_slice(&serde_json::to_vec(&flow.receipt()).unwrap()).unwrap();
    let fresh = Workflow::reopen_with_budget(data(), &receipt, memory()).unwrap();
    assert!(fresh.view().is_final());
    assert_eq!(
        fresh
            .locations(1)
            .map(|g| g.host.as_deref())
            .collect::<Vec<_>>(),
        [Some("blue")]
    );
    assert_eq!(fresh.receipt().result_sha256, receipt.result_sha256);
    flow.goto(search).unwrap();
    flow.drill(Step::Search(spl("host=red"))).unwrap();
    assert_eq!(
        flow.view().counts,
        Counts {
            originals: 1,
            occurrences: 6
        }
    );
    assert_eq!(flow.view().members[0].record, 0);
}

#[test]
fn group_digest_and_memory_track_the_projection_across_mask_words() {
    let mut data = data();
    let groups = (0..130)
        .map(|i| location(if i % 2 == 0 { "even" } else { "odd" }, "10", 1))
        .collect();
    data.records[1].occurrences = groups;
    let mut flow = open(data);
    let before = flow.memory().held_bytes();
    flow.drill(Step::Search(spl("host=even"))).unwrap();
    let expected_mask_bytes = 64 + 3 * size_of::<u64>() as u64;
    assert_eq!(
        flow.memory().held_bytes() - before,
        flow.view().bytes() + expected_mask_bytes
    );
    let parent_bytes = flow.memory().held_bytes();
    flow.drill(Step::Search(spl("id=a"))).unwrap();
    assert_eq!(
        flow.memory().held_bytes() - parent_bytes,
        flow.view().bytes()
    );
    let even = flow.receipt();
    assert_eq!(even.counts.occurrences, Some(65));
    flow.goto(0).unwrap();
    flow.drill(Step::Search(spl("host=odd"))).unwrap();
    let odd = flow.receipt();
    assert_eq!(even.counts, odd.counts);
    assert_ne!(even.result_sha256, odd.result_sha256);
}

#[test]
fn spl_pipelines_order_views_and_replay_from_the_receipt() {
    let mut flow = open(data());
    let ids = |flow: &Workflow| {
        flow.view()
            .members
            .iter()
            .map(|m| flow.dataset().records[m.record].id.clone())
            .collect::<Vec<_>>()
    };
    flow.drill(Step::Search(spl("* | sort - id | head 2")))
        .unwrap();
    assert_eq!(ids(&flow), ["c", "b"]);
    assert_eq!(
        flow.view().counts,
        Counts {
            originals: 2,
            occurrences: 8
        }
    );
    flow.drill(Step::Search(spl("host=blue | tail 1"))).unwrap();
    assert_eq!(ids(&flow), ["b"]);
    assert_eq!(flow.view().counts.occurrences, 2);
    let receipt = flow.receipt();
    let reopened = Workflow::reopen_with_budget(data(), &receipt, memory()).unwrap();
    assert_eq!(reopened.receipt().result_sha256, receipt.result_sha256);
    // Facet and region drills keep the order a pipeline gave their parent.
    flow.goto(0).unwrap();
    flow.drill(Step::Search(spl("* | sort - id"))).unwrap();
    assert_eq!(ids(&flow), ["c", "b", "a"]);
    let sorted = flow.view().id;
    flow.drill(Step::Host(Some("red".into()))).unwrap();
    assert_eq!(ids(&flow), ["c", "a"]);
    flow.goto(sorted).unwrap();
    flow.drill(Step::Region(Region::AOnly)).unwrap();
    assert_eq!(ids(&flow), ["b", "a"]);
    for (filter, message) in [
        ("login | head 1", "Set B is a membership filter"),
        ("earliest=0", "Set B selects whole originals"),
    ] {
        let error = Workflow::with_budget(data(), 2, spl(filter), memory())
            .err()
            .unwrap();
        assert!(error.contains(message), "{filter}: {error}");
    }
}

#[test]
fn record_level_search_works_without_locations_and_host_failure_preserves_the_view() {
    let mut input = data();
    input.occurrences_known = false;
    for row in &mut input.records {
        row.occurrences.clear();
    }
    assert!(
        Workflow::with_budget(input.clone(), 2, spl("host=blue"), memory())
            .err()
            .unwrap()
            .contains("Set B")
    );
    let mut flow = Workflow::with_budget(input.clone(), 2, spl("id=a"), memory()).unwrap();
    assert_eq!(flow.view().regions[&Region::Both].originals, 1);
    flow.drill(Step::Search(spl("score>=0.5"))).unwrap();
    let before = flow.receipt();
    assert_eq!(
        before.counts,
        ReceiptCounts {
            originals: 3,
            occurrences: None
        }
    );
    assert!(
        flow.drill(Step::Search(spl("NOT host=red")))
            .unwrap_err()
            .contains("occurrence locations")
    );
    assert_eq!(flow.view().id, before.active);
    assert_eq!(flow.views().len(), before.branches.len() + 1);
    assert_eq!(
        Workflow::reopen_with_budget(input, &before, memory())
            .unwrap()
            .receipt()
            .result_sha256,
        before.result_sha256
    );
}

mod drills;
