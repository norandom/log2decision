//! Tests of the workflow: drills of occurrences and of the shared query syntax,
//! allocation and final work sets, absent locations, and full history.

use super::*;

#[test]
fn occurrence_drills_keep_the_intersection_and_reuse_the_parent() {
    let mut flow = open(data());
    let red = flow.drill(Step::Host(Some("red".into()))).unwrap();
    assert_eq!(
        flow.view().counts,
        Counts {
            originals: 2,
            occurrences: 1_000_000_007
        }
    );
    let hour = Step::Hour(Some("2026-11-18T10:00Z".into()));
    let view = flow.drill(hour.clone()).unwrap();
    assert_eq!(flow.view().parent, Some(red));
    assert_eq!(
        flow.view().counts,
        Counts {
            originals: 2,
            occurrences: 1_000_000_006
        }
    );
    assert_eq!(
        flow.locations(1)
            .map(|group| group.count)
            .collect::<Vec<_>>(),
        [1_000_000_000]
    );
    assert_eq!(flow.locations(2).count(), 0);
    assert!(!flow.view().hosts.contains_key(&Some("blue".into())));
    assert!(flow.back());
    assert_eq!(flow.drill(hour).unwrap(), view);
    assert_eq!(flow.views().len(), 3);
    let receipt = flow.receipt();
    let reopened = Workflow::reopen_with_budget(data(), &receipt, memory()).unwrap();
    assert_eq!(reopened.view().id, view);
    assert_eq!(reopened.receipt().result_sha256, receipt.result_sha256);
}

#[test]
fn shared_query_syntax_and_failed_drills_leave_the_session_recoverable() {
    let mut flow = open(data());
    // Tied originals sort by ID: A={a,b} even though the input order is c,a,b.
    assert_eq!(flow.membership(0), (false, true, Recommendation::Out));
    assert_eq!(flow.view().regions[&Region::AOnly].originals, 2);
    let step = Step::Search(Search {
        kind: SearchKind::Glob,
        query: r"*\*".into(),
    });
    flow.drill(step).unwrap();
    assert_eq!(flow.view().members[0].record, 1);
    let before = flow.receipt();
    assert!(
        flow.drill(Step::Search(Search {
            kind: SearchKind::Regex,
            query: "[".into()
        }))
        .is_err()
    );
    assert_eq!(flow.view().id, before.active);
    assert_eq!(flow.receipt().result_sha256, before.result_sha256);
    flow.goto(0).unwrap();
    flow.drill(Step::Search(Search {
        kind: SearchKind::Regex,
        query: "^ref.*sh$".into(),
    }))
    .unwrap();
    assert_eq!(flow.view().members[0].record, 2);
}

#[test]
fn allocation_leaves_empty_reserves_and_pins_the_replay() {
    let mut flow = open(data());
    flow.drill(Step::Region(Region::AOnly)).unwrap();
    flow.drill(Step::Allocate(Budget::default())).unwrap();
    let allocations: Vec<_> = flow
        .view()
        .members
        .iter()
        .map(|m| (&flow.dataset().records[m.record].id[..], m.allocation))
        .collect();
    assert_eq!(
        allocations,
        [("a", Some(Pool::General)), ("b", Some(Pool::Unfamiliar))]
    );
    let receipt: Receipt =
        serde_json::from_str(&serde_json::to_string(&flow.receipt()).unwrap()).unwrap();
    assert!(receipt.allocated);
    assert_eq!(receipt.counts.occurrences, Some(1_000_000_006));
    let fresh = Workflow::reopen_with_budget(data(), &receipt, memory()).unwrap();
    assert!(fresh.view().is_final());
    let mut wrong_producer = receipt.clone();
    wrong_producer.c_producer = CProducer::PolicyInvestigateOrReview;
    assert!(Workflow::reopen_with_budget(data(), &wrong_producer, memory()).is_err());
    let mut changed = data();
    changed.records[0].reason.push('!');
    assert!(Workflow::reopen_with_budget(changed, &receipt, memory()).is_err());
    let mut tampered = receipt;
    tampered.result_sha256.clear();
    assert!(Workflow::reopen_with_budget(data(), &tampered, memory()).is_err());
}

#[test]
fn final_work_sets_keep_their_allocation_and_reject_child_branches() {
    let mut flow = open(data());
    let candidate = flow.drill(Step::Region(Region::AOnly)).unwrap();
    let allocation = Step::Allocate(Budget::default());
    let final_id = flow.drill(allocation.clone()).unwrap();
    let receipt = flow.receipt();
    let saved = serde_json::to_value(&receipt).unwrap();
    for step in [
        allocation.clone(),
        Step::Region(Region::Recommended),
        Step::Host(Some("red".into())),
        Step::Hour(Some("2026-11-18T10:00Z".into())),
        Step::Search(Search {
            kind: SearchKind::Literal,
            query: "token".into(),
        }),
    ] {
        assert!(
            flow.drill(step)
                .unwrap_err()
                .contains("Go back to its candidate")
        );
    }
    assert_eq!(serde_json::to_value(flow.receipt()).unwrap(), saved);
    assert_eq!(flow.locations(1).count(), 3);
    let mut malformed = receipt;
    // Even a hidden child whose parent is the final violates the receipt graph.
    // Its active view and result digest still describe the legitimate final.
    malformed.branches.push(Branch {
        parent: final_id,
        step: Step::Region(Region::Recommended),
    });
    let error = Workflow::reopen_with_budget(data(), &malformed, memory())
        .err()
        .unwrap();
    assert!(error.contains("Go back to its candidate"));
    assert!(flow.back());
    assert_eq!(flow.view().id, candidate);
    assert_eq!(flow.drill(allocation).unwrap(), final_id);
    assert_eq!(serde_json::to_value(flow.receipt()).unwrap(), saved);
}

#[test]
fn absent_locations_do_not_create_occurrences_or_suppress_originals() {
    let mut input = data();
    input.occurrences_known = false;
    for record in &mut input.records {
        record.occurrences.clear();
    }
    let mut flow = open(input);
    assert!(flow.view().hosts.is_empty());
    assert!(flow.drill(Step::Host(None)).is_err());
    flow.drill(Step::Region(Region::AOnly)).unwrap();
    assert_eq!(
        flow.view().counts,
        Counts {
            originals: 2,
            occurrences: 0
        }
    );
    assert_eq!(flow.view().regions[&Region::Unknown].originals, 1);
    assert_eq!(flow.receipt().counts.occurrences, None);
}

#[test]
fn full_history_keeps_existing_branches_navigable() {
    let mut flow = open(data());
    for index in 1..MAX_VIEWS {
        flow.goto(0).unwrap();
        let search = Search {
            kind: SearchKind::Literal,
            query: format!("branch {index}"),
        };
        assert_eq!(flow.drill(Step::Search(search)).unwrap(), index);
    }
    assert!(flow.back());
    assert!(flow.drill(Step::Region(Region::Both)).is_err());
    assert_eq!(flow.view().id, 0);
    assert_eq!(
        flow.drill(Step::Search(Search {
            kind: SearchKind::Literal,
            query: "branch 1".into()
        }))
        .unwrap(),
        1
    );
}
