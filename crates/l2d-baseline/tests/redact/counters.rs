//! Tests of section Proposals, whose banner is in `proposals.rs`, with
//! `synthetic_lines` and `mark_lines`, which only the first test names: bounded
//! counters give the exact proposals or are refused with the figures, and counters that
//! do not fit the memory limit are refused before counting.

use super::*;

/// A synthetic input whose rare fragments overflow small counters: 1,000 logs, every
/// other one marked, five endpoints, a user name and a number that differ in each log.
fn synthetic_lines() -> Vec<String> {
    (0..1000u64)
        .map(|i| {
            let attack = if i % 2 == 0 { "%27+OR+1%3D1" } else { "ok" };
            format!(
                "GET http://shop.example:9090/app/page{}.jsp?user=u{i}&t={}&q={attack}",
                i % 5,
                (i * 7919) % 100_003
            )
        })
        .collect()
}

fn mark_lines(path: &Path, budget: &mut MemoryBudget) -> (MarkSet, LogsFrame, InputSummary) {
    let (logs, summary, _) = LinesAdapter.read_with(path, budget).unwrap();
    let set = MarkSet::mark(
        "or-one",
        Label::Bad,
        MarkQuery::Phrase {
            phrase: "%27+OR+1%3D1".into(),
        },
        &logs,
        &summary,
        budget,
    )
    .unwrap();
    assert_eq!(set.count(), 500);
    (set, logs, summary)
}

#[test]
fn bounded_counters_give_the_exact_proposals_or_are_refused_with_the_figures() {
    let scratch = Scratch::new("counters");
    let path = scratch.lines("synthetic.log", &synthetic_lines());
    let mut budget = budget();
    let (set, logs, summary) = mark_lines(&path, &mut budget);

    let roomy = propose_file(
        &set,
        &logs,
        &summary,
        &mut budget,
        &RedactionSettings::default(),
    );
    assert_eq!(
        roomy.dropped, 0,
        "the default counters do not overflow here"
    );
    assert_eq!(roomy.min_marked, 25);
    let expected = table(&roomy);
    assert!(roomy.get("shop.example:9090").is_some());
    for page in 0..5 {
        let path = format!("/app/page{page}.jsp");
        let proposal = roomy.get(&path).expect("every endpoint path");
        assert_eq!((proposal.marked, proposal.unmarked), (100, 100), "{path}");
    }
    // Neither the attack nor the user names nor the numbers.
    assert!(roomy.get("%27+OR+1%3D1").is_none());
    assert!(roomy.get("u0").is_none());

    // Small counters drop counts of the rare fragments, but less than a proposal needs:
    // the proposals are the same.
    let small = RedactionSettings {
        counter_slots: 256,
        ..RedactionSettings::default()
    };
    let bounded = propose_file(&set, &logs, &summary, &mut budget, &small);
    assert!(bounded.dropped > 0, "the counters overflowed");
    assert!(bounded.dropped < bounded.min_marked);
    assert_eq!(table(&bounded), expected);
    assert!(bounded.counters_bytes < roomy.counters_bytes);

    // Counters too small to be sure of every fragment that qualifies: refused.
    let tiny = RedactionSettings {
        counter_slots: 4,
        ..RedactionSettings::default()
    };
    let error = propose_redactions(
        &set,
        RedactionInput::File {
            logs: &logs,
            summary: &summary,
        },
        &tiny,
        &mut budget,
    )
    .unwrap_err();
    let L2dError::Refused { reason } = &error else {
        panic!("expected Refused, got {error:?}");
    };
    assert!(reason.contains("4 slots"), "{reason}");
    assert!(reason.contains("25 marked logs"), "{reason}");
}

#[test]
fn counters_that_do_not_fit_the_memory_limit_are_refused_before_counting() {
    let (set, logs, summary, _) = mark_fixture(SQL_INJECTION);
    let settings = MemorySettings {
        memory_limit_bytes: Some(l2d_core::memory::PROCESS_BASELINE_BYTES + 1024 * 1024),
        ..MemorySettings::default()
    };
    let mut tight = MemoryBudget::observe_with(&settings, || Ok(8 * GIB)).unwrap();
    let error = propose_redactions(
        &set,
        RedactionInput::File {
            logs: &logs,
            summary: &summary,
        },
        &RedactionSettings::default(),
        &mut tight,
    )
    .unwrap_err();
    let L2dError::Refused { reason } = &error else {
        panic!("expected Refused, got {error:?}");
    };
    assert!(reason.contains("counters"), "{reason}");
    assert!(reason.contains("1.0 MiB (1048576 bytes)"), "{reason}");
    assert!(reason.contains("nothing was counted"), "{reason}");
    assert_eq!(tight.held_bytes(), 0);
    // Smaller counters fit.
    let small = RedactionSettings {
        counter_slots: 512,
        max_fragment_bytes: 64,
        ..RedactionSettings::default()
    };
    let proposals = propose_redactions(
        &set,
        RedactionInput::File {
            logs: &logs,
            summary: &summary,
        },
        &small,
        &mut tight,
    )
    .unwrap();
    assert!(proposals.get(HOST).is_some());
    assert!(proposals.counters_bytes <= 1024 * 1024);
}
