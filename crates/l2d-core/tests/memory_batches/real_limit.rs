//! Remediation round 1 (12.8, 12.9): the limit is kept for real. A limit below what the
//! tool needs is rejected, skipped records count as held memory, short rows carry their
//! fixed cost, and a change states its cause.

use super::*;

// --- Remediation round 1: the limit is kept for real (12.8, 12.9) --------------------------

#[test]
fn a_limit_below_what_the_tool_itself_needs_is_rejected() {
    // The analyst's limit: an unusable option value.
    for limit in [1, 1_000, MIB, BASELINE] {
        let result = MemoryBudget::observe_with(&settings(Some(limit), None), || Ok(8 * GIB));
        match result {
            Err(L2dError::InvalidInput { detail }) => {
                assert!(detail.contains(&format!("{limit} bytes")), "{detail}");
                assert!(detail.contains(&format!("{BASELINE} bytes")), "{detail}");
            }
            other => panic!("limit {limit}: expected invalid input, got {other:?}"),
        }
    }
    // The tool's own limit on a host with too little free memory: a refusal.
    let result = MemoryBudget::observe_with(&MemorySettings::default(), || Ok(2 * BASELINE));
    let message = refusal(result);
    assert!(
        message.contains(&format!("{} bytes", 2 * BASELINE)),
        "{message}"
    );
    assert!(message.contains(&format!("{BASELINE} bytes")), "{message}");
    // One byte more is a budget.
    let budget = fixed(&settings(Some(BASELINE + 1), None), 8 * GIB);
    assert_eq!(budget.limit_bytes(), BASELINE + 1);
}

#[test]
fn skipped_records_count_as_held_memory() {
    let mut dedup = l2d_core::Dedup::new();
    assert_eq!(dedup.held_bytes(), 0);
    for position in 1..=10_000 {
        dedup.skip(
            position,
            "line is not valid JSON: expected value at line 1 column 1",
        );
    }
    let held = dedup.held_bytes();
    // At least the record and its reason text, each time.
    assert!(
        held >= 10_000 * (32 + 57),
        "{held} bytes held for 10,000 skipped records"
    );

    // A source of nothing but skipped records is refused under a limit it cannot fit.
    let mut content = Vec::new();
    for _ in 0..400_000 {
        content.extend_from_slice(b" \n");
    }
    let path = scratch_file("all-skipped.log", &content);
    let mut budget = fixed(&settings(Some(BASELINE + 8 * MIB), None), 8 * GIB);
    let message = refusal(LinesAdapter.read_with(&path, &mut budget));
    assert!(message.contains("rows were completed"), "{message}");
    assert!(message.contains("held"), "{message}");
}

#[test]
fn short_rows_are_planned_with_their_fixed_cost_per_row() {
    let mut content = Vec::new();
    for index in 0..2_000 {
        content.extend_from_slice(format!("{}\n", index % 10).as_bytes());
    }
    let path = scratch_file("one-byte-lines.log", &content);
    let mut budget = fixed(&MemorySettings::default(), 8 * GIB);
    let plan = LinesAdapter.read_with(&path, &mut budget).unwrap().2;
    // Two bytes of source per row; the memory per row is dominated by what every row
    // costs whatever its length.
    assert!(
        plan.bytes_per_row >= 100,
        "{} bytes per row",
        plan.bytes_per_row
    );
}

#[test]
fn a_change_states_what_caused_it() {
    let cause = |plan: &BatchPlan, index: usize| {
        serde_json::to_value(plan.changes[index]).unwrap()["cause"].clone()
    };

    // Free memory below the reserve, then recovered.
    let mut budget = scripted(
        &MemorySettings::default(),
        &[8 * GIB, 8 * GIB, GIB, 8 * GIB],
    );
    let mut plan = budget.plan(10_000_000, 2_000).unwrap();
    for batch in 0..3 {
        budget.next_batch_rows(&mut plan, batch * 1_000).unwrap();
    }
    assert_eq!(cause(&plan, 0), "below_reserve");
    assert_eq!(cause(&plan, 1), "recovered");

    // The batch does not fit the free memory although that is above the reserve
    // (reserve 0): free memory too small.
    let no_reserve = MemorySettings {
        reserve_share: 0.0,
        ..MemorySettings::default()
    };
    let mut budget = scripted(&no_reserve, &[8 * GIB, 8 * GIB, 100 * MIB]);
    let mut plan = budget.plan(10_000_000, 2_000).unwrap();
    budget.next_batch_rows(&mut plan, 0).unwrap();
    assert_eq!(budget.next_batch_rows(&mut plan, 65_536).unwrap(), 32_768);
    assert_eq!(cause(&plan, 0), "free_too_small");

    // Plenty of free memory, but the rows held leave too little of the limit.
    let mut budget = fixed(&MemorySettings::default(), 8 * GIB);
    let mut plan = budget.plan(10_000_000, 2_000).unwrap();
    budget.next_batch_rows(&mut plan, 0).unwrap();
    budget.hold(4 * GIB - BASELINE - 100 * MIB);
    assert_eq!(budget.next_batch_rows(&mut plan, 65_536).unwrap(), 32_768);
    assert_eq!(cause(&plan, 0), "limit_less_held");
    let stored = serde_json::to_value(plan.changes[0]).unwrap();
    assert_eq!(stored["available_bytes"], 100 * MIB);
    assert_eq!(stored["free_bytes"], 8 * GIB);
    let line = plan.to_string();
    assert!(!line.contains('\n'), "{line}");
    assert!(
        line.contains("100.0 MiB left of the memory limit"),
        "the line names the held memory as the cause: {line}"
    );
}
