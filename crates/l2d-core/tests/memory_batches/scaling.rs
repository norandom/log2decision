//! Dynamic scaling (12.7, 12.8, 12.9): the batch halves and doubles with the free
//! memory, stays between the minimum and the first batch, shrinks until it fits, counts
//! held memory, and a minimum batch that stops fitting is refused.

use super::*;

// --- Dynamic scaling (12.7, 12.8, 12.9) ----------------------------------------------------

#[test]
fn the_batch_halves_below_the_reserve_and_doubles_when_memory_has_recovered() {
    // Reserve 2 GiB; recovered means above 4 GiB.
    let mut budget = scripted(
        &MemorySettings::default(),
        &[
            8 * GIB,     // at the start
            8 * GIB,     // batch 1: stays at the maximum
            GIB,         // batch 2: below the reserve, halved
            GIB,         // batch 3: halved again
            3 * GIB,     // batch 4: between reserve and recovery, unchanged
            4 * GIB,     // batch 5: exactly twice the reserve is not above it
            5 * GIB,     // batch 6: recovered, doubled
            8 * GIB,     // batch 7: doubled, back at the maximum
            8 * GIB,     // batch 8: stays at the maximum
            2 * GIB - 1, // batch 9: one byte below the reserve
            2 * GIB,     // batch 10: exactly the reserve is not below it
        ],
    );
    let mut plan = budget.plan(10_000_000, 2_000).unwrap();
    let mut rows_done = 0;
    let mut sizes = Vec::new();
    for _ in 0..10 {
        let rows = budget.next_batch_rows(&mut plan, rows_done).unwrap();
        sizes.push(rows);
        rows_done += rows;
    }
    assert_eq!(
        sizes,
        [
            65_536, 32_768, 16_384, 16_384, 16_384, 32_768, 65_536, 65_536, 32_768, 32_768
        ]
    );
    // What a batch could take: the free memory, or the 4 GiB limit less the baseline.
    let change = |at_row, from_rows, to_rows, free_bytes: u64, cause| BatchChange {
        at_row,
        from_rows,
        to_rows,
        free_bytes,
        available_bytes: free_bytes.min(4 * GIB - BASELINE),
        cause,
    };
    let (fell, rose) = (BatchCause::BelowReserve, BatchCause::Recovered);
    assert_eq!(
        plan.changes,
        [
            change(65_536, 65_536, 32_768, GIB, fell),
            change(98_304, 32_768, 16_384, GIB, fell),
            change(147_456, 16_384, 32_768, 5 * GIB, rose),
            change(180_224, 32_768, 65_536, 8 * GIB, rose),
            change(311_296, 65_536, 32_768, 2 * GIB - 1, fell),
        ]
    );
    assert_eq!(plan.batch_rows, 65_536, "the first batch is not rewritten");
    assert_eq!(plan.min_rows_used, 16_384);
    assert_eq!(plan.max_rows_used, 65_536);
}

#[test]
fn the_batch_never_leaves_the_range_between_minimum_and_first_batch() {
    // Always below the reserve: down to the minimum and no further, as long as it fits.
    let mut budget = scripted(&MemorySettings::default(), &[8 * GIB, GIB]);
    let mut plan = budget.plan(10_000_000, 2_000).unwrap();
    let sizes: Vec<u64> = (0..9)
        .map(|batch| budget.next_batch_rows(&mut plan, batch * 100).unwrap())
        .collect();
    assert_eq!(
        sizes,
        [
            32_768, 16_384, 8_192, 4_096, 2_048, 1_024, 1_024, 1_024, 1_024
        ]
    );
    assert_eq!(plan.changes.len(), 6);
    assert_eq!((plan.min_rows_used, plan.max_rows_used), (1_024, 32_768));

    // Plenty of memory: never above the first batch, here capped by the limit.
    let mut budget = fixed(&MemorySettings::default(), ROOMY);
    let mut plan = budget.plan(10_000_000, 3 * MIB).unwrap();
    for batch in 0..4 {
        assert_eq!(
            budget.next_batch_rows(&mut plan, batch * 1_365).unwrap(),
            1_365
        );
    }
    assert!(plan.changes.is_empty());
    assert_eq!((plan.min_rows_used, plan.max_rows_used), (1_365, 1_365));

    // An analyst's batch size below the usual minimum is neither halved nor doubled.
    let mut budget = scripted(&settings(None, Some(100)), &[8 * GIB, GIB, 8 * GIB]);
    let mut plan = budget.plan(10_000_000, 2_000).unwrap();
    for batch in 0..3 {
        assert_eq!(budget.next_batch_rows(&mut plan, batch * 100).unwrap(), 100);
    }
    assert!(plan.changes.is_empty());
}

#[test]
fn a_batch_larger_than_the_free_memory_shrinks_until_it_fits() {
    // 65,536 rows of 2,000 bytes are 125 MiB. With 40 MiB free only 16,384 rows
    // (31.25 MiB) fit: the batch is cut to that in one step, not by one halving.
    let mut budget = scripted(&MemorySettings::default(), &[8 * GIB, 8 * GIB, 40 * MIB]);
    let mut plan = budget.plan(10_000_000, 2_000).unwrap();
    assert_eq!(budget.next_batch_rows(&mut plan, 0).unwrap(), 65_536);
    assert_eq!(budget.next_batch_rows(&mut plan, 65_536).unwrap(), 16_384);
    assert_eq!(
        plan.changes,
        [BatchChange {
            at_row: 65_536,
            from_rows: 65_536,
            to_rows: 16_384,
            free_bytes: 40 * MIB,
            available_bytes: 40 * MIB,
            cause: BatchCause::FreeTooSmall,
        }]
    );
}

#[test]
fn memory_held_between_batches_counts_against_the_limit() {
    // Limit 4 GiB. With 3.9 GiB held, 0.1 GiB is left for a batch: 32,768 rows of
    // 2,000 bytes (62.5 MiB) fit, 65,536 do not.
    let mut budget = fixed(&MemorySettings::default(), ROOMY);
    let mut plan = budget.plan(10_000_000, 2_000).unwrap();
    assert_eq!(budget.next_batch_rows(&mut plan, 0).unwrap(), 65_536);
    budget.hold(4 * GIB - 100 * MIB);
    assert_eq!(budget.left_bytes(), 100 * MIB);
    assert_eq!(budget.next_batch_rows(&mut plan, 65_536).unwrap(), 32_768);

    // With all of the limit held, nothing fits: refused, naming the held memory.
    budget.hold(4 * GIB - MIB);
    let message = refusal(budget.next_batch_rows(&mut plan, 98_304));
    assert!(message.contains("98304 rows"), "{message}");
    assert!(message.contains("1048576 bytes"), "available: {message}");
    assert!(
        message.contains(&format!("{} bytes", 4 * GIB - MIB)),
        "held: {message}"
    );
}

#[test]
fn a_minimum_batch_that_stops_fitting_mid_run_is_refused_with_the_rows_completed() {
    let mut budget = scripted(&MemorySettings::default(), &[8 * GIB, 8 * GIB, 1_000_000]);
    let mut plan = budget.plan(10_000_000, 2_000).unwrap();
    assert_eq!(budget.next_batch_rows(&mut plan, 0).unwrap(), 65_536);
    // 1,024 rows of 2,000 bytes are 2,048,000 bytes; 1,000,000 are free.
    let message = refusal(budget.next_batch_rows(&mut plan, 65_536));
    for part in ["1024 rows", "2048000 bytes", "1000000 bytes", "65536 rows"] {
        assert!(message.contains(part), "`{part}` missing in: {message}");
    }
    assert!(plan.changes.is_empty(), "a refused batch is not a change");
}
