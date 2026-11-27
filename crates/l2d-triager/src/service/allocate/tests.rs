use super::super::wire;
use super::candidates::score_key;
use super::*;

/// Filling the pools of the largest budget allocates no more than the allocation
/// asks the budget for: every pool offered three times its limit, the widest as
/// wide as the budget.
#[test]
fn filling_the_pools_allocates_no_more_than_its_share() {
    for (total, limits) in [
        (MAX_SLOTS, vec![MAX_SLOTS]),
        (MAX_SLOTS, vec![6_000, 3_000, 1_000]),
        (24, vec![18, 4, 2]),
    ] {
        let widest = *limits.iter().max().unwrap();
        let (slots, peak) = crate::test_heap::measure(|| {
            let mut filler = Filler::new(total, widest);
            let mut row = 0u64;
            for (pool, limit) in limits.iter().enumerate() {
                filler.begin(*limit);
                for _ in 0..3 * limit {
                    row += 1;
                    if filler.is_taken(row) {
                        continue;
                    }
                    filler.offer(Candidate {
                        keys: [row.wrapping_mul(0x9e37_79b9) % 1_000, row, 0],
                        row,
                    });
                }
                filler.end(pool as u32);
            }
            filler.finish()
        });
        let share = Filler::share(total, widest);
        assert!(
            peak <= share,
            "filling {limits:?} allocated {peak} bytes and asks for {share}"
        );
        assert_eq!(slots.0.len() as u64, total);
        assert!(slots.1.windows(2).all(|pair| pair[0].0 < pair[1].0));
    }
}

/// The blocks of a pass are what their share says.
#[test]
fn the_blocks_of_a_pass_allocate_what_they_ask_for() {
    for (sets, scores) in [(1, 0), (8, 3), (wire::MAX_SETS + 1, 8)] {
        let (blocks, peak) = crate::test_heap::measure(|| Blocks::new(sets, scores));
        assert!(
            peak <= Blocks::bytes(sets, scores),
            "{sets} sets, {scores} score tables: {peak} bytes, {} asked",
            Blocks::bytes(sets, scores)
        );
        drop(blocks);
    }
}

#[test]
fn a_score_key_puts_the_highest_score_first_and_none_last() {
    let ordered = [f32::INFINITY, 2.5, 1.0, 0.0, -0.0, -1.0, f32::NEG_INFINITY];
    let mut keys: Vec<u64> = [1.0f32, -1.0, 2.5, 0.0, -0.0]
        .iter()
        .map(|score| score_key(*score))
        .collect();
    keys.sort_unstable();
    let expected: Vec<u64> = [2.5f32, 1.0, 0.0, -0.0, -1.0]
        .iter()
        .map(|score| score_key(*score))
        .collect();
    assert_eq!(keys, expected);
    assert!(score_key(2.5) < score_key(1.0));
    assert_eq!(score_key(f32::NAN), u64::MAX);
    // Infinities are no scores either: they sort last, as a missing one.
    assert_eq!(score_key(ordered[0]), u64::MAX);
    for pair in [1.0f32, 0.5, 0.25].windows(2) {
        assert!(score_key(pair[0]) < score_key(pair[1]));
    }
}

#[test]
fn the_seeded_key_is_the_policys_over_the_record_handle() {
    let mut id = [0u8; 18];
    assert_eq!(record_id_into(0x1_0000_00ff, &mut id), "r-00000001000000ff");
    assert_eq!(
        keys_of(
            &[OrderKey::SeededHash, OrderKey::RecordIdAscending],
            Some(5),
            0x1_0000_00ff,
            &[]
        ),
        [
            l2d_decide::policy::audit_key("r-00000001000000ff", 5),
            0x1_0000_00ff,
            0
        ]
    );
    // Another seed is another order.
    assert_ne!(
        l2d_decide::policy::audit_key("r-00000001000000ff", 5),
        l2d_decide::policy::audit_key("r-00000001000000ff", 6)
    );
    let ((), peak) = crate::test_heap::measure(|| {
        let mut id = [0u8; 18];
        std::hint::black_box(record_id_into(7, &mut id));
    });
    assert_eq!(peak, 0);
}
