//! Section Repeats and batches, memory, with its banner: the same result whatever the
//! batch size and on repeat, what triage counts against the memory limit, a budget
//! already over it, and a budget of the host.

use super::*;

// ---------------------------------------------------------------------------------------
// Repeats and batches (requirements 11.10, 12.6), memory (12.4, 12.9)
// ---------------------------------------------------------------------------------------

#[test]
fn the_result_is_the_same_whatever_the_batch_size_and_on_repeat() {
    const E: f32 = 0.1;
    let calibrator = synthetic_calibrator(REVISION);
    let population = Population::draw(99, 2_500, Some(30));
    let logs = population.logs();
    for settings in [
        plain(ScorerKind::Baseline, Some(100)),
        calibrated(&calibrator, E, Some(100)),
    ] {
        let mut scorer = population.scorer();
        let whole = triage_with(&logs, &mut [&mut scorer], &settings, &mut budget()).unwrap();
        assert_eq!(scorer.batches, [2_500], "one batch by default");

        for batch_rows in [1_u64, 7, 64, 1_024, 2_499, 2_500, 100_000] {
            let mut scorer = population.scorer();
            let mut budget = budget_of(None, Some(batch_rows));
            let result = triage_with(&logs, &mut [&mut scorer], &settings, &mut budget).unwrap();
            assert!(
                result.frame().equals_missing(whole.frame()),
                "batches of {batch_rows} rows give another triage frame"
            );
            assert_eq!(result.counts(), whole.counts());
            assert_eq!(result.calibration(), whole.calibration());
            for (list, other) in [
                (result.review(), whole.review()),
                (result.scored_down(), whole.scored_down()),
                (result.abstained(), whole.abstained()),
            ] {
                assert!(list.unwrap().equals_missing(&other.unwrap()));
            }
            // The logs really went through in batches of that size.
            let size = batch_rows.min(2_500) as usize;
            assert_eq!(scorer.batches.iter().sum::<usize>(), 2_500);
            assert!(
                scorer.batches[..scorer.batches.len() - 1]
                    .iter()
                    .all(|rows| *rows == size),
                "batches of {batch_rows}: {:?}",
                &scorer.batches[..scorer.batches.len().min(5)]
            );
            assert_eq!(scorer.batches.len(), 2_500_usize.div_ceil(size));
            // Requirement 12.3: the plan the batches followed is in the result.
            assert_eq!(result.plan().batch_rows, batch_rows);
            assert_eq!(result.plan().bytes_per_row, 100);
        }

        // Requirement 11.10: the same again.
        let mut scorer = population.scorer();
        let again = triage_with(&logs, &mut [&mut scorer], &settings, &mut budget()).unwrap();
        assert!(again.frame().equals_missing(whole.frame()));
    }
}

#[test]
fn triage_counts_its_result_its_scorers_and_the_calibration_against_the_memory_limit() {
    const E: f32 = 0.1;
    let calibrator = synthetic_calibrator(REVISION);
    assert!(
        calibrator.held_bytes() >= 8 * 1_640,
        "a calibration whose lists hold 1,640 values keeps {} bytes",
        calibrator.held_bytes()
    );
    let population = Population::draw(123, 3_000, None);
    let logs = population.logs();

    // What triage holds is stated in its result: the calibration is part of it.
    let mut budget = budget();
    let left_before = budget.left_bytes();
    let mut scorer = population.scorer();
    let without = triage_with(
        &logs,
        &mut [&mut scorer],
        &plain(ScorerKind::Baseline, None),
        &mut budget,
    )
    .unwrap();
    let mut scorer = population.scorer();
    let with = triage_with(
        &logs,
        &mut [&mut scorer],
        &calibrated(&calibrator, E, None),
        &mut budget,
    )
    .unwrap();
    assert_eq!(
        with.held_bytes(),
        without.held_bytes() + calibrator.held_bytes()
    );
    // The scripted scorer asks for 1,000 bytes whatever the batch, 100 per row of a
    // batch and 4 per log for its evidence.
    assert!(without.held_bytes() >= 1_000 + 3_000 * 4);
    assert_eq!(without.plan().bytes_per_row, 100);
    // Triage gives back what it held: the caller's budget is as before.
    assert_eq!(budget.left_bytes(), left_before);

    // What the caller holds already stays counted, and is still held afterwards.
    let mut budget = budget_of(Some(64 * MIB), None);
    budget.hold(10 * MIB);
    let left_before = budget.left_bytes();
    let mut scorer = population.scorer();
    triage_with(
        &logs,
        &mut [&mut scorer],
        &calibrated(&calibrator, E, None),
        &mut budget,
    )
    .unwrap();
    assert_eq!(budget.left_bytes(), left_before);

    // A limit that leaves less than triage holds: refused before anything is scored,
    // with the bytes needed and the bytes left, and the budget as before.
    let needs = with.held_bytes();
    let mut budget = budget_of(Some(64 * MIB), None);
    budget.hold(32 * MIB - needs + 1);
    let left = budget.left_bytes();
    assert_eq!(left, needs - 1);
    let mut scorer = population.scorer();
    let error = triage_with(
        &logs,
        &mut [&mut scorer],
        &calibrated(&calibrator, E, None),
        &mut budget,
    )
    .unwrap_err();
    match &error {
        TriageError::Memory(L2dError::Refused { reason }) => {
            assert!(reason.contains(&format!("{needs} bytes")), "{reason}");
            assert!(reason.contains(&format!("{left} bytes")), "{reason}");
            assert!(
                reason.contains(&format!("{} bytes", 64 * MIB)),
                "the limit is named: {reason}"
            );
            assert!(
                reason.contains(&format!("{} bytes", calibrator.held_bytes())),
                "the calibration's share is named: {reason}"
            );
        }
        other => panic!("expected a memory refusal, got {other:?}"),
    }
    assert_eq!(L2dError::from(error).exit_code(), 4);
    assert!(scorer.batches.is_empty(), "nothing was scored");
    assert_eq!(budget.left_bytes(), left);
    // One byte more is enough for what is held, though not yet for a batch.
    budget.hold(32 * MIB - needs);
    let mut scorer = population.scorer();
    let error = triage_with(
        &logs,
        &mut [&mut scorer],
        &calibrated(&calibrator, E, None),
        &mut budget,
    )
    .unwrap_err();
    assert!(
        matches!(&error, TriageError::Memory(L2dError::Refused { reason }) if reason.contains("smallest batch")),
        "{error:?}"
    );
    assert!(scorer.batches.is_empty());
    assert_eq!(budget.left_bytes(), needs, "the budget is as before");
}

/// Review of task 1.10: triage rebuilt what the caller held from what was left, so a
/// budget that held more than its limit leaves came back holding exactly the limit.
#[test]
fn a_budget_that_already_holds_more_than_the_limit_leaves_comes_back_as_it_was() {
    let mut budget = budget_of(Some(64 * MIB), None);
    // 32 MiB are usable; the caller holds 40.
    budget.hold(40 * MIB);
    assert!(budget.require_held(0).is_err());
    assert_eq!(budget.left_bytes(), 0);

    // A scorer that costs nothing on no logs: nothing stands in the way of the run.
    let mut scorer = Scripted::baseline(&[]);
    scorer.cost = ScoringCost::default();
    let result = triage_with(
        &LogsFrame::empty(),
        &mut [&mut scorer],
        &plain(ScorerKind::Baseline, None),
        &mut budget,
    );
    assert!(result.is_ok(), "{result:?}");
    assert!(
        budget.require_held(0).is_err(),
        "the budget no longer holds what the caller held"
    );
    assert_eq!(budget.held_bytes(), 40 * MIB);

    // And after a refusal.
    let population = Population::draw(8, 50, None);
    let mut scorer = population.scorer();
    let result = triage_with(
        &population.logs(),
        &mut [&mut scorer],
        &plain(ScorerKind::Baseline, None),
        &mut budget,
    );
    assert!(matches!(result, Err(TriageError::Memory(_))), "{result:?}");
    assert!(budget.require_held(0).is_err());
    assert_eq!(budget.held_bytes(), 40 * MIB);
}

#[test]
fn triage_without_a_budget_of_its_own_observes_the_host() {
    let logs = logs_of(&[("a", Label::Unknown, None), ("b", Label::Unknown, None)]);
    let mut scorer = Scripted::baseline(&[("a", Some(0.25)), ("b", Some(0.5))]);
    let result = triage(
        &logs,
        &mut [&mut scorer],
        &plain(ScorerKind::Baseline, Some(1)),
    )
    .unwrap();
    assert_eq!(texts_of(&result.review().unwrap()), ["b"]);
    assert!(result.plan().free_bytes > 0);
}
