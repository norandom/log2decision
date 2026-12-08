//! Section With a calibration, with its banner: logs placed by their label set, the
//! budget beyond it, an endpoint the calibration does not cover, and a calibration that
//! does not fit.

use super::*;

// ---------------------------------------------------------------------------------------
// With a calibration (requirements 11.6, 11.7, 11.9)
// ---------------------------------------------------------------------------------------

#[test]
fn with_a_calibration_logs_are_placed_by_their_label_set() {
    const E: f32 = 0.1;
    let calibrator = synthetic_calibrator(REVISION);
    let population = Population::draw(77, 1_500, Some(40));
    let logs = population.logs();
    let mut scorer = population.scorer();
    let result = run(&logs, &mut scorer, &calibrated(&calibrator, E, None)).unwrap();
    let rows = rows_of(result.frame());
    assert_placed(
        &rows,
        &expected(
            &population.ratios,
            &population.groups,
            Some((&calibrator, E)),
            None,
        ),
    );

    // Each row carries the decision of the calibration: set, p-values and which list
    // each p-value came from.
    let mut sets = [0_u64; 4];
    let (mut good_use, mut bad_use) = (ListUse::default(), ListUse::default());
    for ((row, ratio), group) in rows.iter().zip(&population.ratios).zip(&population.groups) {
        let Some(ratio) = ratio else {
            assert_eq!(
                (&row.label_set, row.p_good, row.p_bad),
                (&None, None, None),
                "an abstention is not given a label set"
            );
            assert_eq!((&row.good_stratum, &row.bad_stratum), (&None, &None));
            continue;
        };
        let decision = calibrator.predict(*ratio, *group, E).unwrap();
        assert_eq!(row.label_set.as_deref(), Some(decision.set.as_str()));
        assert_eq!(
            (row.p_good, row.p_bad),
            (Some(decision.p_good), Some(decision.p_bad))
        );
        let name = |stratum: &Stratum, used: &mut ListUse| match stratum {
            Stratum::Pooled => {
                used.pooled += 1;
                "pooled"
            }
            Stratum::Group(own) => {
                assert_eq!(Some(own.as_str()), *group);
                used.group += 1;
                "group"
            }
        };
        assert_eq!(
            row.good_stratum.as_deref(),
            Some(name(&decision.good_stratum, &mut good_use))
        );
        assert_eq!(
            row.bad_stratum.as_deref(),
            Some(name(&decision.bad_stratum, &mut bad_use))
        );
        sets[match decision.set {
            LabelSet::Good => 0,
            LabelSet::Bad => 1,
            LabelSet::Both => 2,
            LabelSet::Neither => 3,
        }] += 1;
    }
    // The draws put logs in every list, so each rule is exercised.
    assert!(sets.iter().all(|count| *count >= 10), "{sets:?}");

    // Requirement 11.6 in the lists: review is the bad sets, ranked; scored down is the
    // good sets, by calibration; abstained says why.
    let review = rows_of(&result.review().unwrap());
    assert_eq!(review.len() as u64, sets[1]);
    assert!(
        review
            .iter()
            .all(|row| row.label_set.as_deref() == Some("bad"))
    );
    assert!(review.windows(2).all(|pair| pair[0].ratio >= pair[1].ratio));
    let down = rows_of(&result.scored_down().unwrap());
    assert_eq!(down.len() as u64, sets[0]);
    assert!(down.iter().all(|row| {
        row.label_set.as_deref() == Some("good")
            && row.scored_down_by.as_deref() == Some("calibration")
    }));
    assert!(down.windows(2).all(|pair| pair[0].ratio >= pair[1].ratio));
    let abstained = rows_of(&result.abstained().unwrap());
    let reason = |wanted: &str| {
        abstained
            .iter()
            .filter(|row| row.abstain_reason.as_deref() == Some(wanted))
            .count() as u64
    };
    assert_eq!(reason("uncertain"), sets[2]);
    assert_eq!(reason("unlike_calibration"), sets[3]);
    assert!(
        abstained
            .iter()
            .filter(|row| row.abstain_reason.as_deref() == Some("uncertain"))
            .all(|row| row.label_set.as_deref() == Some("both"))
    );
    assert!(
        abstained
            .iter()
            .filter(|row| row.abstain_reason.as_deref() == Some("unlike_calibration"))
            .all(|row| row.label_set.as_deref() == Some("neither"))
    );
    let scorer_abstained = population.ratios.iter().filter(|r| r.is_none()).count() as u64;
    assert!(scorer_abstained >= 10);
    assert_eq!(reason("scorer_abstained"), scorer_abstained);

    // What the result says about the calibration (requirement 11.9, owner decision of
    // 2026-11-12): the note, the error rate, and how many logs used a group's own list
    // and how many the pooled list, per label.
    let used = result
        .calibration()
        .expect("the result names the calibration");
    assert_eq!(used.note, EXCHANGEABILITY_NOTE);
    assert!(used.note.contains("resemble the calibration logs"));
    assert_eq!(used.error_rate, E);
    assert_eq!(used.revision, calibrator.revision());
    assert_eq!(used.held_bytes, calibrator.held_bytes());
    assert_eq!((used.good, used.bad), (good_use, bad_use));
    assert_eq!(
        [used.set_good, used.set_bad, used.set_both, used.set_neither],
        sets
    );
    let judged = 1_500 - scorer_abstained;
    assert_eq!(used.good.group + used.good.pooled, judged);
    assert_eq!(used.bad.group + used.bad.pooled, judged);
    // `/c` has a list of its own for good only, so more logs use a group list for good.
    assert!(used.good.group > used.bad.group && used.bad.group > 0);
    assert!(used.good.pooled > 0);
    let counts = result.counts();
    assert_eq!(
        (
            counts.review,
            counts.scored_down_by_calibration,
            counts.scored_down_by_budget,
            counts.uncertain,
            counts.unlike_calibration,
            counts.scorer_abstained
        ),
        (sets[1], sets[0], 0, sets[2], sets[3], scorer_abstained)
    );
}

#[test]
fn beyond_the_budget_logs_are_scored_down_by_the_budget_only_and_each_says_which_applied() {
    const E: f32 = 0.1;
    let calibrator = synthetic_calibrator(REVISION);
    let population = Population::draw(78, 800, None);
    let logs = population.logs();
    let mut scorer = population.scorer();
    let unlimited = run(&logs, &mut scorer, &calibrated(&calibrator, E, None)).unwrap();
    let bad_sets = unlimited.counts().review;
    assert!(bad_sets > 50, "{bad_sets} logs have the set bad");

    for review_budget in [0, 10, bad_sets - 1, bad_sets, bad_sets + 100] {
        let mut scorer = population.scorer();
        let result = run(
            &logs,
            &mut scorer,
            &calibrated(&calibrator, E, Some(review_budget)),
        )
        .unwrap();
        assert_placed(
            &rows_of(result.frame()),
            &expected(
                &population.ratios,
                &population.groups,
                Some((&calibrator, E)),
                Some(review_budget),
            ),
        );
        let in_review = review_budget.min(bad_sets);
        let counts = result.counts();
        assert_eq!(counts.review, in_review);
        assert_eq!(counts.scored_down_by_budget, bad_sets - in_review);
        // The budget counts the review ranking only: what calibration scored down and
        // what is abstained on stays where it was.
        assert_eq!(
            counts.scored_down_by_calibration,
            unlimited.counts().scored_down_by_calibration
        );
        assert_eq!(counts.abstained(), unlimited.counts().abstained());

        // Requirement 11.7: every scored-down log says which applied. The budget's are
        // listed first, in rank order, and their label set is bad; the calibration's
        // follow and their label set is good.
        let down = rows_of(&result.scored_down().unwrap());
        let by_budget = (bad_sets - in_review) as usize;
        for (place, row) in down.iter().enumerate() {
            if place < by_budget {
                assert_eq!(row.scored_down_by.as_deref(), Some("budget_only"));
                assert_eq!(row.label_set.as_deref(), Some("bad"));
                assert_eq!(row.rank, Some((in_review + place as u64 + 1) as u32));
            } else {
                assert_eq!(row.scored_down_by.as_deref(), Some("calibration"));
                assert_eq!(row.label_set.as_deref(), Some("good"));
                assert_eq!(row.rank, None);
            }
        }
    }
}

#[test]
fn a_log_of_an_endpoint_the_calibration_does_not_cover_is_placed_like_any_other() {
    const E: f32 = 0.1;
    let calibrator = synthetic_calibrator(REVISION);
    // The same ratio on a calibrated endpoint, an endpoint never calibrated, and
    // without a group.
    let logs = logs_of(&[
        ("covered low", Label::Unknown, Some("/a")),
        ("uncovered low", Label::Unknown, Some("/never-calibrated")),
        ("no group low", Label::Unknown, None),
        ("covered high", Label::Unknown, Some("/a")),
        ("uncovered high", Label::Unknown, Some("/never-calibrated")),
        ("no group high", Label::Unknown, None),
    ]);
    let ratios = [
        Some(0.125),
        Some(0.125),
        Some(0.125),
        Some(0.875),
        Some(0.875),
        Some(0.875),
    ];
    let scripted: Vec<(&str, Option<f32>)> = [
        "covered low",
        "uncovered low",
        "no group low",
        "covered high",
        "uncovered high",
        "no group high",
    ]
    .into_iter()
    .zip(ratios)
    .collect();
    let mut scorer = Scripted::baseline(&scripted);
    let result = run(&logs, &mut scorer, &calibrated(&calibrator, E, None)).unwrap();
    let rows = rows_of(result.frame());
    let groups = [
        Some("/a"),
        Some("/never-calibrated"),
        None,
        Some("/a"),
        Some("/never-calibrated"),
        None,
    ];
    assert_placed(
        &rows,
        &expected(&ratios, &groups, Some((&calibrator, E)), None),
    );
    // The uncovered endpoint is judged on the pooled lists, exactly as a log without a
    // group is, and lands where that log lands.
    for (uncovered, no_group) in [(1, 2), (4, 5)] {
        assert_eq!(rows[uncovered].good_stratum.as_deref(), Some("pooled"));
        assert_eq!(rows[uncovered].bad_stratum.as_deref(), Some("pooled"));
        assert_eq!(rows[uncovered].list, rows[no_group].list);
        assert_eq!(rows[uncovered].label_set, rows[no_group].label_set);
        assert_eq!(
            (rows[uncovered].p_good, rows[uncovered].p_bad),
            (rows[no_group].p_good, rows[no_group].p_bad)
        );
    }
    assert_eq!(rows[0].good_stratum.as_deref(), Some("group"));
    // The low ratio is scored down by calibration and the high one ranked for review,
    // on the uncovered endpoint as elsewhere.
    assert_eq!(rows[1].list, "scored_down");
    assert_eq!(rows[4].list, "review");
    let used = result.calibration().unwrap();
    assert_eq!(
        used.good,
        ListUse {
            group: 2,
            pooled: 4
        }
    );
    assert_eq!(
        used.bad,
        ListUse {
            group: 2,
            pooled: 4
        }
    );
}

#[test]
fn a_calibration_that_does_not_fit_is_refused_before_anything_is_scored() {
    let population = Population::draw(5, 20, None);
    let logs = population.logs();

    // Made for another revision of the scorer.
    let other = synthetic_calibrator(OTHER_REVISION);
    let mut scorer = population.scorer();
    let error = run(&logs, &mut scorer, &calibrated(&other, 0.1, None)).unwrap_err();
    assert!(
        matches!(
            &error,
            TriageError::Calibration(CalibrationError::OtherScorer { .. })
        ),
        "{error:?}"
    );
    assert_eq!(L2dError::from(error).exit_code(), 4);
    assert!(scorer.batches.is_empty(), "nothing was scored");

    // The calibration judges the primary scorer, whichever else scores.
    let calibrator = synthetic_calibrator(REVISION);
    let mut neighbour = Scripted::new(ScorerKind::Neighbour, &[]);
    let mut baseline = population.scorer();
    let settings = TriageSettings {
        primary: ScorerKind::Neighbour,
        ..calibrated(&calibrator, 0.1, None)
    };
    let error = triage_with(
        &logs,
        &mut [&mut baseline, &mut neighbour],
        &settings,
        &mut budget(),
    )
    .unwrap_err();
    assert!(
        matches!(
            &error,
            TriageError::Calibration(CalibrationError::OtherScorer { kind, .. }) if *kind == "neighbour"
        ),
        "{error:?}"
    );

    // An error rate the calibration does not support (the shortest list holds 150 logs,
    // so nothing below 1/151), and one that is not an error rate.
    for (error_rate, exit) in [(0.001_f32, 4), (0.0, 2), (1.0, 2), (f32::NAN, 2)] {
        let mut scorer = population.scorer();
        let error = run(
            &logs,
            &mut scorer,
            &calibrated(&calibrator, error_rate, None),
        )
        .unwrap_err();
        match &error {
            TriageError::Calibration(CalibrationError::TooFewLogs { .. }) => assert_eq!(exit, 4),
            TriageError::Calibration(CalibrationError::InvalidErrorRate { .. }) => {
                assert_eq!(exit, 2)
            }
            other => panic!("error rate {error_rate}: {other:?}"),
        }
        assert_eq!(L2dError::from(error).exit_code(), exit);
        assert!(scorer.batches.is_empty(), "nothing was scored");
    }
}
