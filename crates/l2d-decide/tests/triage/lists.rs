//! Sections Names and Ranking, ties, budget, abstention, with their banners: the fixed
//! names of lists and reasons, ranking by ratio with ties in input order, the review
//! budget, abstentions listed apart, and an empty set of logs.

use super::*;

// ---------------------------------------------------------------------------------------
// Names
// ---------------------------------------------------------------------------------------

#[test]
fn lists_and_reasons_have_fixed_names() {
    assert_eq!(TriageList::Review.as_str(), "review");
    assert_eq!(TriageList::ScoredDown.as_str(), "scored_down");
    assert_eq!(TriageList::Abstained.as_str(), "abstained");
    assert_eq!(AbstainReason::ScorerAbstained.as_str(), "scorer_abstained");
    assert_eq!(AbstainReason::Uncertain.as_str(), "uncertain");
    assert_eq!(
        AbstainReason::UnlikeCalibration.as_str(),
        "unlike_calibration"
    );
    assert_eq!(ScoredDownBy::Calibration.as_str(), "calibration");
    assert_eq!(ScoredDownBy::BudgetOnly.as_str(), "budget_only");
    assert_eq!(
        serde_json::to_string(&AbstainReason::UnlikeCalibration).unwrap(),
        "\"unlike_calibration\""
    );
    assert_eq!(
        serde_json::to_string(&ScoredDownBy::BudgetOnly).unwrap(),
        "\"budget_only\""
    );
}

// ---------------------------------------------------------------------------------------
// Ranking, ties, budget, abstention (requirements 6.4, 6.5, 6.6)
// ---------------------------------------------------------------------------------------

#[test]
fn without_a_budget_every_scored_log_is_ranked_for_review_highest_ratio_first() {
    let logs = logs_of(&[
        ("a", Label::Unknown, None),
        ("b", Label::Good, Some("/x")),
        ("c", Label::Bad, None),
        ("d", Label::Unknown, Some("/y")),
    ]);
    let mut scorer = Scripted::baseline(&[
        ("a", Some(0.25)),
        ("b", Some(0.75)),
        ("c", Some(1.0)),
        ("d", Some(0.0)),
    ]);
    let result = run(&logs, &mut scorer, &plain(ScorerKind::Baseline, None)).unwrap();

    // The triage frame has one row per log, in the order of the logs frame, and starts
    // with the columns of the logs frame.
    let frame = result.frame();
    assert_eq!(texts_of(frame), ["a", "b", "c", "d"]);
    let names: Vec<&str> = frame
        .get_column_names()
        .into_iter()
        .map(|name| name.as_str())
        .collect();
    assert_eq!(
        names,
        [
            "text",
            "label",
            "group",
            "first_position",
            "occurrences",
            "scorer",
            "ratio",
            "abstained",
            "list",
            "rank",
            "scored_down_by",
            "abstain_reason",
            "label_set",
            "p_good",
            "p_bad",
            "good_stratum",
            "bad_stratum",
            "text_bytes",
        ]
    );
    for name in ["text", "label", "group", "first_position", "occurrences"] {
        assert!(
            frame
                .column(name)
                .unwrap()
                .as_materialized_series()
                .equals_missing(logs.frame().column(name).unwrap().as_materialized_series()),
            "column '{name}' is the logs frame's"
        );
    }

    let rows = rows_of(frame);
    let ranks: Vec<Option<u32>> = rows.iter().map(|row| row.rank).collect();
    assert_eq!(ranks, [Some(3), Some(2), Some(1), Some(4)]);
    for row in &rows {
        assert_eq!(row.list, "review");
        assert_eq!(row.scorer, "baseline", "requirement 6.6");
        assert!(!row.abstained);
        assert_eq!(row.scored_down_by, None);
        assert_eq!(row.abstain_reason, None);
        // Without a calibration there is no label set.
        assert_eq!((&row.label_set, row.p_good, row.p_bad), (&None, None, None));
        assert_eq!((&row.good_stratum, &row.bad_stratum), (&None, &None));
    }
    let ratios: Vec<Option<f32>> = rows.iter().map(|row| row.ratio).collect();
    assert_eq!(ratios, [Some(0.25), Some(0.75), Some(1.0), Some(0.0)]);

    // The review list is the ranking; the other lists are empty.
    assert_eq!(texts_of(&result.review().unwrap()), ["c", "b", "a", "d"]);
    assert_eq!(result.scored_down().unwrap().height(), 0);
    assert_eq!(result.abstained().unwrap().height(), 0);
    assert_eq!(result.primary(), ScorerKind::Baseline);
    assert_eq!(result.scorers(), [ScorerKind::Baseline]);
    assert_eq!(result.review_budget(), None);
    assert!(result.calibration().is_none());
    let counts = result.counts();
    assert_eq!((counts.logs, counts.review), (4, 4));
    assert_eq!((counts.scored_down(), counts.abstained()), (0, 0));
}

#[test]
fn equal_ratios_keep_the_order_of_the_logs_frame() {
    let logs = logs_of(&[
        ("first", Label::Unknown, None),
        ("second", Label::Unknown, None),
        ("third", Label::Unknown, None),
        ("fourth", Label::Unknown, None),
        ("fifth", Label::Unknown, None),
        ("sixth", Label::Unknown, None),
    ]);
    let scripted = [
        ("first", Some(0.5)),
        ("second", Some(0.0)),
        ("third", Some(0.5)),
        ("fourth", Some(0.75)),
        // The two zeros are one ratio.
        ("fifth", Some(-0.0)),
        ("sixth", Some(0.5)),
    ];
    let mut scorer = Scripted::baseline(&scripted);
    let result = run(&logs, &mut scorer, &plain(ScorerKind::Baseline, None)).unwrap();
    assert_eq!(
        texts_of(&result.review().unwrap()),
        ["fourth", "first", "third", "sixth", "second", "fifth"]
    );

    // The same logs the other way round: the tied ones change places with the input.
    let reversed: Vec<Log<'_>> = ["sixth", "fifth", "fourth", "third", "second", "first"]
        .into_iter()
        .map(|text| (text, Label::Unknown, None))
        .collect();
    let mut scorer = Scripted::baseline(&scripted);
    let result = run(
        &logs_of(&reversed),
        &mut scorer,
        &plain(ScorerKind::Baseline, None),
    )
    .unwrap();
    assert_eq!(
        texts_of(&result.review().unwrap()),
        ["fourth", "sixth", "third", "first", "fifth", "second"]
    );

    // A tie at the budget is cut by the same rule: the earlier log goes to review.
    let mut scorer = Scripted::baseline(&scripted);
    let result = run(&logs, &mut scorer, &plain(ScorerKind::Baseline, Some(2))).unwrap();
    assert_eq!(texts_of(&result.review().unwrap()), ["fourth", "first"]);
    assert_eq!(
        texts_of(&result.scored_down().unwrap()),
        ["third", "sixth", "second", "fifth"]
    );
}

#[test]
fn the_budget_sends_the_top_logs_to_review_and_marks_the_rest_scored_down() {
    let population = Population::draw(11, 200, None);
    let logs = population.logs();
    for review_budget in [0, 1, 37, 199, 200, 201, u64::MAX] {
        let mut scorer = population.scorer();
        let result = run(
            &logs,
            &mut scorer,
            &plain(ScorerKind::Baseline, Some(review_budget)),
        )
        .unwrap();
        let rows = rows_of(result.frame());
        assert_placed(
            &rows,
            &expected(
                &population.ratios,
                &population.groups,
                None,
                Some(review_budget),
            ),
        );
        let in_review = review_budget.min(200);
        let counts = result.counts();
        assert_eq!(counts.review, in_review, "budget {review_budget}");
        assert_eq!(counts.scored_down_by_budget, 200 - in_review);
        assert_eq!(counts.scored_down_by_calibration, 0);
        assert_eq!(counts.abstained(), 0);
        assert_eq!(result.review_budget(), Some(review_budget));

        // Requirement 6.5: the review list holds the highest ratios, in order; every
        // other log is marked scored down, and only the budget did it.
        let review = rows_of(&result.review().unwrap());
        assert_eq!(review.len() as u64, in_review);
        assert!(
            review
                .windows(2)
                .all(|pair| pair[0].ratio >= pair[1].ratio && pair[0].rank < pair[1].rank)
        );
        let down = rows_of(&result.scored_down().unwrap());
        assert_eq!(down.len() as u64, 200 - in_review);
        assert!(
            down.iter()
                .all(|row| row.scored_down_by.as_deref() == Some("budget_only"))
        );
        assert!(down.windows(2).all(|pair| pair[0].rank < pair[1].rank));
        if let (Some(last), Some(first)) = (review.last(), down.first()) {
            assert!(last.ratio >= first.ratio);
        }
    }
}

#[test]
fn logs_the_scorer_abstained_on_are_listed_separately_and_take_none_of_the_budget() {
    let logs = logs_of(&[
        ("a", Label::Unknown, None),
        ("b", Label::Unknown, None),
        ("c", Label::Unknown, None),
        ("d", Label::Unknown, None),
        ("e", Label::Unknown, None),
    ]);
    let mut scorer = Scripted::new(
        ScorerKind::Neighbour,
        &[
            ("a", None),
            ("b", Some(0.25)),
            ("c", Some(0.75)),
            ("d", None),
            ("e", Some(0.5)),
        ],
    );
    let result = run(&logs, &mut scorer, &plain(ScorerKind::Neighbour, Some(2))).unwrap();
    assert_eq!(texts_of(&result.review().unwrap()), ["c", "e"]);
    assert_eq!(texts_of(&result.scored_down().unwrap()), ["b"]);
    // In the order of the logs frame.
    assert_eq!(texts_of(&result.abstained().unwrap()), ["a", "d"]);
    for row in rows_of(&result.abstained().unwrap()) {
        assert!(row.abstained);
        assert_eq!(row.ratio, None, "an abstention has no ratio");
        assert_eq!(row.rank, None);
        assert_eq!(row.abstain_reason.as_deref(), Some("scorer_abstained"));
        assert_eq!(row.scored_down_by, None);
        assert_eq!(row.scorer, "neighbour");
    }
    let counts = result.counts();
    assert_eq!(counts.scorer_abstained, 2);
    assert_eq!((counts.review, counts.scored_down_by_budget), (2, 1));
}

#[test]
fn an_empty_set_of_logs_gives_three_empty_lists() {
    let logs = LogsFrame::empty();
    let mut scorer = Scripted::baseline(&[]);
    let result = run(&logs, &mut scorer, &plain(ScorerKind::Baseline, Some(3))).unwrap();
    assert_eq!(result.frame().height(), 0);
    assert_eq!(result.counts().logs, 0);
    assert_eq!(result.review().unwrap().height(), 0);
    assert_eq!(result.scored_down().unwrap().height(), 0);
    assert_eq!(result.abstained().unwrap().height(), 0);
    assert!(result.frame().column("list").is_ok());
}
