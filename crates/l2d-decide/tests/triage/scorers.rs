//! Section Several scorers, with its banner: every scorer is named and the primary one
//! ranks, and scorers that cannot be used or break the contract of the scores frame are
//! refused.

use super::*;

// ---------------------------------------------------------------------------------------
// Several scorers (requirement 6.6)
// ---------------------------------------------------------------------------------------

#[test]
fn every_scorer_is_named_and_the_primary_one_ranks() {
    let logs = logs_of(&[
        ("a", Label::Unknown, None),
        ("b", Label::Unknown, None),
        ("c", Label::Unknown, None),
    ]);
    let baseline = [("a", Some(0.25)), ("b", Some(0.5)), ("c", Some(0.75))];
    let neighbour = [("a", Some(1.0)), ("b", None), ("c", Some(0.0))];
    for primary in [ScorerKind::Baseline, ScorerKind::Neighbour] {
        let mut first = Scripted::baseline(&baseline);
        let mut second = Scripted::new(ScorerKind::Neighbour, &neighbour);
        let result = triage_with(
            &logs,
            &mut [&mut first, &mut second],
            &plain(primary, None),
            &mut budget(),
        )
        .unwrap();
        assert_eq!(result.primary(), primary);
        assert_eq!(
            result.scorers(),
            [ScorerKind::Baseline, ScorerKind::Neighbour]
        );
        let rows = rows_of(result.frame());
        assert!(rows.iter().all(|row| row.scorer == primary.as_str()));
        let other = |name: &str| -> Vec<Option<f32>> {
            result
                .frame()
                .column(name)
                .unwrap_or_else(|_| panic!("the frame has '{name}'"))
                .f32()
                .unwrap()
                .iter()
                .collect()
        };
        if primary == ScorerKind::Baseline {
            assert_eq!(texts_of(&result.review().unwrap()), ["c", "b", "a"]);
            assert_eq!(other("ratio_neighbour"), [Some(1.0), None, Some(0.0)]);
            assert!(result.frame().column("ratio_baseline").is_err());
            assert_eq!(result.counts().abstained(), 0);
        } else {
            assert_eq!(texts_of(&result.review().unwrap()), ["a", "c"]);
            assert_eq!(texts_of(&result.abstained().unwrap()), ["b"]);
            assert_eq!(other("ratio_baseline"), [Some(0.25), Some(0.5), Some(0.75)]);
            assert!(result.frame().column("ratio_neighbour").is_err());
        }
    }
}

#[test]
fn scorers_that_cannot_be_used_as_asked_are_refused_before_anything_is_scored() {
    let logs = logs_of(&[("a", Label::Unknown, None)]);
    let ratios = [("a", Some(0.5))];

    let error = triage_with(
        &logs,
        &mut [],
        &plain(ScorerKind::Baseline, None),
        &mut budget(),
    )
    .unwrap_err();
    assert!(
        matches!(error, TriageError::InvalidScorers { .. }),
        "{error:?}"
    );
    assert_eq!(L2dError::from(error).exit_code(), 2);

    let mut only = Scripted::baseline(&ratios);
    let error = run(&logs, &mut only, &plain(ScorerKind::Neighbour, None)).unwrap_err();
    assert!(
        matches!(&error, TriageError::InvalidScorers { detail } if detail.contains("neighbour")),
        "{error:?}"
    );
    assert!(only.batches.is_empty(), "nothing was scored");

    let (mut one, mut two) = (Scripted::baseline(&ratios), Scripted::baseline(&ratios));
    let error = triage_with(
        &logs,
        &mut [&mut one, &mut two],
        &plain(ScorerKind::Baseline, None),
        &mut budget(),
    )
    .unwrap_err();
    assert!(
        matches!(&error, TriageError::InvalidScorers { detail } if detail.contains("baseline")),
        "{error:?}"
    );
    assert!(one.batches.is_empty() && two.batches.is_empty());
}

#[test]
fn a_scores_frame_that_breaks_the_contract_is_refused_naming_the_scorer() {
    let logs = logs_of(&[
        ("a", Label::Unknown, None),
        ("b", Label::Unknown, None),
        ("c", Label::Unknown, None),
    ]);
    let ratios = [("a", Some(0.25)), ("b", Some(0.5)), ("c", None)];
    for (how, word) in [
        (Break::OneRowShort, "rows"),
        (Break::OtherText, "text"),
        (Break::OtherName, "someone"),
        (Break::RatioAboveOne, "1.5"),
        (Break::RatioNotANumber, "NaN"),
        (Break::NullRatioNotAbstained, "ratio"),
        (Break::NoAbstainedColumn, "abstained"),
        (Break::RatioAsDouble, "ratio"),
        // Evidence is words, flags or numbers, and as many columns as the cost states.
        (Break::EvidenceInBytes, "String, Boolean or numbers"),
        (
            Break::EvidenceColumnNotStated,
            "2 evidence columns where its cost states 1",
        ),
    ] {
        let mut scorer = Scripted::baseline(&ratios).broken(how);
        let error = run(&logs, &mut scorer, &plain(ScorerKind::Baseline, None)).unwrap_err();
        match &error {
            TriageError::Scores { scorer, detail } => {
                assert_eq!(*scorer, "baseline", "{how:?}");
                assert!(detail.contains(word), "{how:?}: {detail}");
            }
            other => panic!("{how:?}: expected a scores refusal, got {other:?}"),
        }
        assert_eq!(L2dError::from(error).exit_code(), 5, "{how:?}");
    }

    // A scorer's own failure is passed on as it is.
    let mut scorer = Scripted::baseline(&ratios).broken(Break::Fails);
    let error = run(&logs, &mut scorer, &plain(ScorerKind::Baseline, None)).unwrap_err();
    assert_eq!(
        error,
        TriageError::Scorer(L2dError::Runtime {
            detail: "the scripted scorer fails".into()
        })
    );
}
