//! Section The other class, stated (16.6), with its banner: the score states what it
//! was fitted against, the unmarked logs or a mark set of the other label of the same
//! input, and a log in both mark sets is left out and counted.

use super::*;

// ---------------------------------------------------------------------------------------
// The other class, stated (16.6)
// ---------------------------------------------------------------------------------------

#[test]
fn the_score_states_what_it_was_fitted_against() {
    let (logs, summary, mut budget) = read_fixture();
    let attacks = mark("attacks", Label::Bad, regex(SQL_INJECTION), &logs, &summary);
    let input = || RedactionInput::File {
        logs: &logs,
        summary: &summary,
    };
    let fit = fit_from_marks(&attacks, None, input(), &settings(), &mut budget).unwrap();
    assert_eq!(fit.other_class, OtherClass::Unmarked);
    assert!(
        fit.other_class
            .to_string()
            .contains("unmarked logs of the same input")
    );
    assert_eq!(fit.counts.marked + fit.counts.other, 169);
    let origin = fit.scorer.mark_set_origin().unwrap();
    assert!(origin.marks().try_eq(&attacks).unwrap());
    assert!(origin.other().is_none());
    assert_eq!(origin.other_class(), OtherClass::Unmarked);

    // Good marks of the same input: fitted against them, and stated.
    let good = mark(
        "plain",
        Label::Good,
        regex(r"^GET [^ ]*pagina=\d+$"),
        &logs,
        &summary,
    );
    assert!(good.count() >= 5);
    let fit = fit_from_marks(&attacks, Some(&good), input(), &settings(), &mut budget).unwrap();
    assert_eq!(
        fit.other_class,
        OtherClass::MarkSet {
            name: "plain".into()
        }
    );
    assert!(fit.other_class.to_string().contains("the mark set `plain`"));
    assert_eq!(fit.counts.other, good.count());
    assert_eq!(fit.scorer.fit_report().good, good.count());

    // An other mark set of the same label, or of another input, is not usable.
    let same_label = mark("more", Label::Bad, regex(DROP_TABLE), &logs, &summary);
    assert!(matches!(
        fit_from_marks(
            &attacks,
            Some(&same_label),
            input(),
            &settings(),
            &mut budget
        ),
        Err(L2dError::InvalidInput { .. })
    ));
    let mut other_summary = summary.clone();
    other_summary.content_sha256 = "0".repeat(64);
    let elsewhere = mark(
        "elsewhere",
        Label::Good,
        regex("GET"),
        &logs,
        &other_summary,
    );
    assert!(matches!(
        fit_from_marks(
            &attacks,
            Some(&elsewhere),
            input(),
            &settings(),
            &mut budget
        ),
        Err(L2dError::Refused { .. })
    ));
}

#[test]
fn a_log_in_both_mark_sets_is_left_out_and_counted() {
    let (logs, summary, mut budget) = read_fixture();
    let attacks = mark(
        "attacks",
        Label::Bad,
        regex(r"(?i)union(\s|\+)+select|drop(\s|\+)+table|ping|passwd|' OR "),
        &logs,
        &summary,
    );
    // Every GET is "good" here, so the GET attacks are in both.
    let gets = mark("gets", Label::Good, regex("^GET "), &logs, &summary);
    let both: Vec<u64> = attacks
        .selected()
        .filter(|position| gets.is_selected(*position))
        .collect();
    assert!(!both.is_empty());
    let fit = fit_from_marks(
        &attacks,
        Some(&gets),
        RedactionInput::File {
            logs: &logs,
            summary: &summary,
        },
        &settings(),
        &mut budget,
    )
    .unwrap();
    assert_eq!(fit.counts.conflicting, both.len() as u64);
    assert_eq!(fit.counts.marked, attacks.count() - both.len() as u64);
    assert_eq!(fit.counts.other, gets.count() - both.len() as u64);
    let texts = texts(&logs);
    let all = positions(&logs);
    for position in both {
        let text = &texts[all.iter().position(|p| *p == position).unwrap()];
        assert_eq!(fit.scorer.was_fitted_on_text(text), Some(false));
    }
}
