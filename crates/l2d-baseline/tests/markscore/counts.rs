//! Sections Refusal below the counts of requirement 2.3 (16.8) and De-selection (16.3),
//! with their banners: too few marked logs after a de-selection, or too few logs of the
//! other mark set, are refused with the counts; a de-selected log is kept out of
//! fitting and out of the proposals.

use super::*;

// ---------------------------------------------------------------------------------------
// Refusal below the counts of requirement 2.3 (16.8)
// ---------------------------------------------------------------------------------------

#[test]
fn too_few_marked_logs_after_de_selection_are_refused_with_the_counts() {
    let (logs, summary, mut budget) = read_fixture();
    let mut set = mark("drop", Label::Bad, regex(DROP_TABLE), &logs, &summary);
    assert_eq!(set.count(), 8);
    let marked: Vec<u64> = set.positions().to_vec();
    set.deselect(&marked[..4]).unwrap();
    let reason = refusal(
        fit_from_marks(
            &set,
            None,
            RedactionInput::File {
                logs: &logs,
                summary: &summary,
            },
            &settings(),
            &mut budget,
        )
        .unwrap_err(),
    );
    assert!(reason.contains("4 marked logs"), "{reason}");
    assert!(reason.contains("8 marked, 4 de-selected"), "{reason}");
    assert!(reason.contains("161"), "{reason}");
    assert!(reason.contains("at least 10"), "{reason}");
    assert!(reason.contains("at least 5"), "{reason}");
    // Five left is enough against the unmarked logs.
    let mut set = mark("drop", Label::Bad, regex(DROP_TABLE), &logs, &summary);
    set.deselect(&marked[..3]).unwrap();
    let fit = fit_from_marks(
        &set,
        None,
        RedactionInput::File {
            logs: &logs,
            summary: &summary,
        },
        &settings(),
        &mut budget,
    )
    .unwrap();
    assert_eq!(fit.counts.marked, 5);
    assert_eq!(fit.scorer.fit_report().bad, 5);
}

#[test]
fn too_few_logs_of_the_other_mark_set_are_refused_with_the_counts() {
    let (logs, summary, mut budget) = read_fixture();
    let all = positions(&logs);
    let bad = mark(
        "five-bad",
        Label::Bad,
        MarkQuery::Positions {
            positions: all[..5].to_vec(),
        },
        &logs,
        &summary,
    );
    let four_good = mark(
        "four-good",
        Label::Good,
        MarkQuery::Positions {
            positions: all[5..9].to_vec(),
        },
        &logs,
        &summary,
    );
    let input = || RedactionInput::File {
        logs: &logs,
        summary: &summary,
    };
    let reason = refusal(
        fit_from_marks(&bad, Some(&four_good), input(), &settings(), &mut budget).unwrap_err(),
    );
    assert!(reason.contains("5 marked logs"), "{reason}");
    assert!(reason.contains("4 logs of the other class"), "{reason}");
    assert!(reason.contains("the mark set `four-good`"), "{reason}");
    let five_good = mark(
        "five-good",
        Label::Good,
        MarkQuery::Positions {
            positions: all[5..10].to_vec(),
        },
        &logs,
        &summary,
    );
    let fit = fit_from_marks(&bad, Some(&five_good), input(), &settings(), &mut budget).unwrap();
    let report = fit.scorer.fit_report();
    assert_eq!((report.rows, report.good, report.bad), (10, 5, 5));
    assert_eq!(fit.counts.not_marked, 169 - 10);
}

// ---------------------------------------------------------------------------------------
// De-selection (16.3): out of fitting and out of the proposals
// ---------------------------------------------------------------------------------------

#[test]
fn a_de_selected_log_is_kept_out_of_fitting_and_out_of_the_proposals() {
    let (logs, summary, mut budget) = read_fixture();
    let mut set = mark("attacks", Label::Bad, regex(SQL_INJECTION), &logs, &summary);
    let marked = set.count();
    let left_out = set.positions()[0];
    set.deselect(&[left_out]).unwrap();
    let all_texts = texts(&logs);
    let all = positions(&logs);
    let text = &all_texts[all.iter().position(|p| *p == left_out).unwrap()];

    let fit = fit_from_marks(
        &set,
        None,
        RedactionInput::File {
            logs: &logs,
            summary: &summary,
        },
        &settings(),
        &mut budget,
    )
    .unwrap();
    assert_eq!(fit.counts.deselected, 1);
    assert_eq!(fit.counts.marked, marked - 1);
    // Not the other class either: 169 logs, less the marked ones (de-selected included).
    assert_eq!(fit.counts.other, 169 - marked);
    assert_eq!(fit.scorer.fit_report().rows, 168);
    assert_eq!(fit.scorer.was_fitted_on_text(text), Some(false));
    assert!(texts(&fit.logs).iter().all(|fitted| fitted != text));

    // The proposals count it on neither side.
    let proposals = propose_redactions(
        &set,
        RedactionInput::File {
            logs: &logs,
            summary: &summary,
        },
        &RedactionSettings::default(),
        &mut budget,
    )
    .unwrap();
    assert_eq!(proposals.marked_logs, marked - 1);
    assert_eq!(proposals.unmarked_logs, 169 - marked);
    assert_eq!(proposals.deselected_logs, 1);
}
