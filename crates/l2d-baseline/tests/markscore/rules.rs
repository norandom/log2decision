//! Section Rules: applied at fitting and first at scoring (16.6, 16.7), with its
//! banner: a score fitted with rules applies them before it scores, a text and its
//! redacted form score alike and the scores frame agrees; texts that are equal after
//! redaction stay rows of their own.

use super::*;

// ---------------------------------------------------------------------------------------
// Rules: applied at fitting and first at scoring (16.6, 16.7)
// ---------------------------------------------------------------------------------------

#[test]
fn the_score_applies_its_rules_first_at_scoring() {
    let (logs, summary, mut budget) = read_fixture();
    let mut set = mark("attacks", Label::Bad, regex(SQL_INJECTION), &logs, &summary);
    let plain = fit_from_marks(
        &set,
        None,
        RedactionInput::File {
            logs: &logs,
            summary: &summary,
        },
        &settings(),
        &mut budget,
    )
    .unwrap()
    .scorer;
    set.set_redactions(vec![literal(ANADIR), literal(BUSCAR), literal(HOST)])
        .unwrap();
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
    let scorer = &fit.scorer;
    let rules = RedactionRules::of_mark_set(&set, &budget).unwrap();
    assert_eq!(scorer.rules().content_sha256(), rules.content_sha256());
    assert!(RedactionRules::none().content_sha256() != rules.content_sha256());

    // Two logs that differ only in a redacted endpoint: one ratio, bit for bit.
    let anadir = format!("GET http://{HOST}{ANADIR}?id=2+UNION+SELECT+password+FROM+users");
    let buscar = format!("GET http://{HOST}{BUSCAR}?id=2+UNION+SELECT+password+FROM+users");
    assert_eq!(
        scorer.ratio(&anadir).to_bits(),
        scorer.ratio(&buscar).to_bits()
    );
    // The same marks without rules tell them apart: the rules are what makes them equal.
    assert_ne!(
        plain.ratio(&anadir).to_bits(),
        plain.ratio(&buscar).to_bits()
    );
    // A text and its redacted form are one text to the score.
    for text in texts(&logs) {
        let redacted = rules.apply(&text);
        assert_eq!(
            scorer.ratio(&text).to_bits(),
            scorer.ratio(&redacted).to_bits()
        );
    }
    // The scores frame applies them too.
    let frame = scorer
        .score_texts(&[anadir.as_str(), buscar.as_str()])
        .unwrap();
    let ratios: Vec<f32> = frame
        .column("ratio")
        .unwrap()
        .f32()
        .unwrap()
        .into_no_null_iter()
        .collect();
    assert_eq!(ratios[0].to_bits(), scorer.ratio(&anadir).to_bits());
    assert_eq!(ratios[0].to_bits(), ratios[1].to_bits());
    // The frame names the scorer as a score fitted from a mark set (6.6).
    let named: Vec<&str> = frame
        .column("scorer")
        .unwrap()
        .str()
        .unwrap()
        .into_no_null_iter()
        .collect();
    assert_eq!(named, vec![MARK_SET_SCORER_KIND; 2]);
    assert_eq!(scorer.scorer_kind(), MARK_SET_SCORER_KIND);
    assert_eq!(plain.scorer_kind(), "mark-set");
    let (logs_plain, summary_plain, budget_plain) = read_fixture();
    let labelled = BaselineScorer::fit_with(
        &logs_plain,
        std::slice::from_ref(&summary_plain),
        &settings().baseline,
        &budget_plain,
    )
    .unwrap();
    assert_eq!(labelled.scorer_kind(), "baseline");
    // The fitted texts are the logs as read, not their redacted forms.
    for record in fit.logs.records() {
        assert_eq!(scorer.was_fitted_on_text(&record.text), Some(true));
    }
    // Every marked or unmarked log is fitted.
    assert_eq!(scorer.fit_report().rows, 169);
}

#[test]
fn texts_that_are_equal_after_redaction_stay_rows_of_their_own() {
    let scratch = Scratch::new("equal-after");
    let mut lines = Vec::new();
    for n in 0..12 {
        for path in ["/shop/a.php", "/shop/b.php"] {
            lines.push(format!("GET http://h{path}?q={n}"));
            lines.push(format!("GET http://h{path}?q={n}'+OR+1=1--"));
        }
    }
    let path = scratch.lines("logs.txt", &lines);
    let mut budget = budget();
    let (logs, summary, _) = LinesAdapter.read_with(&path, &mut budget).unwrap();
    assert_eq!(logs.len(), 48);
    let mut set = mark("or", Label::Bad, regex("OR"), &logs, &summary);
    set.set_redactions(vec![literal("/shop/a.php"), literal("/shop/b.php")])
        .unwrap();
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
    // 48 distinct texts read, 24 distinct after redaction: every one is fitted as a row
    // of its own, with its own text and hash; nothing is merged.
    let rules = RedactionRules::of_mark_set(&set, &budget).unwrap();
    let mut redacted: Vec<String> = lines.iter().map(|l| rules.apply(l).into_owned()).collect();
    redacted.sort();
    redacted.dedup();
    assert_eq!(redacted.len(), 24);
    assert_eq!(fit.scorer.fit_report().rows, 48);
    assert_eq!(fit.scorer.fitted_text_hashes(), Some(48));
    assert_eq!(fit.logs.len(), 48);
    let mut fitted = texts(&fit.logs);
    fitted.sort();
    fitted.dedup();
    assert_eq!(fitted.len(), 48);
}
