//! Sections Memory (16.12) and Scoring memory with rules that lengthen a text (review
//! round 1), with their banners: a fit beyond the memory limit is refused with the
//! figures, scoring memory covers a lengthened text, and mark sets from reviewed
//! selections fit and give proposals; with the `SelectionStore` impl of `FixtureStore`.

use super::*;

// ---------------------------------------------------------------------------------------
// Memory (16.12)
// ---------------------------------------------------------------------------------------

#[test]
fn a_fit_that_does_not_fit_the_memory_limit_is_refused_with_the_figures() {
    let (logs, summary, _) = read_fixture();
    let set = mark("attacks", Label::Bad, regex(SQL_INJECTION), &logs, &summary);
    let mut tight = MemoryBudget::observe_with(
        &MemorySettings {
            memory_limit_bytes: Some(PROCESS_BASELINE_BYTES + MIB),
            ..MemorySettings::default()
        },
        || Ok(8 * GIB),
    )
    .unwrap();
    let wide = MarkFitSettings {
        baseline: BaselineSettings::default(),
        group_key: None,
    };
    let reason = refusal(
        fit_from_marks(
            &set,
            None,
            RedactionInput::File {
                logs: &logs,
                summary: &summary,
            },
            &wide,
            &mut tight,
        )
        .unwrap_err(),
    );
    assert!(reason.contains("memory limit"), "{reason}");
    assert_eq!(tight.held_bytes(), 0);
}

// Moved as it was at HEAD: the banner below was written for the first test of the section;
// the two tests after it are about mark sets exported from reviewed selections, and the
// `SelectionStore` impl between them has no blank line before the test that follows it.
// ---------------------------------------------------------------------------------------
// Scoring memory with rules that lengthen a text (review round 1)
// ---------------------------------------------------------------------------------------

#[test]
fn scoring_memory_covers_rules_that_lengthen_a_text() {
    let budget = budget();
    let long = "x".repeat(64);
    let rules = RedactionRules::new(
        vec![
            RedactionRule {
                kind: RedactionKind::Literal,
                fragment: "a".into(),
                placeholder: long.clone(),
            },
            RedactionRule {
                kind: RedactionKind::Pattern,
                fragment: "z*".into(),
                placeholder: "yy".into(),
            },
        ],
        &budget,
    )
    .unwrap();
    for text in ["aaaa", "abc", "", "zzz", "a z a z"] {
        let redacted = rules.apply(text).len() as u64;
        let bound = rules.redacted_bound(text.len() as u64);
        assert!(redacted <= bound, "{text:?}: {redacted} > {bound}");
    }
    // A text the rules lengthen far: three bounded "a" of 64 bytes each.
    assert!(rules.apply("a a a").len() > 3 * 64);
    // The rules of confirmed proposals (one-byte placeholders) never lengthen a text.
    let confirmed = RedactionRules::new(vec![literal(HOST), literal(ANADIR)], &budget).unwrap();
    assert_eq!(confirmed.redacted_bound(1000), 1000);
    assert_eq!(RedactionRules::none().redacted_bound(1000), 1000);

    let (logs, summary, budget) = read_fixture();
    let scorer = BaselineScorer::fit_redacted_with(
        &logs,
        std::slice::from_ref(&summary),
        &settings().baseline,
        &rules,
        &budget,
    )
    .unwrap();
    let plain = BaselineScorer::fit_with(
        &logs,
        std::slice::from_ref(&summary),
        &settings().baseline,
        &budget,
    )
    .unwrap();
    // The scoring figure of a 5-byte text with these rules is that of its longest
    // redacted form and its copy, not that of 4 bytes.
    let redacted = rules.apply("a a a").len() as u64;
    assert!(scorer.scoring_bytes(5) >= plain.scoring_bytes(redacted) + redacted);
    assert!(scorer.scoring_bytes(5) > plain.scoring_bytes(5));
}

#[test]
fn reviewed_selection_exports_fit_and_redact_without_unresolved_background() {
    use l2d_core::selections::{
        ReviewAction, ReviewDecision, ReviewState, SearchQuery, SearchSettings, SelectionSet,
    };
    let scratch = Scratch::new("reviewed-selection");
    let (logs, summary, mut b) = read_fixture();
    let mut selection = SelectionSet::search_input(
        "all",
        SearchQuery::regex("."),
        SearchSettings::default(),
        &logs,
        &summary,
        &b,
    )
    .unwrap();
    let decisions: Vec<_> = selection
        .members()
        .iter()
        .take(11)
        .enumerate()
        .map(|(i, m)| ReviewDecision {
            member: m.clone(),
            state: if i < 5 {
                ReviewState::Bad
            } else if i < 10 {
                ReviewState::Good
            } else {
                ReviewState::Conflict
            },
        })
        .collect();
    let preview = selection.preview_review(&decisions, &b).unwrap();
    selection
        .review_input(
            preview,
            ReviewAction {
                analyst: "fixture reviewer".into(),
                action: "explicitly reviewed first ten and left one conflicting".into(),
            },
            &summary,
            None,
            &b,
        )
        .unwrap();
    let bad = selection.export_mark_set("bad", Label::Bad, &b).unwrap();
    let good = selection.export_mark_set("good", Label::Good, &b).unwrap();
    let project = scratch.project("reviewed");
    bad.save(&project, &b).unwrap();
    good.save(&project, &b).unwrap();
    let bad = MarkSet::load(&project, "bad", &b).unwrap();
    let good = MarkSet::load(&project, "good", &b).unwrap();
    assert_eq!(bad.selected_count(), 5);
    assert_eq!(good.selected_count(), 5);
    assert_eq!(bad.deselected().len(), logs.len() - 10);
    let fit = fit_from_marks(
        &bad,
        None,
        RedactionInput::File {
            logs: &logs,
            summary: &summary,
        },
        &settings(),
        &mut b,
    )
    .unwrap();
    assert_eq!(fit.counts.marked, 5);
    assert_eq!(fit.counts.other, 5);
    assert_eq!(fit.counts.deselected, (logs.len() - 10) as u64);
    let both = fit_from_marks(
        &bad,
        Some(&good),
        RedactionInput::File {
            logs: &logs,
            summary: &summary,
        },
        &settings(),
        &mut b,
    )
    .unwrap();
    assert_eq!(both.counts.marked, 5);
    assert_eq!(both.counts.other, 5);
    let proposals = propose_redactions(
        &bad,
        RedactionInput::File {
            logs: &logs,
            summary: &summary,
        },
        &RedactionSettings::default(),
        &mut b,
    )
    .unwrap();
    assert_eq!(proposals.deselected_logs, (logs.len() - 10) as u64);
    let saved = fit.scorer.save(&project, "reviewed-scorer").unwrap();
    let loaded = BaselineScorer::load(&saved).unwrap();
    assert!(loaded.mark_set_origin().is_some());
}

impl l2d_core::selections::SelectionStore for FixtureStore {
    fn fts5_trigram_ids(
        &self,
        _: &str,
        _: &mut MemoryBudget,
        _: &mut dyn FnMut(&str) -> Result<(), L2dError>,
    ) -> Result<u64, L2dError> {
        Err(L2dError::InvalidInput {
            detail: "test store has no FTS backend".into(),
        })
    }
}
#[test]
fn reviewed_archive_and_store_exports_are_consumed_by_fitting_and_redaction() {
    use l2d_core::selections::{
        ReviewAction, ReviewDecision, ReviewState, SearchQuery, SearchSettings, SelectionSet,
    };
    let scratch = Scratch::new("reviewed-archive-store");
    let mut b = budget();
    let lines: Vec<String> = (0..14)
        .map(|i| format!("request {i} outcome {}", if i < 5 { "bad" } else { "good" }))
        .collect();
    let path = scratch.archive("input.zip", &[("host/a.log", &lines)]);
    let options = ZipInputSettings::default();
    let (mut archive, report) = SelectionSet::search_archive(
        "archive",
        SearchQuery::regex("."),
        SearchSettings::default(),
        &path,
        &options,
        &mut b,
    )
    .unwrap();
    let store = FixtureStore::new(&lines);
    let mut stored = SelectionSet::search_store(
        "stored",
        SearchQuery::regex("."),
        SearchSettings::default(),
        &store,
        &mut b,
    )
    .unwrap();
    for (index, set) in [&mut archive, &mut stored].into_iter().enumerate() {
        let decisions: Vec<_> = set
            .members()
            .iter()
            .take(11)
            .enumerate()
            .map(|(i, m)| ReviewDecision {
                member: m.clone(),
                state: if i < 5 {
                    ReviewState::Bad
                } else if i < 10 {
                    ReviewState::Good
                } else {
                    ReviewState::Conflict
                },
            })
            .collect();
        let preview = set.preview_review(&decisions, &b).unwrap();
        let action = ReviewAction {
            analyst: "fixture".into(),
            action: "reviewed exact members".into(),
        };
        if index == 0 {
            set.review_input(preview, action, &report.input, Some(&options.entries), &b)
                .unwrap();
        } else {
            set.review_store(preview, action, &store, &mut b).unwrap();
        }
        let name = format!("reviewed-{index}");
        let marks = set.export_mark_set(&name, Label::Bad, &b).unwrap();
        let project = scratch.project(&name);
        marks.save(&project, &b).unwrap();
        let marks = MarkSet::load(&project, &name, &b).unwrap();
        let input = || {
            if index == 0 {
                RedactionInput::Archive {
                    path: &path,
                    settings: &options,
                }
            } else {
                RedactionInput::Store(&store)
            }
        };
        let fit = fit_from_marks(&marks, None, input(), &settings(), &mut b).unwrap();
        assert_eq!(fit.counts.marked, 5);
        assert_eq!(fit.counts.other, 5);
        assert_eq!(fit.counts.deselected, 4);
        let proposals =
            propose_redactions(&marks, input(), &RedactionSettings::default(), &mut b).unwrap();
        assert_eq!(proposals.deselected_logs, 4);
    }
}
