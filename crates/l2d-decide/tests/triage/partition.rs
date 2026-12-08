//! Sections Every log in exactly one list and The mini fixture, with their banners
//! (both use `assert_partition`), and `Scratch` from section Helpers (banner in
//! `main.rs`), which only the mini fixture uses.

use super::*;

/// A project root in the system temporary directory, removed when dropped.
struct Scratch {
    root: PathBuf,
}

impl Scratch {
    fn new(name: &str) -> Self {
        static NEXT: AtomicU32 = AtomicU32::new(0);
        let root = std::env::temp_dir().join(format!(
            "l2d-decide-triage-{}-{}-{name}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).expect("the scratch root can be created");
        Self { root }
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.root);
    }
}

// ---------------------------------------------------------------------------------------
// Every log in exactly one list; nothing is altered (task postcondition, requirement 6.9)
// ---------------------------------------------------------------------------------------

/// The postcondition on one result: the frame has the logs of the input in their order,
/// each with exactly one of the three lists, and the three lists together hold every
/// log once.
fn assert_partition(logs: &LogsFrame, result: &TriageResult) {
    let input = texts_of(logs.frame());
    let rows = rows_of(result.frame());
    assert_eq!(
        rows.iter().map(|row| row.text.clone()).collect::<Vec<_>>(),
        input,
        "one row per log, in the order of the logs frame"
    );
    let (review, down, abstained) = (
        result.review().unwrap(),
        result.scored_down().unwrap(),
        result.abstained().unwrap(),
    );
    let mut seen: BTreeMap<String, &str> = BTreeMap::new();
    for (list, frame) in [
        ("review", &review),
        ("scored_down", &down),
        ("abstained", &abstained),
    ] {
        assert_eq!(
            frame.get_column_names(),
            result.frame().get_column_names(),
            "the lists have the columns of the triage frame"
        );
        for row in rows_of(frame) {
            assert_eq!(
                row.list, list,
                "'{}' is listed where its row says",
                row.text
            );
            let before = seen.insert(row.text.clone(), list);
            assert_eq!(before, None, "'{}' is in two lists", row.text);
        }
    }
    assert_eq!(
        seen.keys().cloned().collect::<BTreeSet<_>>(),
        input.iter().cloned().collect::<BTreeSet<_>>(),
        "every log is in a list"
    );
    assert_eq!(
        seen.len(),
        input.len(),
        "the texts of the input are distinct"
    );
    for row in &rows {
        // What goes with each list, and nothing else.
        match row.list.as_str() {
            "review" => {
                assert!(row.rank.is_some() && row.ratio.is_some(), "{row:?}");
                assert!(
                    row.scored_down_by.is_none() && row.abstain_reason.is_none(),
                    "{row:?}"
                );
            }
            "scored_down" => {
                assert!(
                    row.ratio.is_some() && row.abstain_reason.is_none(),
                    "{row:?}"
                );
                match row.scored_down_by.as_deref() {
                    Some("budget_only") => assert!(row.rank.is_some(), "{row:?}"),
                    Some("calibration") => {
                        assert!(row.rank.is_none(), "{row:?}");
                        assert_eq!(row.label_set.as_deref(), Some("good"), "{row:?}");
                    }
                    other => panic!("scored down by {other:?}: {row:?}"),
                }
            }
            "abstained" => {
                assert!(
                    row.rank.is_none() && row.scored_down_by.is_none(),
                    "{row:?}"
                );
                assert!(row.abstain_reason.is_some(), "{row:?}");
            }
            other => panic!("the list '{other}' is none of the three"),
        }
    }
    let counts = result.counts();
    assert_eq!(counts.logs as usize, input.len());
    assert_eq!(
        (counts.review, counts.scored_down(), counts.abstained()),
        (
            review.height() as u64,
            down.height() as u64,
            abstained.height() as u64
        )
    );
    assert_eq!(
        counts.review + counts.scored_down() + counts.abstained(),
        counts.logs
    );
}

#[test]
fn every_log_lands_in_exactly_one_list_and_the_logs_are_not_altered() {
    let calibrator = synthetic_calibrator(REVISION);
    let mut cases = 0;
    for seed in 1..=6_u64 {
        for count in [1_usize, 2, 17, 300] {
            for abstain_every in [None, Some(4), Some(1)] {
                let population = Population::draw(seed * 100 + count as u64, count, abstain_every);
                let logs = population.logs();
                let before = logs.frame().clone();
                for review_budget in [None, Some(0), Some(5), Some(count as u64 + 1)] {
                    for with_calibration in [false, true] {
                        let settings = if with_calibration {
                            calibrated(&calibrator, 0.1, review_budget)
                        } else {
                            plain(ScorerKind::Baseline, review_budget)
                        };
                        let mut scorer = population.scorer();
                        let result = run(&logs, &mut scorer, &settings).unwrap();
                        assert_partition(&logs, &result);
                        assert_placed(
                            &rows_of(result.frame()),
                            &expected(
                                &population.ratios,
                                &population.groups,
                                with_calibration.then_some((&calibrator, 0.1)),
                                review_budget,
                            ),
                        );
                        cases += 1;
                    }
                }
                // Requirement 6.9: the logs are what they were.
                assert!(
                    logs.frame().equals_missing(&before),
                    "triage altered the logs frame"
                );
            }
        }
    }
    assert_eq!(cases, 6 * 4 * 3 * 4 * 2);
}

// ---------------------------------------------------------------------------------------
// The mini fixture with the baseline scorer (the task's done-criterion)
// ---------------------------------------------------------------------------------------

/// The four of the fixture's eight groups that are held out for calibration.
const HELD_OUT: [&str; 4] = [
    "GET /tienda1/index.jsp",
    "GET /tienda1/publico/buscar.jsp",
    "POST /tienda1/miembros/editar.jsp",
    "POST /tienda1/publico/autenticar.jsp",
];

struct Fixture {
    _scratch: Scratch,
    whole: LogsFrame,
    held_out: (LogsFrame, InputSummary),
    scorer: BaselineScorer,
}

/// The mini fixture: the scorer is fitted on four of its groups, the other four are
/// held out for calibration, and the whole fixture is what is triaged.
fn fixture(name: &str) -> Fixture {
    let source = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("..")
        .join("tests")
        .join("fixtures")
        .join("mini-labelled.csv");
    let text = std::fs::read_to_string(&source).expect("the fixture is readable");
    let mut lines = text.lines();
    let header = lines.next().expect("the fixture has a header");
    let (mut fitting, mut held_out) = (vec![header], vec![header]);
    for line in lines {
        let held = HELD_OUT
            .iter()
            .any(|group| line.ends_with(&format!(",{group}")));
        if held { &mut held_out } else { &mut fitting }.push(line);
    }
    let scratch = Scratch::new(name);
    let adapter = || LabelledAdapter::new(LabelledFormat::Csv).with_group_column("group");
    let read = |file: &str, lines: &[&str]| {
        let path = scratch.root.join(file);
        std::fs::write(&path, lines.join("\n") + "\n").unwrap();
        adapter().read(&path).expect("the part is readable")
    };
    let fitting = read("fitting.csv", &fitting);
    let held_out = read("held-out.csv", &held_out);
    let (whole, _) = adapter().read(&source).expect("the fixture is readable");
    let small = BaselineSettings {
        buckets: 4_096,
        ..BaselineSettings::default()
    };
    let scorer = BaselineScorer::fit_with(
        &fitting.0,
        std::slice::from_ref(&fitting.1),
        &small,
        &budget(),
    )
    .expect("the fitting part fits");
    Fixture {
        _scratch: scratch,
        whole,
        held_out,
        scorer,
    }
}

impl Fixture {
    fn ratios(&self) -> Vec<Option<f32>> {
        self.whole
            .records()
            .map(|record| Some(self.scorer.ratio(&record.text)))
            .collect()
    }

    fn groups(&self) -> Vec<Option<String>> {
        self.whole.records().map(|record| record.group).collect()
    }
}

#[test]
fn the_fixture_is_partitioned_by_the_budget_with_the_baseline_scorer_named() {
    let mut fixture = fixture("plain");
    let logs = fixture.whole.clone();
    let before = logs.frame().clone();
    let ratios = fixture.ratios();
    let groups = fixture.groups();
    let groups: Vec<Option<&str>> = groups.iter().map(|group| group.as_deref()).collect();
    assert!(
        logs.len() > 150,
        "the fixture has {} distinct logs",
        logs.len()
    );

    for review_budget in [None, Some(0), Some(25), Some(10_000)] {
        let settings = plain(ScorerKind::Baseline, review_budget);
        let result = run(&logs, &mut fixture.scorer, &settings).unwrap();
        assert_partition(&logs, &result);
        let rows = rows_of(result.frame());
        assert_placed(&rows, &expected(&ratios, &groups, None, review_budget));
        for (row, ratio) in rows.iter().zip(&ratios) {
            assert_eq!(row.scorer, "baseline", "requirement 6.6");
            assert_eq!(row.ratio, *ratio, "the ratio is the baseline scorer's");
            assert!(!row.abstained, "the baseline scorer never abstains");
        }
        let in_review = review_budget.map_or(logs.len(), |n| (n as usize).min(logs.len()));
        assert_eq!(result.review().unwrap().height(), in_review);
        assert_eq!(
            result.scored_down().unwrap().height(),
            logs.len() - in_review
        );
        assert_eq!(result.abstained().unwrap().height(), 0);
        // The baseline's evidence column comes through.
        assert_eq!(
            result.frame().column("no_features").unwrap().dtype(),
            &DataType::Boolean
        );
        assert_eq!(result.scorers(), [ScorerKind::Baseline]);
    }
    assert!(logs.frame().equals_missing(&before));
}

#[test]
fn the_fixture_is_partitioned_by_label_set_and_budget_with_a_calibration() {
    const E: f32 = 0.1;
    let mut fixture = fixture("calibrated");
    let calibrator = ConformalCalibrator::fit_baseline(
        &fixture.scorer,
        &fixture.held_out.0,
        std::slice::from_ref(&fixture.held_out.1),
        &CalibrationSettings { min_per_group: 10 },
        &budget(),
    )
    .expect("the held-out part calibrates");
    let logs = fixture.whole.clone();
    let before = logs.frame().clone();
    let ratios = fixture.ratios();
    let groups = fixture.groups();
    let groups: Vec<Option<&str>> = groups.iter().map(|group| group.as_deref()).collect();

    let mut bad_sets = 0;
    for review_budget in [None, Some(0), Some(5), Some(10_000)] {
        let settings = calibrated(&calibrator, E, review_budget);
        let result = run(&logs, &mut fixture.scorer, &settings).unwrap();
        assert_partition(&logs, &result);
        let rows = rows_of(result.frame());
        assert_placed(
            &rows,
            &expected(&ratios, &groups, Some((&calibrator, E)), review_budget),
        );
        assert!(rows.iter().all(|row| row.scorer == "baseline"));
        let counts = *result.counts();
        if review_budget.is_none() {
            bad_sets = counts.review;
            // The fixture puts logs in all three lists (58 for review, 96 scored down by
            // calibration, 15 unlike the calibration logs, none uncertain, when this was
            // written); the uncertain ones are covered by the synthetic tests above.
            println!("L2D_TRIAGE_FIXTURE {counts:?} {:?}", result.calibration());
            assert!(counts.review > 5, "{counts:?}");
            assert!(counts.scored_down_by_calibration > 5, "{counts:?}");
            assert!(counts.unlike_calibration > 5, "{counts:?}");
        }
        let in_review = review_budget.map_or(bad_sets, |n| n.min(bad_sets));
        assert_eq!(counts.review, in_review);
        assert_eq!(counts.scored_down_by_budget, bad_sets - in_review);

        let used = result
            .calibration()
            .expect("the result names the calibration");
        assert_eq!(used.note, EXCHANGEABILITY_NOTE);
        assert_eq!(used.error_rate, E);
        // The four held-out groups have a list of their own for good (12 logs each, the
        // minimum is 10) and none for bad (9 each); the four fitting groups have none.
        let in_held_out = groups
            .iter()
            .filter(|group| group.is_some_and(|group| HELD_OUT.contains(&group)))
            .count() as u64;
        assert_eq!(
            used.good,
            ListUse {
                group: in_held_out,
                pooled: logs.len() as u64 - in_held_out
            }
        );
        assert_eq!(
            used.bad,
            ListUse {
                group: 0,
                pooled: logs.len() as u64
            }
        );
    }
    assert!(logs.frame().equals_missing(&before));
}
