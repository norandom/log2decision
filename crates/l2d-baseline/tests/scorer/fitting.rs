//! Section Fitting on the fixture (2.1, 2.2, 2.5), with its banner: the fixture fits
//! and scores without runtime files, the fit report states the counts and how the fit
//! ended, ratios lie between zero and one and bad texts score higher, and held-out
//! groups of the fixture are ranked clearly better than chance.

use super::*;

// ---------------------------------------------------------------------------------------
// Fitting on the fixture (2.1, 2.2, 2.5)
// ---------------------------------------------------------------------------------------

#[test]
fn the_fixture_fits_and_scores_without_runtime_files() {
    // A project root that has no runtime directory at all: no AMD files, no encoder,
    // no store. The scorer needs none of them to fit, score, save and load (2.5).
    let scratch = Scratch::new("no-runtime");
    let paths = scratch.paths();
    assert!(!paths.runtime_dir().exists());
    assert!(!paths.ryzenai_dir().exists());

    let (logs, summary) = fixture();
    let scorer = BaselineScorer::fit_with(logs, std::slice::from_ref(summary), &small(), &budget())
        .expect("the fixture fits");
    let scores = scorer.score(logs).expect("the fixture is scored");
    assert_eq!(scores.height(), 169);

    let dir = scorer.save(&paths, "mini").expect("the scorer is saved");
    let loaded = BaselineScorer::load(&dir).expect("the scorer loads");
    assert_eq!(loaded.revision(), scorer.revision());
    assert!(
        !paths.runtime_dir().exists(),
        "nothing created a runtime directory"
    );
    assert!(!paths.encoders_dir().exists());
    assert!(!paths.stores_dir().exists());
}

#[test]
fn the_fit_report_states_the_counts_and_how_the_fit_ended() {
    let scorer = fitted();
    let report = scorer.fit_report();
    assert_eq!((report.rows, report.good, report.bad), (168, 96, 72));
    assert_eq!(report.unknown_ignored, 1);
    assert_eq!(report.no_feature_rows, 0);
    assert!(report.stored_entries > 168 * 20);
    assert!(report.objective.is_finite() && report.objective > 0.0);
    assert!(report.gradient_norm.is_finite());
    assert!(report.iterations >= 1);
    println!(
        "L2D_SCORER_FIXTURE_FIT default settings: iterations={} termination={:?} \
         gradient_norm={:.3e} objective={:.4} entries={} estimated_bytes={}",
        report.iterations,
        report.termination,
        report.gradient_norm,
        report.objective,
        report.stored_entries,
        report.estimated_bytes
    );
    // The default settings converge by the gradient at this size.
    assert_eq!(report.termination, Termination::Converged);
    assert!(scorer.gradient_converged());
    assert_eq!(scorer.weights().len(), 65_536);
}

#[test]
fn ratios_lie_between_zero_and_one_and_bad_texts_score_higher() {
    let (logs, _) = fixture();
    let scorer = fitted();
    let mut good = Vec::new();
    let mut bad = Vec::new();
    for record in logs.records() {
        let ratio = scorer.ratio(&record.text);
        assert!(
            (0.0..=1.0).contains(&ratio),
            "{ratio} for {:?}",
            record.text
        );
        match record.label {
            Label::Good => good.push(ratio),
            Label::Bad => bad.push(ratio),
            Label::Unknown => {}
        }
    }
    let mean =
        |ratios: &[f32]| ratios.iter().map(|r| f64::from(*r)).sum::<f64>() / ratios.len() as f64;
    println!(
        "L2D_SCORER_FIXTURE_TRAIN mean ratio: good {:.4} ({} texts), bad {:.4} ({} texts)",
        mean(&good),
        good.len(),
        mean(&bad),
        bad.len()
    );
    assert!(mean(&bad) > mean(&good) + 0.2);
    // Texts the model has never seen, of any shape, stay in range too.
    for text in ["", "?", "x", "\n", "' OR '1'='1", &"A".repeat(5_000)] {
        let ratio = scorer.ratio(text);
        assert!((0.0..=1.0).contains(&ratio), "{ratio} for {text:?}");
    }
}

#[test]
fn held_out_groups_of_the_fixture_are_ranked_clearly_better_than_chance() {
    let (logs, _) = fixture();
    let records = logs.to_records();
    let groups: BTreeSet<&str> = records.iter().filter_map(|r| r.group.as_deref()).collect();
    assert_eq!(groups.len(), 8);
    // Hold out every fourth group key (2 of the 8 endpoints); fit on the other six.
    let held: BTreeSet<&str> = groups.iter().copied().skip(3).step_by(4).collect();
    assert_eq!(held.len(), 2);
    let is_held = |record: &LogRecord| record.group.as_deref().is_some_and(|g| held.contains(g));

    let fitting: Vec<LogRecord> = records.iter().filter(|r| !is_held(r)).cloned().collect();
    let scorer = fit(
        &LogsFrame::from_records(&fitting).unwrap(),
        &BaselineSettings::default(),
    );
    let scored: Vec<(f32, bool)> = records
        .iter()
        .filter(|r| is_held(r) && r.label != Label::Unknown)
        .map(|r| (scorer.ratio(&r.text), r.label == Label::Bad))
        .collect();
    let bad = scored.iter().filter(|(_, bad)| *bad).count();
    let good = scored.len() - bad;
    let auc = roc_auc(&scored);
    let correct = scored
        .iter()
        .filter(|(ratio, bad)| (*ratio > 0.5) == *bad)
        .count();
    println!(
        "L2D_SCORER_FIXTURE_HELD_OUT groups={held:?} fitted_on={} held_out={} ({good} good, \
         {bad} bad) roc_auc={auc:.4} accuracy_at_0.5={:.4}",
        scorer.fit_report().rows,
        scored.len(),
        correct as f64 / scored.len() as f64
    );
    assert!(good >= 10 && bad >= 10);
    // Chance is 0.5. The bound is far below what is measured, so it is not brittle.
    assert!(auc > 0.8, "ROC AUC {auc} on held-out groups");
}
