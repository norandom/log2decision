//! Section Saving a revision that is already there: the fitting inputs are merged
//! (11.1), with its banner and its two helpers: saving the same model fitted on another
//! input adds that input, saving over a scorer stored without inputs adds the inputs,
//! and an input already stored is not added twice.

use super::*;

// ---------------------------------------------------------------------------------------
// Saving a revision that is already there: the fitting inputs are merged (11.1)
// ---------------------------------------------------------------------------------------

/// The fixture with its first data row repeated at the end: another file (201 records,
/// another content hash) with the same distinct texts in the same order, hence the same
/// logs frame and the same model.
fn fixture_with_a_repeated_row(scratch: &Scratch) -> (LogsFrame, InputSummary) {
    let original = std::fs::read_to_string(fixture_path()).unwrap();
    let first_row = original.lines().nth(1).unwrap();
    let mut longer = original.clone();
    if !longer.ends_with('\n') {
        longer.push('\n');
    }
    longer.push_str(first_row);
    longer.push('\n');
    let path = scratch.root.join("fixture-with-a-repeated-row.csv");
    std::fs::write(&path, longer).unwrap();
    LabelledAdapter::new(LabelledFormat::Csv)
        .with_group_column("group")
        .read(&path)
        .expect("the longer fixture is readable")
}

fn files_of(dir: &Path) -> Vec<String> {
    let mut files: Vec<String> = std::fs::read_dir(dir)
        .unwrap()
        .map(|entry| entry.unwrap().file_name().to_string_lossy().into_owned())
        .collect();
    files.sort();
    files
}

#[test]
fn saving_the_same_model_fitted_on_another_input_adds_that_input() {
    let (_, summary) = fixture();
    let first = fitted_small();
    let scratch = Scratch::new("merge-second");
    let paths = scratch.paths();

    let (logs, other_summary) = fixture_with_a_repeated_row(&scratch);
    assert_eq!(other_summary.records, 201);
    assert_eq!(other_summary.distinct_texts, 169);
    assert_ne!(other_summary.content_sha256, summary.content_sha256);
    let second = BaselineScorer::fit_with(
        &logs,
        std::slice::from_ref(&other_summary),
        &small(),
        &budget(),
    )
    .unwrap();
    assert_eq!(second.revision(), first.revision(), "the same model");
    assert!(second.was_fitted_on(&other_summary.content_sha256));
    assert!(!second.was_fitted_on(&summary.content_sha256));

    let dir = first.save(&paths, "merge").unwrap();
    let weights_before = std::fs::read(dir.join(WEIGHTS_FILE)).unwrap();
    let weights_written = std::fs::metadata(dir.join(WEIGHTS_FILE))
        .unwrap()
        .modified()
        .unwrap();
    assert_eq!(second.save(&paths, "merge").unwrap(), dir);

    // The stored scorer names every input the model was fitted on: what was stored
    // before, then what this save added.
    let loaded = BaselineScorer::load(&dir).unwrap();
    assert!(loaded.was_fitted_on(&summary.content_sha256));
    assert!(loaded.was_fitted_on(&other_summary.content_sha256));
    let hashes: Vec<&str> = loaded
        .fitting_inputs()
        .iter()
        .map(|input| input.content_sha256.as_str())
        .collect();
    assert_eq!(
        hashes,
        [
            summary.content_sha256.as_str(),
            other_summary.content_sha256.as_str()
        ]
    );
    assert_eq!(loaded.fitting_inputs()[1].records, 201);
    for input in first.fitting_inputs().iter().chain(second.fitting_inputs()) {
        assert!(loaded.was_fitted_on(&input.content_sha256));
    }
    // The model, the settings and the stored fit report are those saved first.
    assert_eq!(loaded.revision(), first.revision());
    assert_eq!(weight_bits(&loaded), weight_bits(first));
    assert_eq!(loaded.fit_report(), first.fit_report());
    assert_eq!(loaded.settings(), first.settings());
    // The weights file was not rewritten, and nothing temporary is left.
    assert_eq!(
        std::fs::read(dir.join(WEIGHTS_FILE)).unwrap(),
        weights_before
    );
    assert_eq!(
        std::fs::metadata(dir.join(WEIGHTS_FILE))
            .unwrap()
            .modified()
            .unwrap(),
        weights_written
    );
    assert_eq!(
        files_of(&dir),
        [MANIFEST_FILE, FITTED_TEXTS_FILE, WEIGHTS_FILE]
    );
    assert_eq!(files_of(&paths.baselines_dir()).len(), 1);

    // Saving either scorer again adds nothing: the file stays byte for byte.
    let merged = std::fs::read(dir.join(MANIFEST_FILE)).unwrap();
    assert_eq!(first.save(&paths, "merge").unwrap(), dir);
    assert_eq!(second.save(&paths, "merge").unwrap(), dir);
    assert_eq!(loaded.save(&paths, "merge").unwrap(), dir);
    assert_eq!(std::fs::read(dir.join(MANIFEST_FILE)).unwrap(), merged);
    assert_eq!(
        std::fs::read(dir.join(WEIGHTS_FILE)).unwrap(),
        weights_before
    );
}

#[test]
fn saving_over_a_scorer_stored_without_inputs_adds_the_inputs() {
    let (logs, summary) = fixture();
    let scratch = Scratch::new("merge-empty");
    let paths = scratch.paths();

    let without = fit(logs, &small());
    assert!(without.fitting_inputs().is_empty());
    assert!(!without.has_known_fitting_inputs());
    let dir = without.save(&paths, "merge").unwrap();
    assert!(
        !BaselineScorer::load(&dir)
            .unwrap()
            .has_known_fitting_inputs()
    );

    let with = fitted_small();
    assert!(with.has_known_fitting_inputs());
    assert_eq!(with.revision(), without.revision());
    assert_eq!(with.save(&paths, "merge").unwrap(), dir);
    let loaded = BaselineScorer::load(&dir).unwrap();
    assert!(loaded.was_fitted_on(&summary.content_sha256));
    assert_eq!(loaded.fitting_inputs(), with.fitting_inputs());
    assert!(loaded.has_known_fitting_inputs());

    // The other way round: a scorer without inputs saved over one with inputs takes
    // nothing away.
    let merged = std::fs::read(dir.join(MANIFEST_FILE)).unwrap();
    assert_eq!(without.save(&paths, "merge").unwrap(), dir);
    assert_eq!(std::fs::read(dir.join(MANIFEST_FILE)).unwrap(), merged);
    assert!(
        BaselineScorer::load(&dir)
            .unwrap()
            .was_fitted_on(&summary.content_sha256)
    );
}

#[test]
fn an_input_already_stored_is_not_added_twice() {
    let (logs, summary) = fixture();
    let scratch = Scratch::new("merge-duplicate");
    let paths = scratch.paths();
    let dir = fitted_small().save(&paths, "merge").unwrap();
    let before = std::fs::read(dir.join(MANIFEST_FILE)).unwrap();

    // The same content under another path and with the hash in upper case, twice.
    let mut moved = summary.clone();
    moved.source_path = PathBuf::from("copy-of-the-fixture.csv");
    moved.content_sha256 = summary.content_sha256.to_uppercase();
    let again =
        BaselineScorer::fit_with(logs, &[moved.clone(), moved], &small(), &budget()).unwrap();
    assert_eq!(again.save(&paths, "merge").unwrap(), dir);
    assert_eq!(std::fs::read(dir.join(MANIFEST_FILE)).unwrap(), before);
    assert_eq!(
        BaselineScorer::load(&dir).unwrap().fitting_inputs().len(),
        1
    );
}
