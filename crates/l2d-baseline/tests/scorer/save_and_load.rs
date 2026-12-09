//! Section Save and load, with its banner: a saved scorer loads back with bit-equal
//! ratios and the same revision, the saved files have the documented layout, isolate
//! mode saves one weight per column, and the fitting inputs are stored and readable.
//! The section's other tests: `damaged_and_missing.rs`, `names_and_targets.rs`.

use super::*;

// ---------------------------------------------------------------------------------------
// Save and load
// ---------------------------------------------------------------------------------------

#[test]
fn a_saved_scorer_loads_back_with_bit_equal_ratios_and_the_same_revision() {
    let (logs, _) = fixture();
    let scorer = fitted();
    let scratch = Scratch::new("round-trip");
    let paths = scratch.paths();

    let dir = scorer.save(&paths, "mini").unwrap();
    assert_eq!(
        dir,
        paths
            .baselines_dir()
            .join(format!("mini-{}", &scorer.revision()[..12]))
    );
    assert_eq!(dir, paths.baseline_dir("mini", scorer.revision()));

    let loaded = BaselineScorer::load(&dir).unwrap();
    assert_eq!(loaded.revision(), scorer.revision());
    assert_eq!(weight_bits(&loaded), weight_bits(scorer));
    let mut texts = texts_of(logs);
    texts.extend(["".to_string(), "never seen ' OR 1=1 --".to_string()]);
    assert_eq!(ratio_bits(&loaded, &texts), ratio_bits(scorer, &texts));
    assert_eq!(loaded.settings(), scorer.settings());
    assert_eq!(loaded.fit_report(), scorer.fit_report());
    assert_eq!(loaded.fitting_inputs(), scorer.fitting_inputs());
    assert_eq!(&loaded, scorer);
    assert_eq!(BaselineScorer::load_under(&paths, &dir).unwrap(), loaded);
}

#[test]
fn the_saved_files_have_the_documented_layout() {
    let scorer = fitted_small();
    let scratch = Scratch::new("layout");
    let paths = scratch.paths();
    let dir = scorer.save(&paths, "layout").unwrap();

    let mut files: Vec<String> = std::fs::read_dir(&dir)
        .unwrap()
        .map(|entry| entry.unwrap().file_name().to_string_lossy().into_owned())
        .collect();
    files.sort();
    // Task 1.11 added the hashes of the fitted texts (`tests/scorer_fitted_texts/`).
    assert_eq!(files, [MANIFEST_FILE, FITTED_TEXTS_FILE, WEIGHTS_FILE]);
    assert_eq!(
        (MANIFEST_FILE, WEIGHTS_FILE),
        ("baseline.json", "weights.bin")
    );

    // weights.bin: little-endian doubles in column order.
    let bytes = std::fs::read(dir.join(WEIGHTS_FILE)).unwrap();
    assert_eq!(bytes.len(), 4_096 * 8);
    for (chunk, weight) in bytes.as_chunks::<8>().0.iter().zip(scorer.weights()) {
        assert_eq!(*chunk, weight.to_bits().to_le_bytes());
    }

    // baseline.json: readable values beside exact bit patterns.
    let manifest: serde_json::Value =
        serde_json::from_slice(&std::fs::read(dir.join(MANIFEST_FILE)).unwrap()).unwrap();
    assert_eq!(manifest["format"], 2);
    assert_eq!(manifest["kind"], "baseline");
    assert_eq!(manifest["revision"], scorer.revision());
    assert_eq!(manifest["tool_version"], env!("CARGO_PKG_VERSION"));
    assert_eq!(manifest["settings"]["buckets"], 4_096);
    assert_eq!(manifest["settings"]["ngram_max"], 3);
    assert_eq!(manifest["settings"]["routing"], "keep");
    assert_eq!(manifest["settings"]["l2"]["value"], 1.0);
    assert_eq!(manifest["settings"]["l2"]["bits"], "3ff0000000000000");
    assert_eq!(manifest["settings"]["max_iter"], scorer.settings().max_iter);
    assert_eq!(
        manifest["settings"]["tolerance"]["bits"],
        format!("{:016x}", scorer.settings().tolerance.to_bits())
    );
    assert_eq!(manifest["model"]["dimension"], 4_096);
    assert_eq!(
        manifest["model"]["bias"]["bits"],
        format!("{:016x}", scorer.bias().to_bits())
    );
    assert_eq!(manifest["fit"]["termination"], "converged");
    assert_eq!(
        manifest["fit"]["iterations"],
        scorer.fit_report().iterations
    );
    assert_eq!(manifest["fit"]["rows"], 168);
    assert_eq!(manifest["fit"]["good"], 96);
    assert_eq!(manifest["fit"]["bad"], 72);
    assert_eq!(manifest["fit"]["unknown_ignored"], 1);
    assert_eq!(
        manifest["fit"]["gradient_norm"]["bits"],
        format!("{:016x}", scorer.fit_report().gradient_norm.to_bits())
    );

    // Nothing else was written below the root, and no temporary directory is left.
    let saved: Vec<String> = std::fs::read_dir(paths.baselines_dir())
        .unwrap()
        .map(|entry| entry.unwrap().file_name().to_string_lossy().into_owned())
        .collect();
    assert_eq!(saved, [format!("layout-{}", &scorer.revision()[..12])]);
    let top: Vec<String> = std::fs::read_dir(&scratch.root)
        .unwrap()
        .map(|entry| entry.unwrap().file_name().to_string_lossy().into_owned())
        .collect();
    assert_eq!(top, ["models"]);
}

#[test]
fn isolate_mode_saves_one_weight_per_column_of_the_doubled_space() {
    let logs = synthetic(20, 20, 0);
    let scorer = fit(
        &logs,
        &BaselineSettings {
            routing: RoutingMode::Isolate,
            max_iter: 30,
            ..BaselineSettings::default()
        },
    );
    assert_eq!(scorer.weights().len(), 131_072);
    let scratch = Scratch::new("isolate");
    let dir = scorer.save(&scratch.paths(), "isolate").unwrap();
    assert_eq!(
        std::fs::metadata(dir.join(WEIGHTS_FILE)).unwrap().len(),
        131_072 * 8
    );
    let loaded = BaselineScorer::load(&dir).unwrap();
    assert_eq!(weight_bits(&loaded), weight_bits(&scorer));
    assert_eq!(loaded.settings().routing, RoutingMode::Isolate);
    let texts = texts_of(&logs);
    assert_eq!(ratio_bits(&loaded, &texts), ratio_bits(&scorer, &texts));
}

#[test]
fn the_fitting_inputs_are_stored_and_readable() {
    let (_, summary) = fixture();
    let scorer = fitted_small();
    let inputs = scorer.fitting_inputs();
    assert_eq!(inputs.len(), 1);
    assert_eq!(inputs[0].content_sha256, summary.content_sha256);
    assert_eq!(inputs[0].content_sha256.len(), 64);
    assert_eq!(inputs[0].source_path, summary.source_path.to_string_lossy());
    assert_eq!(inputs[0].records, 200);
    assert_eq!(inputs[0].distinct_texts, 169);

    let scratch = Scratch::new("inputs");
    let dir = scorer.save(&scratch.paths(), "inputs").unwrap();
    let loaded = BaselineScorer::load(&dir).unwrap();
    assert_eq!(loaded.fitting_inputs(), inputs);
    // What calibration asks (11.1): was this input used for fitting?
    assert!(loaded.was_fitted_on(&summary.content_sha256));
    assert!(loaded.was_fitted_on(&summary.content_sha256.to_uppercase()));
    assert!(!loaded.was_fitted_on(&"0".repeat(64)));

    // The hashes are in the file as plain text.
    let manifest: serde_json::Value =
        serde_json::from_slice(&std::fs::read(dir.join(MANIFEST_FILE)).unwrap()).unwrap();
    assert_eq!(
        manifest["fitting_inputs"][0]["content_sha256"],
        summary.content_sha256.as_str()
    );

    // Several inputs are kept in order; none is fine too.
    let (logs, _) = fixture();
    let mut second = summary.clone();
    second.content_sha256 = "ab".repeat(32);
    second.source_path = PathBuf::from("elsewhere.csv");
    let both =
        BaselineScorer::fit_with(logs, &[summary.clone(), second], &small(), &budget()).unwrap();
    assert_eq!(both.fitting_inputs().len(), 2);
    assert!(both.was_fitted_on(&"ab".repeat(32)));
    assert_eq!(
        both.revision(),
        scorer.revision(),
        "inputs are not part of the revision"
    );
    assert!(fit(logs, &small()).fitting_inputs().is_empty());
}
