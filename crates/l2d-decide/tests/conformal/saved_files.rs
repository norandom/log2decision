//! Section The fixture: provenance, saving and loading (banner in `held_out.rs`),
//! second part: the documented layout of the saved files, saving again, load refusing
//! changed files, a missing calibration, unusable names and places, and group names of
//! any content surviving saving.

use super::*;

#[test]
fn the_saved_files_have_the_documented_layout_and_revision() {
    let fixture = fixture("layout");
    let paths = fixture.scratch.paths();
    let calibrator = fixture.calibrate();
    let dir = calibrator.save(&paths, "mini").unwrap();
    assert_eq!(files_of(&dir), [MANIFEST_FILE, SCORES_FILE]);
    assert_eq!(
        (MANIFEST_FILE, SCORES_FILE),
        ("calibration.json", "scores.bin")
    );
    assert_eq!(
        files_of(&paths.calibrations_dir()).len(),
        1,
        "no temporary directory is left"
    );
    assert_eq!(files_of(&paths.models_dir()), ["calibrations"]);

    let manifest: serde_json::Value =
        serde_json::from_slice(&std::fs::read(dir.join(MANIFEST_FILE)).unwrap()).unwrap();
    assert_eq!(manifest["format"], 1);
    assert_eq!(manifest["kind"], "conformal-calibration");
    assert_eq!(manifest["revision"], calibrator.revision());
    assert_eq!(manifest["tool_version"], env!("CARGO_PKG_VERSION"));
    assert_eq!(manifest["scorer"]["kind"], "baseline");
    assert_eq!(manifest["scorer"]["revision"], fixture.scorer.revision());
    assert_eq!(manifest["settings"]["min_per_group"], 10);
    assert_eq!(manifest["good"], calibrator.good());
    assert_eq!(manifest["bad"], calibrator.bad());

    // The lists: per label the pooled list, then the groups in byte order of the name.
    let lists = manifest["lists"].as_array().unwrap();
    let strata = calibrator.strata();
    assert_eq!(lists.len(), strata.len());
    let scores = std::fs::read(dir.join(SCORES_FILE)).unwrap();
    let total: u64 = strata.iter().map(|count| count.logs).sum();
    assert_eq!(scores.len() as u64, total * 8);

    // The revision is the documented hash of the scorer, the settings and the lists.
    let mut bytes = b"l2d-conformal-calibration/1\n".to_vec();
    bytes.push(0); // baseline
    let scorer_revision = fixture.scorer.revision().as_bytes();
    bytes.extend_from_slice(&(scorer_revision.len() as u64).to_le_bytes());
    bytes.extend_from_slice(scorer_revision);
    bytes.extend_from_slice(&10_u32.to_le_bytes());
    bytes.extend_from_slice(&(lists.len() as u64).to_le_bytes());
    let mut offset = 0;
    for (list, count) in lists.iter().zip(&strata) {
        assert_eq!(list["label"], count.label.as_str());
        assert_eq!(list["logs"], count.logs);
        let length = count.logs as usize * 8;
        let values = &scores[offset..offset + length];
        offset += length;
        // Each list is sorted ascending and holds nonconformity values in 0..=1.
        let numbers = doubles(values);
        assert!(numbers.windows(2).all(|pair| pair[0] <= pair[1]));
        assert!(numbers.iter().all(|value| (0.0..=1.0).contains(value)));

        bytes.push(u8::from(count.label == Label::Bad));
        match &count.stratum {
            Stratum::Pooled => {
                assert!(list["group"].is_null());
                bytes.push(0);
                bytes.extend_from_slice(&0_u64.to_le_bytes());
            }
            Stratum::Group(group) => {
                assert_eq!(list["group"], group.as_str());
                bytes.push(1);
                bytes.extend_from_slice(&(group.len() as u64).to_le_bytes());
                bytes.extend_from_slice(group.as_bytes());
            }
        }
        bytes.extend_from_slice(&count.logs.to_le_bytes());
        bytes.extend_from_slice(values);
    }
    assert_eq!(calibrator.revision(), &content_sha256(&bytes)[..40]);

    // The bad pooled list holds 1 - ratio of every bad held-out log.
    let mut expected: Vec<f64> = fixture
        .held_out
        .0
        .records()
        .filter(|record| record.label == Label::Bad)
        .map(|record| nonconformity(fixture.scorer.ratio(&record.text), Label::Bad))
        .collect();
    expected.sort_by(f64::total_cmp);
    let pooled_bad = strata
        .iter()
        .position(|count| count.label == Label::Bad && count.stratum == Stratum::Pooled)
        .unwrap();
    let before: u64 = strata[..pooled_bad].iter().map(|count| count.logs).sum();
    let stored = doubles(&scores[before as usize * 8..][..expected.len() * 8]);
    assert_eq!(stored, expected);
}

#[test]
fn saving_again_keeps_the_directory_and_a_foreign_directory_is_not_overwritten() {
    let fixture = fixture("again");
    let paths = fixture.scratch.paths();
    let calibrator = fixture.calibrate();
    let dir = calibrator.save(&paths, "mini").unwrap();
    let written = std::fs::metadata(dir.join(SCORES_FILE))
        .unwrap()
        .modified()
        .unwrap();
    assert_eq!(calibrator.save(&paths, "mini").unwrap(), dir);
    assert_eq!(
        std::fs::metadata(dir.join(SCORES_FILE))
            .unwrap()
            .modified()
            .unwrap(),
        written,
        "the same calibration is not written twice"
    );
    assert_eq!(files_of(&paths.calibrations_dir()).len(), 1);

    // Something else in the place of the calibration.
    std::fs::write(dir.join(MANIFEST_FILE), b"something else").unwrap();
    match calibrator.save(&paths, "mini") {
        Err(L2dError::Refused { reason }) => {
            assert!(reason.contains("left unchanged"), "{reason}");
        }
        other => panic!("expected a refusal, got {other:?}"),
    }
    assert_eq!(
        std::fs::read(dir.join(MANIFEST_FILE)).unwrap(),
        b"something else"
    );
    assert_eq!(
        files_of(&paths.calibrations_dir()).len(),
        1,
        "no temporary directory is left"
    );
}

#[test]
fn changed_files_make_load_refuse() {
    let fixture = fixture("tampered");
    let paths = fixture.scratch.paths();
    let calibrator = fixture.calibrate();
    let dir = calibrator.save(&paths, "mini").unwrap();
    let manifest = std::fs::read_to_string(dir.join(MANIFEST_FILE)).unwrap();
    let scores = std::fs::read(dir.join(SCORES_FILE)).unwrap();
    let restore = || {
        std::fs::write(dir.join(MANIFEST_FILE), &manifest).unwrap();
        std::fs::write(dir.join(SCORES_FILE), &scores).unwrap();
        assert_eq!(ConformalCalibrator::load(&dir).unwrap(), calibrator);
    };
    let refused = |what: &str| match ConformalCalibrator::load(&dir) {
        Err(error @ L2dError::Refused { .. }) => assert_eq!(error.exit_code(), 4, "{what}"),
        other => panic!("{what}: expected a refusal, got {other:?}"),
    };

    // One changed value: lower, so the list stays sorted and only the revision tells.
    let mut flipped = scores.clone();
    flipped[..8].copy_from_slice(&0.0_f64.to_bits().to_le_bytes());
    assert_ne!(
        flipped, scores,
        "the first value of the fixture is not zero"
    );
    std::fs::write(dir.join(SCORES_FILE), &flipped).unwrap();
    refused("a changed value");
    restore();

    // A list that is no longer sorted, and a value outside 0..=1.
    let mut unsorted = scores.clone();
    unsorted[..8].copy_from_slice(&1.0_f64.to_bits().to_le_bytes());
    std::fs::write(dir.join(SCORES_FILE), &unsorted).unwrap();
    refused("an unsorted list");
    let mut outside = scores.clone();
    outside[..8].copy_from_slice(&(-0.5_f64).to_bits().to_le_bytes());
    std::fs::write(dir.join(SCORES_FILE), &outside).unwrap();
    refused("a value below zero");
    restore();

    // A truncated and a lengthened scores file.
    std::fs::write(dir.join(SCORES_FILE), &scores[..scores.len() - 8]).unwrap();
    refused("a truncated scores file");
    let mut longer = scores.clone();
    longer.extend_from_slice(&[0; 8]);
    std::fs::write(dir.join(SCORES_FILE), &longer).unwrap();
    refused("a lengthened scores file");
    restore();

    // Another scorer revision, another minimum, another kind, an unreadable manifest.
    let scorer_revision = fixture.scorer.revision();
    let other_revision = format!("{}0", &scorer_revision[..scorer_revision.len() - 1]);
    let other_revision = if other_revision == scorer_revision {
        format!("{}1", &scorer_revision[..scorer_revision.len() - 1])
    } else {
        other_revision
    };
    for (what, from, to) in [
        (
            "another scorer revision",
            scorer_revision,
            other_revision.as_str(),
        ),
        (
            "another minimum",
            "\"min_per_group\": 10",
            "\"min_per_group\": 11",
        ),
        (
            "another scorer kind",
            "\"kind\": \"baseline\"",
            "\"kind\": \"neighbour\"",
        ),
        (
            "another kind of directory",
            "\"conformal-calibration\"",
            "\"baseline\"",
        ),
        ("another format", "\"format\": 1", "\"format\": 2"),
    ] {
        assert!(manifest.contains(from), "the manifest holds {from}");
        std::fs::write(dir.join(MANIFEST_FILE), manifest.replacen(from, to, 1)).unwrap();
        refused(what);
    }
    std::fs::write(dir.join(MANIFEST_FILE), "{").unwrap();
    refused("an unreadable manifest");
    restore();

    // The directory under another name.
    let renamed = paths.calibrations_dir().join("mini-000000000000");
    std::fs::rename(&dir, &renamed).unwrap();
    match ConformalCalibrator::load(&renamed) {
        Err(L2dError::Refused { reason }) => {
            assert!(reason.contains("mini-000000000000"), "{reason}")
        }
        other => panic!("expected a refusal, got {other:?}"),
    }
}

#[test]
fn a_missing_calibration_names_the_item_and_where_it_was_expected() {
    let fixture = fixture("missing");
    let paths = fixture.scratch.paths();
    let absent = paths.calibration_dir("absent", "0123456789abcdef");
    match ConformalCalibrator::load(&absent) {
        Err(error @ L2dError::Missing { .. }) => {
            assert_eq!(error.exit_code(), 3);
            assert!(error.to_string().contains("absent-0123456789ab"));
        }
        other => panic!("expected Missing, got {other:?}"),
    }

    let dir = fixture.calibrate().save(&paths, "mini").unwrap();
    for file in [SCORES_FILE, MANIFEST_FILE] {
        let kept = std::fs::read(dir.join(file)).unwrap();
        std::fs::remove_file(dir.join(file)).unwrap();
        match ConformalCalibrator::load(&dir) {
            Err(L2dError::Missing { item, expected_at }) => {
                assert!(item.contains(file), "{item}");
                assert_eq!(expected_at, dir.join(file));
            }
            other => panic!("without {file}: {other:?}"),
        }
        std::fs::write(dir.join(file), kept).unwrap();
    }
    assert!(ConformalCalibrator::load(&dir).is_ok());
}

#[test]
fn unusable_names_and_places_outside_the_model_directory_are_refused() {
    let fixture = fixture("places");
    let paths = fixture.scratch.paths();
    let calibrator = fixture.calibrate();
    let too_long = "n".repeat(65);
    for name in [
        "",
        ".hidden",
        "a/b",
        "a\\b",
        "..",
        "a b",
        "c:d",
        too_long.as_str(),
    ] {
        match calibrator.save(&paths, name) {
            Err(error @ L2dError::InvalidInput { .. }) => assert_eq!(error.exit_code(), 2),
            other => panic!("name '{name}': {other:?}"),
        }
    }
    assert!(!paths.models_dir().exists(), "nothing was written");

    // A project root written with a parent-directory component.
    let dotted = ProjectPaths::new(fixture.scratch.root.join("sub").join(".."));
    assert!(matches!(
        calibrator.save(&dotted, "mini"),
        Err(L2dError::Refused { .. })
    ));
    assert!(!paths.models_dir().exists(), "nothing was written");

    // Loading through the project only reads below its model directory.
    let dir = calibrator.save(&paths, "mini").unwrap();
    let elsewhere = fixture
        .scratch
        .root
        .join("elsewhere")
        .join(dir.file_name().unwrap());
    std::fs::create_dir_all(elsewhere.parent().unwrap()).unwrap();
    std::fs::rename(&dir, &elsewhere).unwrap();
    assert!(ConformalCalibrator::load(&elsewhere).is_ok());
    assert!(matches!(
        ConformalCalibrator::load_under(&paths, &elsewhere),
        Err(L2dError::Refused { .. })
    ));
}

#[test]
fn group_names_of_any_content_survive_saving() {
    let scratch = Scratch::new("names");
    let odd = ["", "/a b", "/ü/\"quoted\"\\n", "/tab\there", "line\nbreak"];
    let mut rows = Vec::new();
    let mut draws = Draws(9);
    for group in odd {
        for ratio in draws.ratios(20, 0.3, 0.1) {
            rows.push((ratio, Label::Good, Some(group)));
        }
        for ratio in draws.ratios(20, 0.7, 0.1) {
            rows.push((ratio, Label::Bad, Some(group)));
        }
    }
    let calibrator = fitted(&rows, 20);
    assert_eq!(calibrator.strata().len(), 2 + 2 * odd.len());
    let dir = calibrator.save(&scratch.paths(), "odd.names_1-x").unwrap();
    let loaded = ConformalCalibrator::load(&dir).unwrap();
    assert_eq!(loaded, calibrator);
    for group in odd {
        let decision = loaded.predict(0.5, Some(group), 0.1).unwrap();
        assert_eq!(decision.good_stratum, Stratum::Group(group.into()));
        assert_eq!(decision, calibrator.predict(0.5, Some(group), 0.1).unwrap());
    }
}
