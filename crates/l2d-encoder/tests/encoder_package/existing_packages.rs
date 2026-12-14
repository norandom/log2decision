//! Repeated and concurrent writes, and occupied package paths.
//! From the Round trip section, whose banner is in `round_trip.rs`.

use super::*;

#[test]
fn the_same_package_written_twice_is_not_an_error_and_writes_nothing() {
    let project = Project::new("twice");
    let paths = project.paths();
    let parts = Parts::tiny();
    let first = EncoderPackage::write(&paths, &parts.parts()).unwrap();
    assert_eq!(first.outcome, WriteOutcome::Written);
    let before = snapshot(&paths.models_dir());
    std::thread::sleep(std::time::Duration::from_millis(30));
    let second = EncoderPackage::write(&paths, &parts.parts()).unwrap();
    assert_eq!(second.outcome, WriteOutcome::Unchanged);
    assert_eq!(second.package.identity(), first.package.identity());
    assert_eq!(second.package.dir(), first.package.dir());
    assert_eq!(snapshot(&paths.models_dir()), before);
}

#[test]
fn the_same_encoder_with_another_record_is_found_reported_and_not_overwritten() {
    let (_project, paths, parts, first) = written("other-record");
    let before = snapshot(&paths.models_dir());
    let record_before = std::fs::read(first.dir().join(TRAINING_RECORD_FILE)).unwrap();

    // Same model, table, architecture and mode, so the same revision and directory, but
    // another training record: a second training run that ended in the same encoder.
    let other = Parts {
        training_record: br#"{"kind":"train","seed":99}"#.to_vec(),
        ..parts.clone()
    };
    let second = EncoderPackage::write(&paths, &other.parts()).unwrap();
    assert_eq!(
        second.outcome,
        WriteOutcome::ExistsWithOtherRecord {
            differing: vec![TRAINING_RECORD_FILE]
        }
    );
    // The package returned is the one that was there, with its own record.
    assert_eq!(second.package.identity(), first.identity());
    assert_eq!(second.package.files(), first.files());
    assert_eq!(snapshot(&paths.models_dir()), before);
    assert_eq!(
        std::fs::read(first.dir().join(TRAINING_RECORD_FILE)).unwrap(),
        record_before
    );

    // Another float model, no float model, and both files at once.
    let other_float = Parts {
        model_f32: Some(
            Model {
                quantized: false,
                seed: 9,
                ..Model::tiny()
            }
            .bytes(),
        ),
        ..parts.clone()
    };
    let no_float = Parts {
        model_f32: None,
        ..parts.clone()
    };
    for changed in [&other_float, &no_float] {
        assert_eq!(
            EncoderPackage::write(&paths, &changed.parts())
                .unwrap()
                .outcome,
            WriteOutcome::ExistsWithOtherRecord {
                differing: vec![MODEL_F32_FILE]
            }
        );
    }
    let both = Parts {
        training_record: other.training_record.clone(),
        ..no_float.clone()
    };
    assert_eq!(
        EncoderPackage::write(&paths, &both.parts())
            .unwrap()
            .outcome,
        WriteOutcome::ExistsWithOtherRecord {
            differing: vec![TRAINING_RECORD_FILE, MODEL_F32_FILE]
        }
    );
    assert_eq!(snapshot(&paths.models_dir()), before);
}

/// Eight writers at once, of the same package and of the same encoder with eight
/// training records: one writes, the others find what it wrote, nobody fails, and the
/// package verifies.
#[test]
fn eight_writers_at_once_end_in_one_package_and_distinguishable_outcomes() {
    for same_record in [true, false] {
        let project = Project::new("eight");
        let paths = project.paths();
        let parts: Vec<Parts> = (0..8)
            .map(|writer| Parts {
                training_record: if same_record {
                    Parts::tiny().training_record
                } else {
                    format!(r#"{{"kind":"train","writer":{writer}}}"#).into_bytes()
                },
                ..Parts::tiny()
            })
            .collect();
        let barrier = std::sync::Barrier::new(parts.len());
        let (barrier, paths) = (&barrier, &paths);
        let results: Vec<_> = std::thread::scope(|scope| {
            let writers: Vec<_> = parts
                .iter()
                .map(|parts| {
                    scope.spawn(move || {
                        barrier.wait();
                        EncoderPackage::write(paths, &parts.parts())
                    })
                })
                .collect();
            writers
                .into_iter()
                .map(|writer| writer.join().unwrap())
                .collect()
        });
        let written: Vec<_> = results
            .into_iter()
            .map(|result: Result<_, L2dError>| result.unwrap())
            .collect();

        let count = |wanted: fn(&WriteOutcome) -> bool| {
            written
                .iter()
                .filter(|written| wanted(&written.outcome))
                .count()
        };
        assert_eq!(count(|outcome| *outcome == WriteOutcome::Written), 1);
        if same_record {
            assert_eq!(count(|outcome| *outcome == WriteOutcome::Unchanged), 7);
        } else {
            // A loser's record is not the stored one.
            assert_eq!(
                count(|outcome| matches!(
                    outcome,
                    WriteOutcome::ExistsWithOtherRecord { differing }
                        if differing == &[TRAINING_RECORD_FILE]
                )),
                7
            );
        }
        // Everyone got the one package, and it is the winner's.
        let winner = written
            .iter()
            .position(|written| written.outcome == WriteOutcome::Written)
            .unwrap();
        for one in &written {
            assert_eq!(one.package.identity(), written[winner].package.identity());
            assert_eq!(one.package.files(), written[winner].package.files());
        }
        let dir = written[winner].package.dir();
        assert_eq!(
            std::fs::read(dir.join(TRAINING_RECORD_FILE)).unwrap(),
            parts[winner].training_record
        );
        EncoderPackage::open(paths, dir).unwrap();
        // No temporary directory is left.
        assert_eq!(std::fs::read_dir(paths.encoders_dir()).unwrap().count(), 1);
    }
}

#[test]
fn what_is_in_the_place_and_is_no_such_package_is_refused_and_left_unchanged() {
    let (_project, paths, parts, first) = written("no-overwrite");

    // A damaged package in the place is not repaired by writing over it.
    flip_bit(&first.dir().join(TABLE_FILE), 40);
    let damaged = snapshot(&paths.models_dir());
    let reason = refusal(write(&paths, &parts.parts()));
    assert!(reason.contains("left unchanged"), "{reason}");
    assert!(reason.contains(TABLE_FILE), "{reason}");
    assert_eq!(snapshot(&paths.models_dir()), damaged);
}

#[test]
fn a_directory_left_by_an_interrupted_write_is_no_package_and_is_not_in_the_way() {
    let (_project, paths, parts, first) = written("leftover");
    // What a killed process leaves: a temporary sibling with some of the files.
    let leftover = paths.encoders_dir().join(format!(
        ".tiny-{}.writing-4242-0",
        &first.identity().revision[..12]
    ));
    std::fs::create_dir(&leftover).unwrap();
    std::fs::write(leftover.join(MODEL_INT8_FILE), &parts.model_int8).unwrap();
    std::fs::write(leftover.join(TABLE_FILE), &parts.table[..100]).unwrap();

    // It does not open, half or whole.
    let (item, at) = missing(EncoderPackage::open(&paths, &leftover));
    assert!(item.contains(ENCODER_JSON), "{item}");
    assert_eq!(at, leftover.join(ENCODER_JSON));
    for file in [
        ENCODER_JSON,
        MODEL_INT8_FILE,
        TABLE_FILE,
        TRAINING_RECORD_FILE,
        MODEL_F32_FILE,
    ] {
        std::fs::copy(first.dir().join(file), leftover.join(file)).unwrap();
    }
    let reason = refusal(EncoderPackage::open(&paths, &leftover));
    assert!(reason.contains("directory name"), "{reason}");

    // The completed package is as it was, and writing goes on beside the leftover.
    let opened = EncoderPackage::open(&paths, first.dir()).unwrap();
    assert_eq!(opened.identity(), first.identity());
    let again = write(&paths, &parts.parts()).unwrap();
    assert_eq!(again.identity(), first.identity());
    let other = Parts {
        name: "second".into(),
        ..parts.clone()
    };
    let second = write(&paths, &other.parts()).unwrap();
    assert_eq!(second.identity().name, "second");
    assert!(leftover.is_dir());
}
