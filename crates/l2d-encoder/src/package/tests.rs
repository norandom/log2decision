//! Interrupted writes (requirement 3.7). These tests need the observer of a write,
//! which is not public; everything else is tested in `tests/encoder_package/`.

use super::*;

mod resolved_path;

struct Project {
    root: PathBuf,
}

impl Project {
    fn new(tag: &str) -> Self {
        let root = std::env::temp_dir().join(format!(
            "l2d-encoder-package-unit-{tag}-{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&root);
        fs::create_dir_all(&root).unwrap();
        Self { root }
    }
}

impl Drop for Project {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.root);
    }
}

fn fixture(name: &str) -> Vec<u8> {
    fs::read(
        Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures")
            .join(name),
    )
    .unwrap()
}

/// Everything below `dir`: the names, and the sizes and modification times of the
/// files (a directory's time changes when a temporary sibling comes and goes).
fn snapshot(dir: &Path) -> Vec<(PathBuf, u64, std::time::SystemTime)> {
    let mut found = Vec::new();
    let mut pending = vec![dir.to_path_buf()];
    while let Some(next) = pending.pop() {
        for entry in fs::read_dir(&next).unwrap() {
            let entry = entry.unwrap();
            let metadata = entry.metadata().unwrap();
            if metadata.is_dir() {
                pending.push(entry.path());
                found.push((entry.path(), 0, std::time::UNIX_EPOCH));
            } else {
                found.push((entry.path(), metadata.len(), metadata.modified().unwrap()));
            }
        }
    }
    found.sort();
    found
}

fn entries(dir: &Path) -> Vec<String> {
    let mut names: Vec<String> = fs::read_dir(dir)
        .unwrap()
        .map(|entry| entry.unwrap().file_name().into_string().unwrap())
        .collect();
    names.sort();
    names
}

const STEPS: [Progress; 6] = [
    Progress::Started,
    Progress::File(MODEL_INT8_FILE),
    Progress::File(TABLE_FILE),
    Progress::File(TRAINING_RECORD_FILE),
    Progress::File(ENCODER_JSON),
    Progress::Complete,
];

#[test]
fn a_write_that_fails_part_way_leaves_no_half_package_and_no_existing_one_disturbed() {
    let project = Project::new("fails");
    let paths = ProjectPaths::new(&project.root);
    let (model, table) = (
        fixture("spike-enc-b32-int8.onnx"),
        fixture("science-2.1.table.bin"),
    );
    let parts = |name: &'static str, input_mode| PackageParts {
        name,
        arch: EncoderArch::V1,
        input_mode,
        model_int8: &model,
        table: &table,
        training_record: b"{}",
        model_f32: None,
    };

    // Into an empty project: after a failure at any step nothing is left.
    for step in STEPS {
        let mut seen = Vec::new();
        let error = EncoderPackage::write_observed(
            &paths,
            &parts("first", InputMode::Whole),
            &mut |progress| {
                seen.push(progress);
                if progress == step {
                    Err(L2dError::Runtime {
                        detail: format!("the disk is full at {step:?}"),
                    })
                } else {
                    Ok(())
                }
            },
        )
        .unwrap_err();
        assert!(error.to_string().contains("the disk is full"), "{error}");
        assert_eq!(seen.last(), Some(&step));
        assert_eq!(entries(&paths.encoders_dir()), Vec::<String>::new());
    }
    // The observer saw every step in order on the way to the last one.
    let mut seen = Vec::new();
    let first = EncoderPackage::write_observed(
        &paths,
        &parts("first", InputMode::Whole),
        &mut |progress| {
            seen.push(progress);
            Ok(())
        },
    )
    .unwrap();
    assert_eq!(first.outcome, WriteOutcome::Written);
    let first = first.package;
    assert_eq!(seen, STEPS);
    let completed = snapshot(&paths.models_dir());

    // Beside a completed package: a failed write of another package, and of the same
    // name under another revision, leaves the completed one exactly as it was.
    for name in ["second", "first"] {
        for step in STEPS {
            EncoderPackage::write_observed(
                &paths,
                &parts(name, InputMode::Payload),
                &mut |progress| {
                    if progress == step {
                        Err(L2dError::Runtime {
                            detail: "interrupted".into(),
                        })
                    } else {
                        Ok(())
                    }
                },
            )
            .unwrap_err();
            assert_eq!(snapshot(&paths.models_dir()), completed, "{name} {step:?}");
        }
    }
    let reopened = EncoderPackage::open(&paths, first.dir()).unwrap();
    assert_eq!(reopened.identity(), first.identity());
}

#[test]
fn a_process_that_dies_while_writing_leaves_only_its_temporary_directory() {
    let project = Project::new("dies");
    let paths = ProjectPaths::new(&project.root);
    let (model, table) = (
        fixture("spike-enc-b32-int8.onnx"),
        fixture("science-2.1.table.bin"),
    );
    let parts = |name: &'static str, input_mode| PackageParts {
        name,
        arch: EncoderArch::V1,
        input_mode,
        model_int8: &model,
        table: &table,
        training_record: b"{}",
        model_f32: None,
    };
    let first = EncoderPackage::write(&paths, &parts("first", InputMode::Whole))
        .unwrap()
        .package;
    let completed = snapshot(first.dir());

    // A panic in the observer unwinds through the write as a kill would stop it: the
    // clean-up of a failed write does not run.
    let mut leftovers = Vec::new();
    for (at, step) in STEPS.into_iter().enumerate() {
        let died = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            EncoderPackage::write_observed(
                &paths,
                &parts("second", InputMode::Payload),
                &mut |progress| {
                    if progress == step {
                        panic!("killed at {step:?} (a simulated kill, expected)");
                    }
                    Ok(())
                },
            )
        }));
        assert!(died.is_err());

        // Exactly one more entry: a temporary directory with the files so far.
        let now = entries(&paths.encoders_dir());
        let new: Vec<&String> = now
            .iter()
            .filter(|name| !leftovers.contains(*name) && **name != entries_name(&first))
            .collect();
        assert_eq!(new.len(), 1, "{now:?}");
        let leftover = new[0].clone();
        assert!(leftover.starts_with(".second-"), "{leftover}");
        assert!(leftover.contains(".writing-"), "{leftover}");
        let expected_files = match at {
            0 => 0,
            1..=4 => at,
            _ => 4,
        };
        assert_eq!(
            entries(&paths.encoders_dir().join(&leftover)).len(),
            expected_files,
            "{step:?}"
        );
        // The leftover does not open as a package, complete or not.
        let opened = EncoderPackage::open(&paths, &paths.encoders_dir().join(&leftover));
        assert!(opened.is_err(), "{step:?}");
        leftovers.push(leftover);

        // No package directory of the second encoder exists, and the first is as it
        // was.
        let revision =
            EncoderPackage::revision_of(&EncoderArch::V1, InputMode::Payload, &table, &model);
        let second_dir = paths.encoder_dir("second", &revision);
        assert!(matches!(
            EncoderPackage::open(&paths, &second_dir),
            Err(L2dError::Missing { .. })
        ));
        assert_eq!(snapshot(first.dir()), completed);
    }

    // The next run writes the package beside the leftovers and leaves them alone.
    let second = EncoderPackage::write(&paths, &parts("second", InputMode::Payload)).unwrap();
    assert_eq!(second.outcome, WriteOutcome::Written);
    assert_eq!(second.package.identity().name, "second");
    assert_eq!(entries(&paths.encoders_dir()).len(), 2 + leftovers.len());
    assert_eq!(snapshot(first.dir()), completed);
    EncoderPackage::open(&paths, first.dir()).unwrap();
}

#[test]
fn a_temporary_name_taken_by_a_leftover_is_passed_over() {
    let project = Project::new("temporary");
    let encoders = project.root.join("models").join("encoders");
    fs::create_dir_all(&encoders).unwrap();
    let name = |count: u64| {
        encoders.join(format!(
            ".enc-0123456789ab.writing-{}-{count}",
            std::process::id()
        ))
    };
    // A process that had this process id died at counts 0, 1 and 2; one leftover is
    // a file, which is in the way just the same.
    fs::create_dir(name(0)).unwrap();
    fs::create_dir(name(1)).unwrap();
    fs::write(name(2), b"").unwrap();
    let counter = AtomicU64::new(0);
    let made = create_temporary(&encoders, "enc-0123456789ab", &counter).unwrap();
    assert_eq!(made, name(3));
    assert!(made.is_dir());
    assert_eq!(counter.load(Ordering::Relaxed), 4);
    // The leftovers were not touched.
    assert!(name(0).is_dir() && name(1).is_dir() && name(2).is_file());

    // Bounded: with every name of the next tries taken, the write ends with what to
    // remove, and makes nothing.
    for count in 4..4 + u64::from(TEMPORARY_TRIES) {
        fs::create_dir(name(count)).unwrap();
    }
    let before = entries(&encoders).len();
    match create_temporary(&encoders, "enc-0123456789ab", &counter) {
        Err(L2dError::Runtime { detail }) => {
            assert!(detail.contains(".enc-0123456789ab.writing-*"), "{detail}");
            assert!(detail.contains(&name(4).display().to_string()), "{detail}");
        }
        other => panic!("expected a failure, got {other:?}"),
    }
    assert_eq!(entries(&encoders).len(), before);
    // The count went on, so the next write is past the leftovers.
    let made = create_temporary(&encoders, "enc-0123456789ab", &counter).unwrap();
    assert_eq!(made, name(4 + u64::from(TEMPORARY_TRIES)));
}

/// The place holds a verified package whose whole revision is another than the one
/// to be written (they share the first twelve characters): not `Unchanged`.
#[test]
fn a_package_of_another_whole_revision_in_the_place_is_refused_naming_both() {
    let project = Project::new("collision");
    let paths = ProjectPaths::new(&project.root);
    let (model, table) = (
        fixture("spike-enc-b32-int8.onnx"),
        fixture("science-2.1.table.bin"),
    );
    let first = EncoderPackage::write(
        &paths,
        &PackageParts {
            name: "first",
            arch: EncoderArch::V1,
            input_mode: InputMode::Whole,
            model_int8: &model,
            table: &table,
            training_record: b"{}",
            model_f32: None,
        },
    )
    .unwrap()
    .package;
    let before = snapshot(first.dir());
    let stored = fs::read(first.dir().join(ENCODER_JSON)).unwrap();
    let wanted: Manifest = serde_json::from_slice(&stored).unwrap();
    // The very same description is the same package.
    let same = EncoderPackage::existing(&paths, first.dir(), &wanted).unwrap();
    assert_eq!(same.outcome, WriteOutcome::Unchanged);

    // Another revision with the same first twelve characters and the same files.
    let mut other = wanted.clone();
    let found = wanted.identity.revision.clone();
    let last = if found.ends_with('0') { "1" } else { "0" };
    other.identity.revision = format!("{}{last}", &found[..39]);
    match EncoderPackage::existing(&paths, first.dir(), &other) {
        Err(L2dError::Refused { reason }) => {
            assert!(reason.contains(&found), "{reason}");
            assert!(reason.contains(&other.identity.revision), "{reason}");
            assert!(reason.contains("left unchanged"), "{reason}");
        }
        other => panic!("expected a refusal, got {other:?}"),
    }
    assert_eq!(snapshot(first.dir()), before);
}

fn entries_name(package: &EncoderPackage) -> String {
    package
        .dir()
        .file_name()
        .unwrap()
        .to_string_lossy()
        .into_owned()
}
