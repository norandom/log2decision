//! How package paths are constrained to the model directory.
//! Covers outside paths, links and writes.

use super::*;

// ---------------------------------------------------------------------------------------
// Only under the project's model directory (requirement 10.3).

fn copy_dir(from: &Path, to: &Path) {
    std::fs::create_dir_all(to).unwrap();
    for entry in std::fs::read_dir(from).unwrap() {
        let entry = entry.unwrap();
        std::fs::copy(entry.path(), to.join(entry.file_name())).unwrap();
    }
}

#[test]
fn a_package_outside_the_model_directory_is_refused() {
    let (project, paths, _parts, written) = written("outside");
    let name = written.dir().file_name().unwrap().to_owned();
    let outside_message = |reason: &str| {
        assert!(reason.contains("model directory"), "{reason}");
        assert!(
            reason.contains(&paths.encoders_dir().display().to_string()),
            "{reason}"
        );
    };

    // A complete copy elsewhere in the project, and outside it.
    let elsewhere = project.root.join("elsewhere").join("encoders").join(&name);
    copy_dir(written.dir(), &elsewhere);
    outside_message(&refusal(EncoderPackage::open(&paths, &elsewhere)));
    let other_project = Project::new("outside-other");
    let foreign = other_project.paths().encoders_dir().join(&name);
    copy_dir(written.dir(), &foreign);
    outside_message(&refusal(EncoderPackage::open(&paths, &foreign)));
    // The same directory is fine for its own project.
    EncoderPackage::open(&other_project.paths(), &foreign).unwrap();

    // Below `models/`, but not a package directory of `models/encoders/`.
    let beside = paths.models_dir().join(&name);
    copy_dir(written.dir(), &beside);
    outside_message(&refusal(EncoderPackage::open(&paths, &beside)));
    let nested = paths.encoders_dir().join("group").join(&name);
    copy_dir(written.dir(), &nested);
    outside_message(&refusal(EncoderPackage::open(&paths, &nested)));

    // A path with a parent-directory step, although it ends at the real package.
    let dotted = paths.encoders_dir().join("..").join("encoders").join(&name);
    assert!(dotted.is_dir());
    outside_message(&refusal(EncoderPackage::open(&paths, &dotted)));
    let dotted_root = ProjectPaths::new(project.root.join("elsewhere").join(".."));
    let reason = refusal(EncoderPackage::open(
        &dotted_root,
        &dotted_root.encoders_dir().join(&name),
    ));
    assert!(reason.contains("model directory"), "{reason}");

    // A place that is outside is refused as outside whether or not anything is there.
    let absent = project.root.join("reports").join(&name);
    outside_message(&refusal(EncoderPackage::open(&paths, &absent)));

    EncoderPackage::open(&paths, written.dir()).unwrap();
}

#[test]
fn a_package_reached_through_a_link_is_refused() {
    let (project, paths, _parts, written) = written("linked");
    let name = written.dir().file_name().unwrap().to_owned();

    // The package directory is a link to a complete package outside the project.
    let outside = Project::new("linked-target");
    let target = outside.root.join("store").join(&name);
    copy_dir(written.dir(), &target);
    std::fs::remove_dir_all(written.dir()).unwrap();
    link_dir(written.dir(), &target);
    assert!(written.dir().join(ENCODER_JSON).is_file());
    let reason = refusal(EncoderPackage::open(&paths, written.dir()));
    assert!(reason.contains("link"), "{reason}");
    assert!(
        reason.contains(&paths.encoders_dir().display().to_string()),
        "{reason}"
    );

    // `models/` itself is a link to a directory outside the project.
    let linked_project = Project::new("linked-models");
    let linked_paths = linked_project.paths();
    let models_target = outside.root.join("models");
    copy_dir(&target, &models_target.join("encoders").join(&name));
    link_dir(&linked_paths.models_dir(), &models_target);
    let through = linked_paths.encoders_dir().join(&name);
    assert!(through.join(ENCODER_JSON).is_file());
    let reason = refusal(EncoderPackage::open(&linked_paths, &through));
    assert!(reason.contains("link"), "{reason}");

    // Writing through that link is refused too, and nothing arrives at its target.
    let before = snapshot(&outside.root);
    let other = Parts {
        name: "through-link".into(),
        ..Parts::tiny()
    };
    let reason = refusal(write(&linked_paths, &other.parts()));
    assert!(reason.contains("link"), "{reason}");
    assert_eq!(snapshot(&outside.root), before);
    drop(project);
}

#[test]
fn a_package_is_written_only_below_the_model_directory() {
    let project = Project::new("write-outside");
    let parts = Parts::tiny();
    let dotted = ProjectPaths::new(project.root.join("a").join(".."));
    let reason = refusal(write(&dotted, &parts.parts()));
    assert!(reason.contains("model directory"), "{reason}");
    assert!(snapshot(&project.root).is_empty());
}
