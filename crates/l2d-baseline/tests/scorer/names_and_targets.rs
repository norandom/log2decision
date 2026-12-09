//! Tests of section Save and load, whose banner is in `save_and_load.rs`: unusable
//! scorer names are rejected and nothing is written, targets outside the model
//! directory are refused, and saving again keeps the directory as it was; a foreign
//! directory is not overwritten.

use super::*;

#[test]
fn unusable_scorer_names_are_rejected_and_nothing_is_written() {
    let scorer = fitted_small();
    let scratch = Scratch::new("names");
    let paths = scratch.paths();
    let too_long = "n".repeat(65);
    for name in [
        "",
        ".",
        "..",
        ".hidden",
        "../escape",
        "..\\escape",
        "a/b",
        "a\\b",
        "C:evil",
        "with space",
        "tab\tname",
        "nul\0name",
        "ümlaut",
        "semi;colon",
        too_long.as_str(),
    ] {
        match scorer.save(&paths, name) {
            Err(error @ L2dError::InvalidInput { .. }) => assert_eq!(error.exit_code(), 2),
            other => panic!("name {name:?}: expected invalid input, got {other:?}"),
        }
    }
    assert!(
        !paths.models_dir().exists(),
        "a rejected name must not create anything"
    );
    assert!(std::fs::read_dir(&scratch.root).unwrap().next().is_none());

    // The longest accepted name, with every allowed kind of character.
    let name = format!("A-z_0.9{}", "n".repeat(57));
    assert_eq!(name.len(), 64);
    let dir = scorer.save(&paths, &name).unwrap();
    assert!(paths.is_under_models(&dir));
    assert!(BaselineScorer::load(&dir).is_ok());
}

#[test]
fn targets_outside_the_model_directory_are_refused() {
    let scorer = fitted_small();
    let scratch = Scratch::new("outside");
    // A root written with a parent-directory component is not accepted as a model
    // location (the check of `ProjectPaths::is_under_models` is lexical).
    let odd = ProjectPaths::new(scratch.root.join("inner").join(".."));
    match scorer.save(&odd, "odd") {
        Err(L2dError::Refused { reason }) => {
            assert!(reason.contains("model directory"), "{reason}")
        }
        other => panic!("expected a refusal, got {other:?}"),
    }
    assert!(std::fs::read_dir(&scratch.root).unwrap().next().is_none());

    // Reading through the project paths refuses a directory outside `models/`.
    let paths = scratch.paths();
    let dir = scorer.save(&paths, "inside").unwrap();
    let copy = scratch
        .root
        .join("elsewhere")
        .join(dir.file_name().unwrap());
    std::fs::create_dir_all(&copy).unwrap();
    for file in [MANIFEST_FILE, WEIGHTS_FILE] {
        std::fs::copy(dir.join(file), copy.join(file)).unwrap();
    }
    match BaselineScorer::load_under(&paths, &copy) {
        Err(L2dError::Refused { reason }) => {
            assert!(reason.contains("model directory"), "{reason}")
        }
        other => panic!("expected a refusal, got {other:?}"),
    }
    assert!(BaselineScorer::load_under(&paths, &dir).is_ok());
}

#[test]
fn saving_again_keeps_the_directory_and_a_foreign_directory_is_not_overwritten() {
    let scorer = fitted_small();
    let scratch = Scratch::new("again");
    let paths = scratch.paths();
    let dir = scorer.save(&paths, "again").unwrap();
    let before = std::fs::read(dir.join(MANIFEST_FILE)).unwrap();
    assert_eq!(scorer.save(&paths, "again").unwrap(), dir);
    assert_eq!(std::fs::read(dir.join(MANIFEST_FILE)).unwrap(), before);

    // The target exists but holds something else: refused, left as it was.
    std::fs::write(dir.join(MANIFEST_FILE), "something else").unwrap();
    match scorer.save(&paths, "again") {
        Err(L2dError::Refused { reason }) => assert!(reason.contains("left unchanged"), "{reason}"),
        other => panic!("expected a refusal, got {other:?}"),
    }
    assert_eq!(
        std::fs::read(dir.join(MANIFEST_FILE)).unwrap(),
        b"something else"
    );
    let entries = std::fs::read_dir(paths.baselines_dir()).unwrap().count();
    assert_eq!(entries, 1, "no temporary directory is left behind");
}
