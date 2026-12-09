//! A scorer stored in the form before task 1.11, without a hash file and in format 1:
//! its revision does not depend on the hashes, saving the same model over it adds the
//! hashes, and hashes merged into one fitted on another input are marked incomplete.
//! With `make_earlier_form` and `rename_fitting_input`, which only these tests name.

use super::*;

/// Rewrites a saved scorer into the form before task 1.11: no hash file, format 1, no
/// `fitted_texts` entry.
fn make_earlier_form(dir: &Path) {
    std::fs::remove_file(dir.join(FITTED_TEXTS_FILE)).unwrap();
    let mut manifest: serde_json::Value =
        serde_json::from_slice(&std::fs::read(dir.join(MANIFEST_FILE)).unwrap()).unwrap();
    let object = manifest.as_object_mut().unwrap();
    object.insert("format".into(), 1.into());
    assert!(object.remove("fitted_texts").is_some());
    std::fs::write(
        dir.join(MANIFEST_FILE),
        serde_json::to_string_pretty(&manifest).unwrap(),
    )
    .unwrap();
}

#[test]
fn the_revision_does_not_depend_on_the_hashes() {
    let scorer = fitted();
    let scratch = Scratch::new("revision");
    let dir = scorer.save(&scratch.paths(), "texts").unwrap();
    make_earlier_form(&dir);
    let earlier = BaselineScorer::load(&dir).expect("the earlier form loads");
    assert_eq!(earlier.revision(), scorer.revision());
    assert!(!earlier.has_fitted_text_hashes());
    assert_eq!(earlier.was_fitted_on_text("anything"), None);
    assert_eq!(earlier.weights(), scorer.weights());
}

#[test]
fn saving_the_same_model_over_the_earlier_form_adds_the_hashes() {
    let scorer = fitted();
    let scratch = Scratch::new("upgrade");
    let dir = scorer.save(&scratch.paths(), "texts").unwrap();
    let weights = std::fs::read(dir.join(WEIGHTS_FILE)).unwrap();
    make_earlier_form(&dir);
    assert_eq!(files_of(&dir), [MANIFEST_FILE, WEIGHTS_FILE]);

    assert_eq!(scorer.save(&scratch.paths(), "texts").unwrap(), dir);
    assert_eq!(
        files_of(&dir),
        [MANIFEST_FILE, FITTED_TEXTS_FILE, WEIGHTS_FILE],
        "nothing temporary is left"
    );
    let loaded = BaselineScorer::load(&dir).unwrap();
    assert_eq!(&loaded, scorer);
    assert_eq!(std::fs::read(dir.join(WEIGHTS_FILE)).unwrap(), weights);

    // Saving again changes no file.
    let manifest = std::fs::read(dir.join(MANIFEST_FILE)).unwrap();
    assert_eq!(scorer.save(&scratch.paths(), "texts").unwrap(), dir);
    assert_eq!(std::fs::read(dir.join(MANIFEST_FILE)).unwrap(), manifest);

    // A scorer of the earlier form saved over the present form takes nothing away.
    let other = Scratch::new("upgrade-earlier");
    let earlier_dir = scorer.save(&other.paths(), "texts").unwrap();
    make_earlier_form(&earlier_dir);
    let earlier = BaselineScorer::load(&earlier_dir).unwrap();
    assert_eq!(earlier.save(&scratch.paths(), "texts").unwrap(), dir);
    assert_eq!(BaselineScorer::load(&dir).unwrap(), loaded);
}

/// Rewrites the first fitting input of a saved scorer as another input: another path
/// and another content hash.
fn rename_fitting_input(dir: &Path) {
    let mut manifest: serde_json::Value =
        serde_json::from_slice(&std::fs::read(dir.join(MANIFEST_FILE)).unwrap()).unwrap();
    let input = &mut manifest["fitting_inputs"][0];
    input["source_path"] = "earlier.csv".into();
    input["content_sha256"] = "e".repeat(64).into();
    std::fs::write(
        dir.join(MANIFEST_FILE),
        serde_json::to_string_pretty(&manifest).unwrap(),
    )
    .unwrap();
}

#[test]
fn hashes_merged_into_an_earlier_form_fitted_on_another_input_are_marked_incomplete() {
    let scorer = fitted();
    assert_eq!(scorer.fitted_text_hashes_complete(), Some(true));

    // The earlier form names an input this fit did not read: its texts are unknown.
    let scratch = Scratch::new("incomplete");
    let dir = scorer.save(&scratch.paths(), "texts").unwrap();
    make_earlier_form(&dir);
    rename_fitting_input(&dir);
    let earlier = BaselineScorer::load(&dir).unwrap();
    assert_eq!(earlier.fitted_text_hashes_complete(), None);

    assert_eq!(scorer.save(&scratch.paths(), "texts").unwrap(), dir);
    let merged = BaselineScorer::load(&dir).unwrap();
    assert_eq!(merged.fitted_text_hashes(), Some(168));
    assert_eq!(
        merged.fitted_text_hashes_complete(),
        Some(false),
        "the hashes cover the new fit only, not the earlier input"
    );
    assert_eq!(merged.fitting_inputs().len(), 2);
    let manifest: serde_json::Value =
        serde_json::from_slice(&std::fs::read(dir.join(MANIFEST_FILE)).unwrap()).unwrap();
    assert_eq!(manifest["fitted_texts"]["complete"], false);

    // It stays incomplete, whoever saves over it again, and a complete set merged
    // into another directory of the incomplete one becomes incomplete too.
    assert_eq!(scorer.save(&scratch.paths(), "texts").unwrap(), dir);
    assert_eq!(merged.save(&scratch.paths(), "texts").unwrap(), dir);
    let again = BaselineScorer::load(&dir).unwrap();
    assert_eq!(again, merged);
    let other = Scratch::new("incomplete-spread");
    let other_dir = scorer.save(&other.paths(), "texts").unwrap();
    assert_eq!(merged.save(&other.paths(), "texts").unwrap(), other_dir);
    assert_eq!(
        BaselineScorer::load(&other_dir)
            .unwrap()
            .fitted_text_hashes_complete(),
        Some(false)
    );

    // The earlier form fitted on the very input of this fit: the hashes cover it.
    let same = Scratch::new("complete");
    let same_dir = scorer.save(&same.paths(), "texts").unwrap();
    make_earlier_form(&same_dir);
    assert_eq!(scorer.save(&same.paths(), "texts").unwrap(), same_dir);
    let upgraded = BaselineScorer::load(&same_dir).unwrap();
    assert_eq!(upgraded.fitted_text_hashes_complete(), Some(true));
    let manifest: serde_json::Value =
        serde_json::from_slice(&std::fs::read(same_dir.join(MANIFEST_FILE)).unwrap()).unwrap();
    assert_eq!(manifest["fitted_texts"]["complete"], true);

    // An earlier form that names no input at all has unknown provenance: incomplete.
    let unknown = Scratch::new("unknown");
    let unknown_dir = scorer.save(&unknown.paths(), "texts").unwrap();
    make_earlier_form(&unknown_dir);
    let mut manifest: serde_json::Value =
        serde_json::from_slice(&std::fs::read(unknown_dir.join(MANIFEST_FILE)).unwrap()).unwrap();
    manifest["fitting_inputs"] = serde_json::json!([]);
    std::fs::write(
        unknown_dir.join(MANIFEST_FILE),
        serde_json::to_string_pretty(&manifest).unwrap(),
    )
    .unwrap();
    assert_eq!(scorer.save(&unknown.paths(), "texts").unwrap(), unknown_dir);
    assert_eq!(
        BaselineScorer::load(&unknown_dir)
            .unwrap()
            .fitted_text_hashes_complete(),
        Some(false)
    );
}
