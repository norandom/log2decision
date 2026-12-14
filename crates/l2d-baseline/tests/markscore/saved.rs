//! Sections Saved with the mark set, the de-selections, the rules and the fitting-text
//! hashes, and Determinism, with their banners: the score survives save and load with
//! its mark set and rules, its revision covers the rules and the marks, a plain scorer
//! is saved as before, and two fits give the same scorer, counts and saved files.

use super::*;

// ---------------------------------------------------------------------------------------
// Saved with the mark set, the de-selections, the rules and the fitting-text hashes
// ---------------------------------------------------------------------------------------

#[test]
fn the_score_survives_save_and_load_with_its_mark_set_and_rules() {
    let scratch = Scratch::new("save-load");
    let paths = scratch.project("project");
    let (logs, summary, mut budget) = read_fixture();
    let mut set = mark("attacks", Label::Bad, regex(SQL_INJECTION), &logs, &summary);
    set.deselect(&[set.positions()[1]]).unwrap();
    set.set_redactions(vec![literal(HOST), literal(ANADIR)])
        .unwrap();
    let fit = fit_from_marks(
        &set,
        None,
        RedactionInput::File {
            logs: &logs,
            summary: &summary,
        },
        &settings(),
        &mut budget,
    )
    .unwrap();
    let dir = fit.scorer.save(&paths, "attacks-score").unwrap();
    assert!(dir.join("mark-set.json").is_file());
    assert!(!dir.join("other-mark-set.json").exists());
    let manifest: serde_json::Value =
        serde_json::from_slice(&std::fs::read(dir.join("baseline.json")).unwrap()).unwrap();
    assert_eq!(manifest["format"], 3);
    let entry = &manifest["mark_set"];
    assert_eq!(entry["name"], "attacks");
    assert_eq!(entry["label"], "bad");
    assert_eq!(entry["other"]["kind"], "unmarked");
    assert_eq!(entry["deselected"], 1);
    assert_eq!(
        entry["sha256"].as_str().unwrap(),
        format!(
            "{:x}",
            Sha256::digest(std::fs::read(dir.join("mark-set.json")).unwrap())
        )
    );
    let rules = RedactionRules::of_mark_set(&set, &budget).unwrap();
    assert_eq!(manifest["redactions"]["sha256"], rules.content_sha256());
    assert_eq!(manifest["redactions"]["rules"].as_array().unwrap().len(), 2);
    // The copy of the mark set holds the de-selection and the rules.
    let copy: serde_json::Value =
        serde_json::from_slice(&std::fs::read(dir.join("mark-set.json")).unwrap()).unwrap();
    assert_eq!(copy["deselected"].as_array().unwrap().len(), 1);
    assert_eq!(copy["redactions"].as_array().unwrap().len(), 2);

    let loaded = BaselineScorer::load_under(&paths, &dir).unwrap();
    assert_eq!(loaded.revision(), fit.scorer.revision());
    assert_eq!(loaded.rules().content_sha256(), rules.content_sha256());
    let origin = loaded.mark_set_origin().unwrap();
    assert!(origin.marks().try_eq(&set).unwrap());
    assert_eq!(
        origin.counts(),
        fit.scorer.mark_set_origin().unwrap().counts()
    );
    assert_eq!(loaded.fitted_text_hashes(), Some(168));
    for text in texts(&logs) {
        assert_eq!(
            loaded.ratio(&text).to_bits(),
            fit.scorer.ratio(&text).to_bits()
        );
        assert_eq!(
            loaded.was_fitted_on_text(&text),
            fit.scorer.was_fitted_on_text(&text)
        );
    }
    assert!(loaded.held_bytes() >= rules.held_bytes());
    assert!(BaselineScorer::load_bytes(&dir) > 0);
    // Saving again is the same directory and changes nothing.
    let before = std::fs::read(dir.join("baseline.json")).unwrap();
    assert_eq!(loaded.save(&paths, "attacks-score").unwrap(), dir);
    assert_eq!(std::fs::read(dir.join("baseline.json")).unwrap(), before);

    // A copy of the mark set that was changed is refused.
    let path = dir.join("mark-set.json");
    let mut bytes = std::fs::read(&path).unwrap();
    bytes.push(b'\n');
    std::fs::write(&path, bytes).unwrap();
    assert!(matches!(
        BaselineScorer::load_under(&paths, &dir),
        Err(L2dError::Refused { .. })
    ));
}

#[test]
fn the_revision_covers_the_rules_and_the_marks() {
    let (logs, summary, mut budget) = read_fixture();
    let input = || RedactionInput::File {
        logs: &logs,
        summary: &summary,
    };
    let mut set = mark("attacks", Label::Bad, regex(SQL_INJECTION), &logs, &summary);
    let none = fit_from_marks(&set, None, input(), &settings(), &mut budget).unwrap();
    set.set_redactions(vec![literal(HOST)]).unwrap();
    let host = fit_from_marks(&set, None, input(), &settings(), &mut budget).unwrap();
    set.set_redactions(vec![literal(ANADIR)]).unwrap();
    let anadir = fit_from_marks(&set, None, input(), &settings(), &mut budget).unwrap();
    let revisions = [
        none.scorer.revision(),
        host.scorer.revision(),
        anadir.scorer.revision(),
    ];
    assert_ne!(revisions[0], revisions[1]);
    assert_ne!(revisions[1], revisions[2]);
    assert_ne!(revisions[0], revisions[2]);
    // A plain fit of the same rows is another model description: no marks, no rules.
    let plain = BaselineScorer::fit_with(
        &none.logs,
        std::slice::from_ref(&summary),
        &settings().baseline,
        &budget,
    )
    .unwrap();
    assert_ne!(plain.revision(), none.scorer.revision());
    assert!(plain.mark_set_origin().is_none());
    assert!(plain.rules().is_empty());
    // The same weights: marks without rules fit what a plain fit of their rows fits.
    let bits = |scorer: &BaselineScorer| -> Vec<u64> {
        scorer.weights().iter().map(|w| w.to_bits()).collect()
    };
    assert_eq!(bits(&plain), bits(&none.scorer));
    // A de-selection is part of the marks and so of the revision.
    let mut fewer = mark("attacks", Label::Bad, regex(SQL_INJECTION), &logs, &summary);
    fewer.deselect(&[fewer.positions()[0]]).unwrap();
    let fewer = fit_from_marks(&fewer, None, input(), &settings(), &mut budget).unwrap();
    assert_ne!(fewer.scorer.revision(), none.scorer.revision());
}

#[test]
fn a_plain_scorer_is_saved_as_before() {
    let scratch = Scratch::new("plain");
    let paths = scratch.project("project");
    let (logs, summary, budget) = read_fixture();
    let scorer = BaselineScorer::fit_with(
        &logs,
        std::slice::from_ref(&summary),
        &settings().baseline,
        &budget,
    )
    .unwrap();
    let redacted_none = BaselineScorer::fit_redacted_with(
        &logs,
        std::slice::from_ref(&summary),
        &settings().baseline,
        &RedactionRules::none(),
        &budget,
    )
    .unwrap();
    assert_eq!(scorer.revision(), redacted_none.revision());
    let dir = scorer.save(&paths, "plain").unwrap();
    let manifest: serde_json::Value =
        serde_json::from_slice(&std::fs::read(dir.join("baseline.json")).unwrap()).unwrap();
    assert_eq!(manifest["format"], 2);
    assert!(manifest.get("mark_set").is_none());
    assert!(manifest.get("redactions").is_none());
    assert!(!dir.join("mark-set.json").exists());
}

// ---------------------------------------------------------------------------------------
// Determinism
// ---------------------------------------------------------------------------------------

#[test]
fn fitting_from_marks_is_deterministic() {
    let scratch = Scratch::new("deterministic");
    let (logs, summary, mut budget) = read_fixture();
    let mut set = mark("attacks", Label::Bad, regex(SQL_INJECTION), &logs, &summary);
    set.set_redactions(vec![literal(HOST), literal(ANADIR)])
        .unwrap();
    let mut fits = Vec::new();
    for _ in 0..2 {
        fits.push(
            fit_from_marks(
                &set,
                None,
                RedactionInput::File {
                    logs: &logs,
                    summary: &summary,
                },
                &settings(),
                &mut budget,
            )
            .unwrap(),
        );
    }
    assert_eq!(fits[0].scorer, fits[1].scorer);
    assert_eq!(fits[0].counts, fits[1].counts);
    let mut saved = Vec::new();
    for (index, fit) in fits.iter().enumerate() {
        let paths = scratch.project(&format!("p{index}"));
        let dir = fit.scorer.save(&paths, "score").unwrap();
        let mut files: Vec<(String, Vec<u8>)> = std::fs::read_dir(&dir)
            .unwrap()
            .map(|entry| {
                let entry = entry.unwrap();
                (
                    entry.file_name().to_string_lossy().into_owned(),
                    std::fs::read(entry.path()).unwrap(),
                )
            })
            .collect();
        files.sort();
        saved.push((dir.file_name().unwrap().to_owned(), files));
    }
    assert_eq!(saved[0], saved[1]);
}
