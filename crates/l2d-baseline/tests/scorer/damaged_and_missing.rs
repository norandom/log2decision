//! Tests of section Save and load, whose banner is in `save_and_load.rs`: a flipped
//! byte in the weights file, changed settings or bias, truncated weights or a renamed
//! directory make a load refuse, and a missing scorer, or a file of one, names the item
//! and where it was expected.

use super::*;

#[test]
fn a_flipped_byte_in_the_weights_file_makes_load_refuse() {
    let scorer = fitted_small();
    let scratch = Scratch::new("flipped");
    let dir = scorer.save(&scratch.paths(), "flipped").unwrap();
    let weights = dir.join(WEIGHTS_FILE);
    let original = std::fs::read(&weights).unwrap();

    // A weight that is not zero, so the model really changes; and the very last byte.
    let used = scorer.weights().iter().position(|w| *w != 0.0).unwrap();
    for position in [used * 8, original.len() - 1] {
        let mut bytes = original.clone();
        bytes[position] ^= 0x01;
        std::fs::write(&weights, &bytes).unwrap();
        match BaselineScorer::load(&dir) {
            Err(L2dError::Refused { reason }) => {
                assert!(reason.contains("does not match its revision"), "{reason}");
                assert!(reason.contains(scorer.revision()), "{reason}");
            }
            other => panic!("byte {position} flipped: expected a refusal, got {other:?}"),
        }
    }
    std::fs::write(&weights, &original).unwrap();
    assert!(BaselineScorer::load(&dir).is_ok());
}

#[test]
fn changed_settings_bias_or_truncated_weights_make_load_refuse() {
    let scorer = fitted_small();
    let scratch = Scratch::new("tampered");
    let dir = scorer.save(&scratch.paths(), "tampered").unwrap();
    let manifest_path = dir.join(MANIFEST_FILE);
    let original = std::fs::read_to_string(&manifest_path).unwrap();
    let refused = |what: &str| match BaselineScorer::load(&dir) {
        Err(L2dError::Refused { reason }) => reason,
        other => panic!("{what}: expected a refusal, got {other:?}"),
    };

    // Another penalty in the settings: the files no longer give the stated revision.
    let l2 = format!("{:016x}", 1.0f64.to_bits());
    assert!(original.contains(&l2));
    std::fs::write(
        &manifest_path,
        original.replace(&l2, &format!("{:016x}", 2.0f64.to_bits())),
    )
    .unwrap();
    assert!(refused("l2").contains("does not match its revision"));

    // Another bias.
    let bias = format!("{:016x}", scorer.bias().to_bits());
    let other = format!("{:016x}", (scorer.bias() + 1.0).to_bits());
    std::fs::write(&manifest_path, original.replace(&bias, &other)).unwrap();
    assert!(refused("bias").contains("does not match its revision"));

    // Not JSON at all.
    std::fs::write(&manifest_path, "not json").unwrap();
    assert!(refused("manifest").contains("baseline.json is not readable"));
    std::fs::write(&manifest_path, &original).unwrap();

    // A weights file of the wrong length.
    let weights = dir.join(WEIGHTS_FILE);
    let bytes = std::fs::read(&weights).unwrap();
    std::fs::write(&weights, &bytes[..bytes.len() - 8]).unwrap();
    let reason = refused("truncated weights");
    assert!(reason.contains("weights.bin has 32760 bytes"), "{reason}");
    std::fs::write(&weights, &bytes).unwrap();
    assert!(BaselineScorer::load(&dir).is_ok());

    // A directory renamed to another revision prefix.
    let renamed = dir.with_file_name("tampered-000000000000");
    std::fs::rename(&dir, &renamed).unwrap();
    match BaselineScorer::load(&renamed) {
        Err(L2dError::Refused { reason }) => assert!(reason.contains("directory name"), "{reason}"),
        other => panic!("renamed: expected a refusal, got {other:?}"),
    }
}

#[test]
fn a_missing_scorer_names_the_item_and_where_it_was_expected() {
    let scratch = Scratch::new("missing");
    let paths = scratch.paths();
    let absent = paths.baseline_dir("absent", "0123456789abcdef");
    match BaselineScorer::load(&absent) {
        Err(error @ L2dError::Missing { .. }) => {
            assert_eq!(error.exit_code(), 3);
            let message = error.to_string();
            assert!(message.contains("baseline scorer"), "{message}");
            assert!(message.contains(&absent.display().to_string()), "{message}");
        }
        other => panic!("expected a missing item, got {other:?}"),
    }

    // A directory that lacks one of its files names that file.
    let dir = fitted_small().save(&paths, "partial").unwrap();
    std::fs::remove_file(dir.join(WEIGHTS_FILE)).unwrap();
    match BaselineScorer::load(&dir) {
        Err(L2dError::Missing { item, expected_at }) => {
            assert!(item.contains("weights.bin"), "{item}");
            assert_eq!(expected_at, dir.join(WEIGHTS_FILE));
        }
        other => panic!("expected a missing file, got {other:?}"),
    }
}
