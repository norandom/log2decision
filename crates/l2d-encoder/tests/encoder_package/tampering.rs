//! The Tampering section, including changed files and JSON.
//! Checks file identity, names and verification when loading.

use super::*;

// ---------------------------------------------------------------------------------------
// Tampering.

#[test]
fn one_altered_byte_in_any_file_is_refused_naming_the_file() {
    for file in [
        MODEL_INT8_FILE,
        TABLE_FILE,
        TRAINING_RECORD_FILE,
        MODEL_F32_FILE,
    ] {
        let (_project, paths, _parts, written) = written("tamper-bit");
        let path = written.dir().join(file);
        let length = std::fs::metadata(&path).unwrap().len() as usize;
        for at in [0, length / 2, length - 1] {
            flip_bit(&path, at);
            let reason = refusal(EncoderPackage::open(&paths, written.dir()));
            assert!(reason.contains(file), "{file} at {at}: {reason}");
            assert!(reason.contains("SHA-256"), "{file} at {at}: {reason}");
            flip_bit(&path, at);
        }
        // Restored, it opens again.
        EncoderPackage::open(&paths, written.dir()).unwrap();
    }
}

#[test]
fn a_file_of_another_size_is_refused_naming_the_file_and_both_sizes() {
    for file in [
        MODEL_INT8_FILE,
        TABLE_FILE,
        TRAINING_RECORD_FILE,
        MODEL_F32_FILE,
    ] {
        let (_project, paths, _parts, written) = written("tamper-size");
        let path = written.dir().join(file);
        let mut bytes = std::fs::read(&path).unwrap();
        let before = bytes.len();
        bytes.push(0);
        std::fs::write(&path, &bytes).unwrap();
        let reason = refusal(EncoderPackage::open(&paths, written.dir()));
        assert!(reason.contains(file), "{reason}");
        assert!(reason.contains(&before.to_string()), "{reason}");
        assert!(reason.contains(&(before + 1).to_string()), "{reason}");

        bytes.truncate(before - 1);
        std::fs::write(&path, &bytes).unwrap();
        let reason = refusal(EncoderPackage::open(&paths, written.dir()));
        assert!(reason.contains(file), "{reason}");
    }
}

#[test]
fn a_missing_file_is_named_with_its_place() {
    for file in [
        ENCODER_JSON,
        MODEL_INT8_FILE,
        TABLE_FILE,
        TRAINING_RECORD_FILE,
        MODEL_F32_FILE,
    ] {
        let (_project, paths, _parts, written) = written("missing-file");
        std::fs::remove_file(written.dir().join(file)).unwrap();
        let (item, at) = missing(EncoderPackage::open(&paths, written.dir()));
        assert!(item.contains(file), "{item}");
        assert_eq!(at, written.dir().join(file));
    }
}

#[test]
fn a_missing_package_is_named_with_its_expected_location() {
    let project = Project::new("missing-package");
    let paths = project.paths();
    let dir = paths.encoder_dir("absent", "0123456789abcdef0123456789abcdef01234567");
    let (item, at) = missing(EncoderPackage::open(&paths, &dir));
    assert!(item.contains("encoder package"), "{item}");
    assert_eq!(at, dir);
    // Nothing was created on the way.
    assert!(!paths.models_dir().exists());

    let error = EncoderPackage::open(&paths, &dir).unwrap_err();
    assert_eq!(error.exit_code(), l2d_core::EXIT_MISSING);
    assert!(error.to_string().contains(&dir.display().to_string()));
}

#[test]
fn a_stray_entry_in_the_package_is_refused_naming_it() {
    let (_project, paths, _parts, written) = written("stray");
    std::fs::write(written.dir().join("notes.txt"), b"hello").unwrap();
    let reason = refusal(EncoderPackage::open(&paths, written.dir()));
    assert!(reason.contains("notes.txt"), "{reason}");
    std::fs::remove_file(written.dir().join("notes.txt")).unwrap();

    std::fs::create_dir(written.dir().join("cache")).unwrap();
    let reason = refusal(EncoderPackage::open(&paths, written.dir()));
    assert!(reason.contains("cache"), "{reason}");
    std::fs::remove_dir(written.dir().join("cache")).unwrap();

    // A file of the package that is a directory.
    std::fs::remove_file(written.dir().join(TABLE_FILE)).unwrap();
    std::fs::create_dir(written.dir().join(TABLE_FILE)).unwrap();
    let reason = refusal(EncoderPackage::open(&paths, written.dir()));
    assert!(reason.contains(TABLE_FILE), "{reason}");
}

#[test]
fn an_altered_encoder_json_is_refused() {
    let (_project, paths, parts, written) = written("tamper-json");
    let dir = written.dir().to_path_buf();
    let original = std::fs::read(dir.join(ENCODER_JSON)).unwrap();
    let revision = written.identity().revision.clone();
    let restore = || std::fs::write(dir.join(ENCODER_JSON), &original).unwrap();
    let refused = || refusal(EncoderPackage::open(&paths, &dir));

    // The stored revision: both revisions are named.
    let mut other_revision = revision.clone().into_bytes();
    other_revision[39] = if other_revision[39] == b'0' {
        b'1'
    } else {
        b'0'
    };
    let other_revision = String::from_utf8(other_revision).unwrap();
    edit_json(&dir, &revision, &other_revision);
    let reason = refused();
    assert!(reason.contains(ENCODER_JSON), "{reason}");
    assert!(reason.contains(&revision), "{reason}");
    assert!(reason.contains(&other_revision), "{reason}");
    restore();

    // The input mode: the same files read in the other mode are another encoder.
    edit_json(&dir, "\"payload\"", "\"whole\"");
    let reason = refused();
    assert!(reason.contains(ENCODER_JSON), "{reason}");
    assert!(reason.contains(&revision), "{reason}");
    let as_whole = EncoderPackage::revision_of(
        &parts.arch,
        InputMode::Whole,
        &parts.table,
        &parts.model_int8,
    );
    assert!(reason.contains(&as_whole), "{reason}");
    restore();

    // The name: the directory is named after it.
    edit_json(&dir, "\"name\": \"tiny\"", "\"name\": \"tinz\"");
    let reason = refused();
    assert!(reason.contains("directory name"), "{reason}");
    assert!(reason.contains("tinz"), "{reason}");
    restore();

    // The output dimension of the identity and of the architecture.
    edit_json(
        &dir,
        "\"dimension\": 4\n  },\n  \"arch\"",
        "\"dimension\": 5\n  },\n  \"arch\"",
    );
    let reason = refused();
    assert!(reason.contains("dimension"), "{reason}");
    restore();

    // What the file says about the model: the model file decides.
    edit_json(&dir, "\"zero_point\": 128", "\"zero_point\": 127");
    let reason = refused();
    assert!(reason.contains(ENCODER_JSON), "{reason}");
    assert!(reason.contains(MODEL_INT8_FILE), "{reason}");
    assert!(
        reason.contains(
            "states the quantized input as `x_q` uint8 with scale 0.015625 and zero point \
             127, but in model.int8.onnx it is `x_q` uint8 with scale 0.015625 and zero point \
             128"
        ),
        "{reason}"
    );
    assert!(!reason.contains('{'), "{reason}");
    restore();
    edit_json(&dir, "0.015625", "0.015626");
    let reason = refused();
    assert!(reason.contains(MODEL_INT8_FILE), "{reason}");
    restore();
    edit_json(&dir, "\"name\": \"x\"", "\"name\": \"y\"");
    let reason = refused();
    assert!(reason.contains(MODEL_INT8_FILE), "{reason}");
    restore();

    // A recorded hash and a recorded size.
    let record_hash = hex(&Sha256::digest(&parts.training_record));
    let mut other_hash = record_hash.clone().into_bytes();
    other_hash[0] = if other_hash[0] == b'0' { b'1' } else { b'0' };
    edit_json(
        &dir,
        &record_hash,
        std::str::from_utf8(&other_hash).unwrap(),
    );
    let reason = refused();
    assert!(reason.contains(TRAINING_RECORD_FILE), "{reason}");
    restore();

    // Bytes that change no value: the file must be exactly what the tool writes.
    let mut spaced = original.clone();
    spaced.push(b'\n');
    std::fs::write(dir.join(ENCODER_JSON), &spaced).unwrap();
    let reason = refused();
    assert!(reason.contains(ENCODER_JSON), "{reason}");
    restore();
    edit_json(&dir, "\"format\": 1", "\"format\":  1");
    let reason = refused();
    assert!(reason.contains(ENCODER_JSON), "{reason}");
    restore();

    // Another format or kind.
    edit_json(&dir, "\"format\": 1", "\"format\": 2");
    let reason = refused();
    assert!(reason.contains("format 2"), "{reason}");
    restore();
    edit_json(&dir, "\"l2d-encoder\"", "\"l2d-baseline\"");
    let reason = refused();
    assert!(reason.contains("l2d-baseline"), "{reason}");
    restore();

    // Not JSON at all, and empty.
    std::fs::write(dir.join(ENCODER_JSON), b"{ not json").unwrap();
    let reason = refused();
    assert!(reason.contains(ENCODER_JSON), "{reason}");
    std::fs::write(dir.join(ENCODER_JSON), b"").unwrap();
    let reason = refused();
    assert!(reason.contains(ENCODER_JSON), "{reason}");

    restore();
    EncoderPackage::open(&paths, &dir).unwrap();
}

#[test]
fn a_renamed_package_directory_is_refused() {
    let (_project, paths, _parts, written) = written("renamed");
    let revision = &written.identity().revision;
    for other in [
        format!("tiny-{}", "0".repeat(12)),
        format!("tinz-{}", &revision[..12]),
        format!("tiny-{}", &revision[..11]),
        format!("tiny-{revision}"),
    ] {
        let moved = paths.encoders_dir().join(&other);
        std::fs::rename(written.dir(), &moved).unwrap();
        let reason = refusal(EncoderPackage::open(&paths, &moved));
        assert!(reason.contains("directory name"), "{reason}");
        assert!(reason.contains(&other), "{reason}");
        assert!(
            reason.contains(&format!("tiny-{}", &revision[..12])),
            "{reason}"
        );
        std::fs::rename(&moved, written.dir()).unwrap();
    }
    EncoderPackage::open(&paths, written.dir()).unwrap();
}

#[test]
fn opening_never_writes() {
    let (project, paths, _parts, written) = written("read-only");
    let before = snapshot(&project.root);
    for _ in 0..2 {
        EncoderPackage::open(&paths, written.dir()).unwrap();
    }
    // Refusals do not write either.
    flip_bit(&written.dir().join(MODEL_INT8_FILE), 3);
    let damaged = snapshot(&project.root);
    refusal(EncoderPackage::open(&paths, written.dir()));
    assert_eq!(snapshot(&project.root), damaged);
    flip_bit(&written.dir().join(MODEL_INT8_FILE), 3);
    assert_eq!(
        snapshot(&project.root)
            .iter()
            .map(|(path, dir, bytes, _)| (path.clone(), *dir, *bytes))
            .collect::<Vec<_>>(),
        before
            .iter()
            .map(|(path, dir, bytes, _)| (path.clone(), *dir, *bytes))
            .collect::<Vec<_>>()
    );
}

#[test]
fn the_model_is_read_back_only_as_verified() {
    let (_project, paths, parts, written) = written("read-model");
    let opened = EncoderPackage::open(&paths, written.dir()).unwrap();
    assert_eq!(opened.read_model().unwrap(), parts.model_int8);

    // Altered after the package was opened: the bytes are not handed out.
    flip_bit(&opened.model_path(), 9);
    match opened.read_model() {
        Err(L2dError::Refused { reason }) => {
            assert!(reason.contains(MODEL_INT8_FILE), "{reason}")
        }
        other => panic!("expected a refusal, got {other:?}"),
    }
    std::fs::remove_file(opened.model_path()).unwrap();
    match opened.read_model() {
        Err(L2dError::Missing { expected_at, .. }) => {
            assert_eq!(expected_at, opened.model_path())
        }
        other => panic!("expected a missing file, got {other:?}"),
    }
}
