//! The documented revision hash and its inputs.
//! Checks both identity-bearing and incidental fields.

use super::*;

// ---------------------------------------------------------------------------------------
// The revision.

/// The documented byte order, computed here without the crate's code.
fn revision_by_hand(arch: &EncoderArch, mode: &str, table: &[u8], model: &[u8]) -> String {
    let mut hash = Sha256::new();
    hash.update(b"l2d-encoder-package/1\n");
    hash.update(arch.input.input_bytes.to_le_bytes());
    hash.update(arch.input.channels.to_le_bytes());
    hash.update(arch.input.batch.to_le_bytes());
    hash.update(u32::from(arch.dimension).to_le_bytes());
    hash.update((mode.len() as u64).to_le_bytes());
    hash.update(mode.as_bytes());
    hash.update((table.len() as u64).to_le_bytes());
    hash.update(table);
    hash.update((model.len() as u64).to_le_bytes());
    hash.update(model);
    hex(&hash.finalize())[..40].to_string()
}

#[test]
fn the_revision_is_the_documented_hash_over_architecture_mode_table_and_model() {
    assert_eq!(REVISION_DOMAIN, b"l2d-encoder-package/1\n");
    let parts = Parts::tiny();
    let revision = EncoderPackage::revision_of(
        &parts.arch,
        parts.input_mode,
        &parts.table,
        &parts.model_int8,
    );
    assert_eq!(revision.len(), 40);
    assert!(
        revision
            .bytes()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
    );
    assert_eq!(
        revision,
        revision_by_hand(&parts.arch, "payload", &parts.table, &parts.model_int8)
    );
    let whole = EncoderPackage::revision_of(
        &parts.arch,
        InputMode::Whole,
        &parts.table,
        &parts.model_int8,
    );
    assert_eq!(
        whole,
        revision_by_hand(&parts.arch, "whole", &parts.table, &parts.model_int8)
    );
}

#[test]
fn every_ingredient_changes_the_revision() {
    let parts = Parts::tiny();
    let of = |arch: &EncoderArch, mode: InputMode, table: &[u8], model: &[u8]| {
        EncoderPackage::revision_of(arch, mode, table, model)
    };
    let base = of(
        &parts.arch,
        parts.input_mode,
        &parts.table,
        &parts.model_int8,
    );
    let mut revisions = vec![("base", base.clone())];

    // One bit of the model, at the start, in the middle and at the end.
    for at in [0, parts.model_int8.len() / 2, parts.model_int8.len() - 1] {
        let mut model = parts.model_int8.clone();
        model[at] ^= 0x01;
        revisions.push((
            "model bit",
            of(&parts.arch, parts.input_mode, &parts.table, &model),
        ));
    }
    // One bit of the table.
    for at in [12, parts.table.len() - 1] {
        let mut table = parts.table.clone();
        table[at] ^= 0x80;
        revisions.push((
            "table bit",
            of(&parts.arch, parts.input_mode, &table, &parts.model_int8),
        ));
    }
    // Every field of the architecture. The revision function hashes what it is given;
    // that a package's description fits its model is checked when it is written.
    let mut arch = parts.arch;
    arch.input.input_bytes += 1;
    revisions.push((
        "input_bytes",
        of(&arch, parts.input_mode, &parts.table, &parts.model_int8),
    ));
    let mut arch = parts.arch;
    arch.input.channels += 1;
    revisions.push((
        "channels",
        of(&arch, parts.input_mode, &parts.table, &parts.model_int8),
    ));
    let mut arch = parts.arch;
    arch.input.batch += 1;
    revisions.push((
        "batch",
        of(&arch, parts.input_mode, &parts.table, &parts.model_int8),
    ));
    let mut arch = parts.arch;
    arch.dimension += 1;
    revisions.push((
        "dimension",
        of(&arch, parts.input_mode, &parts.table, &parts.model_int8),
    ));
    // Two fields exchanged: the fields are hashed in their places, not as a sum.
    let mut arch = parts.arch;
    (arch.input.input_bytes, arch.input.channels) = (arch.input.channels, arch.input.input_bytes);
    revisions.push((
        "fields exchanged",
        of(&arch, parts.input_mode, &parts.table, &parts.model_int8),
    ));
    // The input mode.
    revisions.push((
        "input mode",
        of(
            &parts.arch,
            InputMode::Whole,
            &parts.table,
            &parts.model_int8,
        ),
    ));
    // A byte moved from the end of the table to the start of the model: the lengths are
    // hashed, so the boundary between the two files counts.
    let (mut table, mut model) = (parts.table.clone(), parts.model_int8.clone());
    model.insert(0, table.pop().unwrap());
    revisions.push((
        "boundary",
        of(&parts.arch, parts.input_mode, &table, &model),
    ));

    for (at, (what, revision)) in revisions.iter().enumerate() {
        for (other_what, other) in &revisions[..at] {
            assert_ne!(revision, other, "{what} and {other_what} share a revision");
        }
    }
}

#[test]
fn name_training_record_float_model_and_file_times_do_not_change_the_revision() {
    let project = Project::new("revision-stable");
    let paths = project.paths();
    let parts = Parts::tiny();
    let first = write(&paths, &parts.parts()).unwrap();
    let revision = first.identity().revision.clone();
    assert_eq!(
        revision,
        EncoderPackage::revision_of(
            &parts.arch,
            parts.input_mode,
            &parts.table,
            &parts.model_int8
        )
    );

    // Another name: another directory, the same revision.
    let renamed = Parts {
        name: "other-name".into(),
        ..parts.clone()
    };
    let second = write(&paths, &renamed.parts()).unwrap();
    assert_eq!(second.identity().revision, revision);
    assert_ne!(second.dir(), first.dir());

    // Another training record and no float model, in another project (in the same one
    // the directory would be taken).
    let other_project = Project::new("revision-stable-2");
    let other = Parts {
        training_record: br#"{"kind":"train","seed":8,"note":"another run"}"#.to_vec(),
        model_f32: None,
        ..parts.clone()
    };
    std::thread::sleep(std::time::Duration::from_millis(30));
    let third = write(&other_project.paths(), &other.parts()).unwrap();
    assert_eq!(third.identity().revision, revision);

    // Files rewritten with the same bytes get new times; the package still opens under
    // the same revision.
    for file in [MODEL_INT8_FILE, TABLE_FILE, TRAINING_RECORD_FILE] {
        let path = first.dir().join(file);
        let bytes = std::fs::read(&path).unwrap();
        std::fs::write(&path, bytes).unwrap();
    }
    let reopened = EncoderPackage::open(&paths, first.dir()).unwrap();
    assert_eq!(reopened.identity().revision, revision);
}
