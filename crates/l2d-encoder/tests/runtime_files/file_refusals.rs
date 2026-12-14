//! Missing, unexpected and incorrect runtime files.
//! Checks that one refusal names all problems it finds.

use super::*;

// --- Missing and wrong files ------------------------------------------------------------

#[test]
fn a_missing_file_is_named_with_its_expected_path() {
    let dir = complete("one-missing");
    std::fs::remove_file(dir.join("dispatch.dll")).unwrap();

    for depth in [CheckDepth::Fast, CheckDepth::Full] {
        let error = RuntimeFiles::check_against(&manifest(), &dir, depth).unwrap_err();
        let L2dError::Missing { item, expected_at } = &error else {
            panic!("expected Missing, got {error:?}");
        };
        assert_eq!(expected_at, &dir.join("dispatch.dll"));
        assert!(item.contains("dispatch.dll"), "{item}");
        assert!(item.contains("2.0.0"), "the release is named: {item}");
        assert_eq!(error.exit_code(), l2d_core::EXIT_MISSING);
        assert!(!dir.join(RECEIPT_FILE).exists());
    }
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn every_missing_file_is_named_with_its_expected_path() {
    let dir = complete("two-missing");
    std::fs::remove_file(dir.join("provider.dll")).unwrap();
    std::fs::remove_file(dir.join("dispatch.dll")).unwrap();

    let error = fast(&dir).unwrap_err();
    let L2dError::Missing { item, expected_at } = &error else {
        panic!("expected Missing, got {error:?}");
    };
    // The first in manifest order is the error's location; the message names both paths.
    assert_eq!(expected_at, &dir.join("provider.dll"));
    let message = error.to_string();
    assert!(
        message.contains(&dir.join("provider.dll").display().to_string()),
        "{message}"
    );
    assert!(
        message.contains(&dir.join("dispatch.dll").display().to_string()),
        "{message}"
    );
    assert!(item.contains("2 of 3"), "{item}");
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn a_missing_directory_is_named() {
    let dir = scratch("no-directory").join("ryzenai");
    let error = fast(&dir).unwrap_err();
    let L2dError::Missing { item, expected_at } = &error else {
        panic!("expected Missing, got {error:?}");
    };
    assert_eq!(expected_at, &dir);
    assert!(item.contains("runtime directory"), "{item}");
    std::fs::remove_dir_all(dir.parent().unwrap()).unwrap();
}

#[test]
fn a_folder_named_like_a_required_file_is_refused_as_not_a_file() {
    let dir = complete("folder");
    std::fs::remove_file(dir.join("dispatch.dll")).unwrap();
    std::fs::create_dir(dir.join("dispatch.dll")).unwrap();
    let reason = refusal(fast(&dir));
    assert!(
        reason.contains(&format!(
            "{} is not a file",
            dir.join("dispatch.dll").display()
        )),
        "{reason}"
    );
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn a_file_of_the_wrong_size_is_refused_with_both_sizes() {
    let dir = complete("wrong-size");
    std::fs::write(dir.join("provider.dll"), b"another build").unwrap();

    let reason = refusal(fast(&dir));
    assert!(
        reason.contains(&dir.join("provider.dll").display().to_string()),
        "{reason}"
    );
    assert!(reason.contains("13 bytes"), "found size: {reason}");
    assert!(reason.contains("27 bytes"), "expected size: {reason}");
    assert!(reason.contains("2.0.0"), "the expected release: {reason}");
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn an_unexpected_dll_is_refused_and_other_files_are_ignored() {
    let dir = complete("extra");
    // Not DLLs: the record, notes, anything else.
    std::fs::write(dir.join("notes.txt"), "kept").unwrap();
    std::fs::create_dir(dir.join("subfolder")).unwrap();
    fast(&dir).expect("files that are not DLLs do not matter");

    std::fs::write(dir.join("Stray_Provider.DLL"), b"from another release").unwrap();
    let reason = refusal(fast(&dir));
    assert!(
        reason.contains(&dir.join("Stray_Provider.DLL").display().to_string()),
        "{reason}"
    );
    assert!(reason.contains("not part of"), "{reason}");
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn missing_and_wrong_files_together_are_one_refusal_that_names_all() {
    let dir = complete("mixed");
    std::fs::remove_file(dir.join("dispatch.dll")).unwrap();
    std::fs::write(dir.join("provider.dll"), b"another build").unwrap();

    let reason = refusal(fast(&dir));
    assert!(
        reason.contains(&dir.join("dispatch.dll").display().to_string()),
        "{reason}"
    );
    assert!(
        reason.contains(&dir.join("provider.dll").display().to_string()),
        "{reason}"
    );
    std::fs::remove_dir_all(&dir).unwrap();
}
