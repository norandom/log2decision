//! Release, format and read failures for an existing record.
//! From the section whose banner is in `refresh_record.rs`.

use super::*;

#[test]
fn a_directory_recorded_for_another_release_is_refused_with_both_versions() {
    // A record of the provisioning step for another release.
    let dir = complete("other-release");
    write_provisioning_record(&dir, "1.8.0", "1.27.0");
    for depth in [CheckDepth::Fast, CheckDepth::Full] {
        let reason = refusal(RuntimeFiles::check_against(&manifest(), &dir, depth));
        assert!(reason.contains("1.8.0"), "found release: {reason}");
        assert!(reason.contains("1.27.0"), "found runtime: {reason}");
        assert!(reason.contains("2.0.0"), "expected release: {reason}");
        assert!(reason.contains("1.30.0"), "expected runtime: {reason}");
        assert!(reason.contains(&dir.display().to_string()), "{reason}");
    }
    std::fs::remove_dir_all(&dir).unwrap();

    // A record the check wrote, read by a build that expects another release.
    let dir = complete("other-release-check");
    assert_eq!(fast(&dir).unwrap().record, RecordState::Written);
    let mut newer = manifest();
    newer.release = "2.1.0".into();
    newer.onnxruntime = "1.31.0".into();
    let reason = refusal(RuntimeFiles::check_against(&newer, &dir, CheckDepth::Fast));
    for part in ["2.0.0", "1.30.0", "2.1.0", "1.31.0"] {
        assert!(reason.contains(part), "{part}: {reason}");
    }
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn a_record_of_another_format_is_refused_naming_it() {
    let dir = complete("format-record");
    let path = dir.join(RECEIPT_FILE);
    write_provisioning_record(&dir, "2.0.0", "1.30.0");
    let mut record = read_record(&dir);
    record["format"] = 7.into();
    std::fs::write(&path, record.to_string()).unwrap();
    let before = std::fs::read(&path).unwrap();
    let reason = refusal(fast(&dir));
    assert!(reason.contains(&path.display().to_string()), "{reason}");
    assert!(reason.contains("format 7"), "the format found: {reason}");
    assert!(reason.contains("format 1"), "the format read: {reason}");
    assert!(reason.contains("remove it"), "how to recover: {reason}");

    // Also when the rest of it does not have the shape this build knows.
    std::fs::write(&path, r#"{"format": 9, "anything": true}"#).unwrap();
    let reason = refusal(fast(&dir));
    assert!(reason.contains("format 9"), "{reason}");
    assert_eq!(
        std::fs::read_to_string(&path).unwrap(),
        r#"{"format": 9, "anything": true}"#
    );
    drop(before);
    std::fs::remove_dir_all(&dir).unwrap();
}

/// A record that cannot be read is treated as no record: the files decide. Every file is
/// hashed, and when all are right a new record replaces the unreadable one, so the user
/// has nothing to repair by hand.
#[test]
fn a_record_that_cannot_be_read_is_treated_as_no_record_and_replaced() {
    for (name, content) in [
        ("not-json", "{ not json"),
        ("empty", ""),
        ("not-a-record", r#"{"format": 1, "release": "2.0.0"}"#),
        ("a-list", "[1, 2, 3]"),
    ] {
        let dir = complete(&format!("unreadable-{name}"));
        let path = dir.join(RECEIPT_FILE);
        std::fs::write(&path, content).unwrap();

        let checked = fast(&dir).unwrap_or_else(|error| panic!("{name}: {error}"));
        assert_eq!(checked.hashed, ALL, "{name}: nothing is trusted");
        let RecordState::Replaced { reason } = &checked.record else {
            panic!("{name}: {:?}", checked.record);
        };
        assert!(reason.contains(&path.display().to_string()), "{reason}");
        assert!(
            checked.record.describe().contains("new record"),
            "{}",
            checked.record.describe()
        );
        // The new record is the check's, and the next start is fast.
        assert_eq!(read_record(&dir)["written_by"], "check");
        let again = fast(&dir).unwrap();
        assert!(again.hashed.is_empty(), "{name}: {:?}", again.hashed);
        assert_eq!(again.record, RecordState::Check);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    // With a wrong file the directory is refused, and the unreadable record stays.
    let dir = complete("unreadable-and-wrong");
    let path = dir.join(RECEIPT_FILE);
    std::fs::write(&path, "{ not json").unwrap();
    std::fs::write(dir.join("provider.dll"), ALTERED).unwrap();
    let reason = refusal(fast(&dir));
    assert!(reason.contains(&sha256_hex(ALTERED)), "{reason}");
    assert_eq!(std::fs::read_to_string(&path).unwrap(), "{ not json");
    std::fs::remove_dir_all(&dir).unwrap();

    // Bytes that are not text are content that is not a record, too.
    let dir = complete("unreadable-binary");
    std::fs::write(dir.join(RECEIPT_FILE), [0xff, 0xfe, 0x00, 0x80]).unwrap();
    assert!(matches!(
        fast(&dir).unwrap().record,
        RecordState::Replaced { .. }
    ));
    std::fs::remove_dir_all(&dir).unwrap();
}

/// A record that is there but cannot be opened for the moment is not a record that
/// cannot be read: it may be a good one that another process has open. Nothing is
/// trusted for this start, and the record is neither replaced nor rewritten.
#[test]
fn a_record_that_cannot_be_opened_is_left_as_it_is() {
    // A folder in the record's place cannot be opened as a file.
    let dir = complete("unavailable-folder");
    std::fs::create_dir(dir.join(RECEIPT_FILE)).unwrap();
    for _ in 0..2 {
        let checked = fast(&dir).unwrap();
        assert_eq!(checked.hashed, ALL);
        let RecordState::Unavailable { reason } = &checked.record else {
            panic!("{:?}", checked.record);
        };
        assert!(reason.contains(RECEIPT_FILE), "{reason}");
        assert!(checked.record.describe().contains("left as it is"));
        assert!(dir.join(RECEIPT_FILE).is_dir());
    }
    std::fs::remove_dir_all(&dir).unwrap();

    // A record another process holds open without sharing it (Windows): the check
    // passes, hashes everything, and the record is byte for byte what it was; once it is
    // free again it is used as before.
    #[cfg(windows)]
    {
        use std::os::windows::fs::OpenOptionsExt;

        let dir = complete("unavailable-locked");
        write_provisioning_record(&dir, "2.0.0", "1.30.0");
        let path = dir.join(RECEIPT_FILE);
        let before = std::fs::read(&path).unwrap();
        // Touched, so that with a readable record this file would be re-verified and
        // the record rewritten.
        set_modified(
            &dir.join("provider.dll"),
            std::time::SystemTime::now() + Duration::from_secs(300),
        );
        let lock = std::fs::OpenOptions::new()
            .read(true)
            .share_mode(0)
            .open(&path)
            .unwrap();
        let checked = fast(&dir).unwrap();
        assert_eq!(checked.hashed, ALL);
        assert!(
            matches!(checked.record, RecordState::Unavailable { .. }),
            "{:?}",
            checked.record
        );
        assert_eq!(checked.refresh, RecordRefresh::NotNeeded);
        drop(lock);
        assert_eq!(std::fs::read(&path).unwrap(), before);

        let checked = fast(&dir).unwrap();
        assert_eq!(checked.record, RecordState::Provisioning);
        assert_eq!(checked.hashed, vec!["provider.dll"]);
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
