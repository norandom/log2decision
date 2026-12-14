//! Fast runtime checks with no provisioning record.
//! Checks file hashes and whether a record can be written.

use super::*;

// --- No record: everything is hashed, and the record is written -------------------------

#[test]
fn without_a_record_every_file_is_hashed_and_the_record_is_written() {
    let dir = complete("no-record");

    let first = fast(&dir).unwrap();
    assert_eq!(first.dir, dir);
    assert_eq!(first.release, "2.0.0");
    assert_eq!(first.onnxruntime, "1.30.0");
    assert_eq!(first.hashed, ALL, "nothing is trusted without a record");
    assert_eq!(first.record, RecordState::Written);
    assert_eq!(first.refresh, RecordRefresh::NotNeeded);

    // What the check wrote: marked as its own, with no source, and with what it verified.
    let record = read_record(&dir);
    assert_eq!(record["format"], 1);
    assert_eq!(record["release"], "2.0.0");
    assert_eq!(record["onnxruntime"], "1.30.0");
    assert_eq!(record["written_by"], "check");
    assert!(record.get("source").is_none(), "{record}");
    assert!(record.get("installed_from").is_none(), "{record}");
    assert!(record["verified_unix_s"].as_u64().unwrap() > 1_700_000_000);
    let files = record["files"].as_array().unwrap();
    assert_eq!(files.len(), 3);
    for (entry, (name, content, _)) in files.iter().zip(FILES) {
        assert_eq!(entry["name"], *name);
        assert_eq!(entry["bytes"], content.len());
        assert_eq!(entry["sha256"], sha256_hex(content));
        assert_eq!(entry["modified_unix_ns"], modified_ns(&dir.join(name)));
    }
    // Nothing but the files and the record is left in the directory.
    let mut names: Vec<String> = std::fs::read_dir(&dir)
        .unwrap()
        .map(|entry| entry.unwrap().file_name().to_string_lossy().into_owned())
        .collect();
    names.sort();
    assert_eq!(
        names,
        [
            "dispatch.dll",
            "onnxruntime.dll",
            "provider.dll",
            RECEIPT_FILE
        ]
    );

    // The second start is fast: nothing is hashed, the record is the check's.
    let second = fast(&dir).unwrap();
    assert!(second.hashed.is_empty(), "{:?}", second.hashed);
    assert_eq!(second.record, RecordState::Check);

    // The full check hashes everything, record or not.
    let full = RuntimeFiles::check_against(&manifest(), &dir, CheckDepth::Full).unwrap();
    assert_eq!(full.hashed, ALL);
    assert_eq!(full.record, RecordState::Check);
    std::fs::remove_dir_all(&dir).unwrap();
}

/// The case of a directory filled by hand from another package: same names, same sizes,
/// other content.
#[test]
fn a_same_size_replacement_without_a_record_is_refused_by_the_fast_check() {
    let dir = complete("same-size-no-record");
    assert_eq!(ALTERED.len(), FILES[1].1.len());
    std::fs::write(dir.join("provider.dll"), ALTERED).unwrap();
    let manifest = manifest();

    for depth in [CheckDepth::Fast, CheckDepth::Full] {
        let reason = refusal(RuntimeFiles::check_against(&manifest, &dir, depth));
        assert!(
            reason.contains(&dir.join("provider.dll").display().to_string()),
            "{reason}"
        );
        assert!(reason.contains(&sha256_hex(ALTERED)), "found: {reason}");
        assert!(
            reason.contains(&manifest.files[1].sha256),
            "expected: {reason}"
        );
        assert!(
            !dir.join(RECEIPT_FILE).exists(),
            "no record of a directory that failed"
        );
    }
    std::fs::remove_dir_all(&dir).unwrap();
}

/// A directory the record cannot be written into. The write goes through a file of this
/// process that is renamed into place; a folder of that name stands in for a directory
/// without write permission.
#[test]
fn when_the_record_cannot_be_written_every_start_hashes_and_says_so() {
    let dir = complete("not-writable");
    let blocker = dir.join(format!(".{RECEIPT_FILE}.{}.partial", std::process::id()));
    std::fs::create_dir(&blocker).unwrap();

    for _ in 0..2 {
        let checked = fast(&dir).expect("the files are right; the record is a convenience");
        assert_eq!(checked.hashed, ALL);
        let RecordState::NotWritten { reason } = &checked.record else {
            panic!("{:?}", checked.record);
        };
        assert!(
            reason.contains(&dir.join(RECEIPT_FILE).display().to_string()),
            "{reason}"
        );
        assert!(
            checked.record.describe().contains("every start"),
            "{}",
            checked.record.describe()
        );
        assert!(!dir.join(RECEIPT_FILE).exists());
    }
    std::fs::remove_dir_all(&dir).unwrap();
}
