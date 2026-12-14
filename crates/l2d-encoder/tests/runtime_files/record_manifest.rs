//! Runtime records tied to the manifest and its hashes.
//! Also checks removal of leftover partial records.

use super::*;

// --- The record is bound to the manifest -------------------------------------------------

/// The same release from two sources (AMD's wheel and AMD's NuGet package hold different
/// builds of the same files, of the same sizes). A directory provisioned and recorded
/// from the other source is not trusted by a build that carries this manifest: the
/// record's hashes are not the manifest's, so the files are hashed, and refused.
#[test]
fn a_record_whose_hashes_belong_to_another_source_does_not_make_files_trusted() {
    let dir = scratch("other-source");
    // The other source's files: same names, same sizes, other content.
    let other: Vec<(&str, Vec<u8>)> = FILES
        .iter()
        .map(|(name, content, _)| (*name, content.to_ascii_uppercase()))
        .collect();
    for (name, content) in &other {
        std::fs::write(dir.join(name), content).unwrap();
    }
    // Its record is right about them in every respect: release, sizes, times, hashes.
    let files: Vec<serde_json::Value> = other
        .iter()
        .map(|(name, content)| {
            serde_json::json!({
                "name": name,
                "bytes": content.len(),
                "sha256": sha256_hex(content),
                "modified_unix_ns": modified_ns(&dir.join(name)),
            })
        })
        .collect();
    let record = serde_json::json!({
        "format": 1, "release": "2.0.0", "onnxruntime": "1.30.0",
        "written_by": "provisioning",
        "source": { "kind": "nuget", "package": "OtherPackage" },
        "files": files,
    });
    std::fs::write(dir.join(RECEIPT_FILE), record.to_string()).unwrap();
    let before = std::fs::read(dir.join(RECEIPT_FILE)).unwrap();

    let reason = refusal(fast(&dir));
    for ((name, content), file) in other.iter().zip(&manifest().files) {
        assert!(
            reason.contains(&dir.join(name).display().to_string()),
            "{reason}"
        );
        assert!(reason.contains(&sha256_hex(content)), "found: {reason}");
        assert!(reason.contains(&file.sha256), "expected: {reason}");
    }
    assert_eq!(std::fs::read(dir.join(RECEIPT_FILE)).unwrap(), before);
    std::fs::remove_dir_all(&dir).unwrap();
}

/// A record without sizes and hashes, or with other ones, over files that are right: the
/// files are hashed once and found right. A record that lacked the values gets them and
/// stays what it was; a record that held other hashes described other content, so its
/// source is not kept: a record of the check replaces it.
#[test]
fn a_record_without_the_manifests_hashes_is_not_trusted_and_is_brought_up_to_date() {
    for strip in [true, false] {
        let dir = complete(if strip {
            "record-no-hashes"
        } else {
            "record-other-hashes"
        });
        write_provisioning_record(&dir, "2.0.0", "1.30.0");
        let mut record = read_record(&dir);
        for entry in record["files"].as_array_mut().unwrap() {
            let entry = entry.as_object_mut().unwrap();
            if strip {
                entry.remove("sha256");
                entry.remove("bytes");
            } else {
                entry.insert("sha256".into(), "0".repeat(64).into());
            }
        }
        std::fs::write(dir.join(RECEIPT_FILE), record.to_string()).unwrap();

        let checked = fast(&dir).unwrap();
        assert_eq!(checked.hashed, ALL, "strip {strip}");
        let files: Vec<String> = ALL.iter().map(|name| name.to_string()).collect();
        let after = read_record(&dir);
        for (entry, file) in after["files"]
            .as_array()
            .unwrap()
            .iter()
            .zip(&manifest().files)
        {
            assert_eq!(entry["sha256"], file.sha256);
            assert_eq!(entry["bytes"], file.bytes);
        }
        if strip {
            assert_eq!(checked.refresh, RecordRefresh::Refreshed { files });
            assert_eq!(after["written_by"], "provisioning");
            assert!(after.get("source").is_some());
        } else {
            assert_eq!(checked.refresh, RecordRefresh::Rewritten { files });
            assert!(checked.refresh.describe().contains("another source"));
            assert_eq!(after["written_by"], "check");
            assert!(after.get("source").is_none(), "{after}");
        }
        assert!(fast(&dir).unwrap().hashed.is_empty());
        std::fs::remove_dir_all(&dir).unwrap();
    }
}

/// Temporary record files left by an interrupted write are removed by the next write
/// that succeeds; a young one (a write that may be under way) and other files are left.
#[test]
fn leftover_partial_record_files_are_removed_by_the_next_successful_write() {
    let dir = complete("leftovers");
    let hour_ago = std::time::SystemTime::now() - Duration::from_secs(3600);
    let old_names = [
        format!(".{RECEIPT_FILE}.4242.partial"),
        format!(".{RECEIPT_FILE}.partial"),
    ];
    for name in &old_names {
        std::fs::write(dir.join(name), "{").unwrap();
        set_modified(&dir.join(name), hour_ago);
    }
    let young = dir.join(format!(".{RECEIPT_FILE}.4343.partial"));
    std::fs::write(&young, "{").unwrap();
    let unrelated = dir.join(".onnxruntime.dll.partial");
    std::fs::write(&unrelated, "half a file of the provisioning step").unwrap();
    set_modified(&unrelated, hour_ago);

    assert_eq!(fast(&dir).unwrap().record, RecordState::Written);
    for name in &old_names {
        assert!(!dir.join(name).exists(), "{name} is still there");
    }
    assert!(
        young.exists(),
        "a write that may be under way is left alone"
    );
    assert!(unrelated.exists(), "only record files are removed");
    assert!(dir.join(RECEIPT_FILE).is_file());
    std::fs::remove_dir_all(&dir).unwrap();
}
