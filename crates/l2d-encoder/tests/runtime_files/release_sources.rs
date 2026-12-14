//! Matching either tracked source of a runtime release.
//! Checks that mixed or wrongly recorded files are refused.

use super::*;

// --- Two sources of one release ----------------------------------------------------------

/// The other source of the test release: the same names and sizes, other content.
fn other_source() -> (RuntimeManifest, Vec<(&'static str, Vec<u8>)>) {
    let files: Vec<(&'static str, Vec<u8>)> = FILES
        .iter()
        .map(|(name, content, _)| (*name, content.to_ascii_uppercase()))
        .collect();
    let mut other = manifest();
    other.source.kind = "nuget".into();
    other.source.package = "RuntimePackage".into();
    other.source.detail = [("nupkg", "RuntimePackage.2.0.0.nupkg")]
        .into_iter()
        .map(|(key, value)| (key.to_string(), value.to_string()))
        .collect();
    for (file, (_, content)) in other.files.iter_mut().zip(&files) {
        file.sha256 = sha256_hex(content);
    }
    (other, files)
}

fn among(dir: &Path) -> Result<RuntimeFiles, L2dError> {
    RuntimeFiles::check_among(&[manifest(), other_source().0], dir, CheckDepth::Fast)
}

/// A directory that matches either manifest of the release passes, and the check says
/// which source it matched; the record holds that source's hashes, and the next start
/// hashes nothing.
#[test]
fn a_directory_of_either_source_passes_and_the_source_is_reported() {
    let wheel = complete("source-wheel");
    let first = among(&wheel).unwrap();
    assert_eq!(first.source, "wheel");
    assert_eq!(first.hashed, ALL);
    assert_eq!(first.record, RecordState::Written);
    assert_eq!(read_record(&wheel)["matched_source"], "wheel");
    let again = among(&wheel).unwrap();
    assert_eq!(again.source, "wheel");
    assert!(again.hashed.is_empty(), "{:?}", again.hashed);

    let (other, files) = other_source();
    let nuget = scratch("source-nuget");
    for (name, content) in &files {
        std::fs::write(nuget.join(name), content).unwrap();
    }
    let first = among(&nuget).unwrap();
    assert_eq!(first.source, "nuget");
    assert_eq!(
        first.hashed, ALL,
        "each file is hashed once, not once per manifest"
    );
    assert_eq!(first.record, RecordState::Written);
    let record = read_record(&nuget);
    assert_eq!(record["matched_source"], "nuget");
    for (entry, file) in record["files"].as_array().unwrap().iter().zip(&other.files) {
        assert_eq!(entry["sha256"], file.sha256);
    }
    let again = among(&nuget).unwrap();
    assert_eq!(again.source, "nuget");
    assert!(again.hashed.is_empty(), "{:?}", again.hashed);
    // The full check passes for it too; against the wheel manifest alone it is refused.
    let full = RuntimeFiles::check_among(&[manifest(), other], &nuget, CheckDepth::Full).unwrap();
    assert_eq!((full.source.as_str(), full.hashed.len()), ("nuget", 3));
    refusal(RuntimeFiles::check_against(
        &manifest(),
        &nuget,
        CheckDepth::Fast,
    ));
    std::fs::remove_dir_all(&wheel).unwrap();
    std::fs::remove_dir_all(&nuget).unwrap();
}

/// A directory with some files of each source matches neither manifest: it is refused,
/// and the refusal says that it is a mix and which file is from which source. With and
/// without a record.
#[test]
fn a_directory_that_mixes_the_two_sources_is_refused_naming_the_mix() {
    let (_, files) = other_source();
    for with_record in [false, true] {
        let dir = complete(if with_record { "mix-record" } else { "mix" });
        if with_record {
            assert_eq!(among(&dir).unwrap().source, "wheel");
        }
        let before = std::fs::read(dir.join(RECEIPT_FILE)).ok();
        std::fs::write(dir.join("provider.dll"), &files[1].1).unwrap();

        let reason = refusal(among(&dir));
        assert!(reason.contains("mixes files of 2 sources"), "{reason}");
        assert!(
            reason.contains("onnxruntime.dll, dispatch.dll from the source `wheel`"),
            "{reason}"
        );
        assert!(
            reason.contains("provider.dll from the source `nuget`"),
            "{reason}"
        );
        assert!(reason.contains("one source"), "{reason}");
        assert!(
            reason.contains(&dir.join("provider.dll").display().to_string()),
            "{reason}"
        );
        // Nothing was written for a directory that is refused.
        assert_eq!(std::fs::read(dir.join(RECEIPT_FILE)).ok(), before);
        std::fs::remove_dir_all(&dir).unwrap();
    }
}

/// A record stays bound to the manifest it was made against. A directory verified as the
/// wheel's whose files are then replaced by the NuGet package's (same sizes) is not
/// trusted through that record: every file is hashed; they are all the other source's,
/// so the directory passes as that source, and the record is replaced by one that says
/// so (its old source would no longer be true). And the other way round.
#[test]
fn a_record_of_one_source_does_not_make_the_other_sources_files_trusted() {
    let (other, other_files) = other_source();
    let own_files: Vec<(&str, Vec<u8>)> = FILES
        .iter()
        .map(|(name, content, _)| (*name, content.to_vec()))
        .collect();
    for (from, to, to_manifest, to_files) in [
        ("wheel", "nuget", &other, &other_files),
        ("nuget", "wheel", &manifest(), &own_files),
    ] {
        let dir = scratch(&format!("bound-{from}-to-{to}"));
        let from_files = if from == "wheel" {
            &own_files
        } else {
            &other_files
        };
        for (name, content) in from_files {
            std::fs::write(dir.join(name), content).unwrap();
        }
        // A provisioning record of the first source, as the script writes it.
        let entries: Vec<serde_json::Value> = from_files
            .iter()
            .map(|(name, content)| {
                serde_json::json!({
                    "name": name, "bytes": content.len(), "sha256": sha256_hex(content),
                    "modified_unix_ns": modified_ns(&dir.join(name)),
                })
            })
            .collect();
        let record = serde_json::json!({
            "format": 1, "release": "2.0.0", "onnxruntime": "1.30.0",
            "written_by": "provisioning", "source": { "kind": from }, "files": entries,
        });
        std::fs::write(dir.join(RECEIPT_FILE), record.to_string()).unwrap();
        let checked = among(&dir).unwrap();
        assert_eq!((checked.source.as_str(), checked.hashed.len()), (from, 0));
        assert_eq!(checked.record, RecordState::Provisioning);

        // The binding: a build that carried only the other source's manifest finds this
        // record, whose times are right, and trusts nothing through it, because the
        // record's hashes are not that manifest's. Every file is hashed and refused.
        let before = std::fs::read(dir.join(RECEIPT_FILE)).unwrap();
        let reason = refusal(RuntimeFiles::check_against(
            to_manifest,
            &dir,
            CheckDepth::Fast,
        ));
        for ((_, content), file) in from_files.iter().zip(&to_manifest.files) {
            assert!(reason.contains(&sha256_hex(content)), "found: {reason}");
            assert!(reason.contains(&file.sha256), "expected: {reason}");
        }
        assert_eq!(std::fs::read(dir.join(RECEIPT_FILE)).unwrap(), before);

        // The files are replaced by the other source's (same sizes).
        for (name, content) in to_files {
            std::fs::write(dir.join(name), content).unwrap();
            set_modified(
                &dir.join(name),
                std::time::SystemTime::now() + Duration::from_secs(300),
            );
        } // Against the first source's manifest alone: refused (the record makes nothing
        // trusted, the hashes are the other source's).
        let first_manifest = if from == "wheel" {
            manifest()
        } else {
            other.clone()
        };
        let reason = refusal(RuntimeFiles::check_against(
            &first_manifest,
            &dir,
            CheckDepth::Full,
        ));
        assert!(reason.contains(&to_manifest.files[0].sha256), "{reason}");

        // Among both: the directory is the other source's, whole.
        let checked = among(&dir).unwrap();
        assert_eq!(checked.source, to);
        assert_eq!(checked.hashed, ALL, "{from} to {to}: nothing was trusted");
        assert_eq!(
            checked.refresh,
            RecordRefresh::Rewritten {
                files: ALL.iter().map(|name| name.to_string()).collect()
            }
        );
        let after = read_record(&dir);
        assert_eq!(after["written_by"], "check");
        assert_eq!(after["matched_source"], to);
        assert!(
            after.get("source").is_none(),
            "the old source is gone: {after}"
        );
        for (entry, file) in after["files"]
            .as_array()
            .unwrap()
            .iter()
            .zip(&to_manifest.files)
        {
            assert_eq!(entry["sha256"], file.sha256);
        }
        let again = among(&dir).unwrap();
        assert_eq!((again.source.as_str(), again.hashed.len()), (to, 0));
        std::fs::remove_dir_all(&dir).unwrap();
    }
}

#[test]
fn a_check_among_no_manifests_is_an_error() {
    let dir = complete("no-manifests");
    assert!(matches!(
        RuntimeFiles::check_among(&[], &dir, CheckDepth::Fast),
        Err(L2dError::InvalidInput { .. })
    ));
    std::fs::remove_dir_all(&dir).unwrap();
}
