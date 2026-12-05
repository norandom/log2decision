//! Score rows join under the source their manifest records and no other.

use super::*;

/// The source of score part rows as a score manifest records it: the archive's path
/// and SHA-256, the entry patterns and the maximum record length (`manifest.json` of
/// `baseline score` over an archive). Nothing of it is taken from the scope.
fn score_manifest_source(
    source_path: &Path,
    content_sha256: &str,
    entries: &[&str],
    max_record_bytes: u64,
) -> MarkedSource {
    MarkedSource::Input(l2d_core::MarkedInput {
        path: source_path.to_string_lossy().into_owned(),
        content_sha256: content_sha256.to_string(),
        archive_entries: Some(entries.iter().map(|entry| entry.to_string()).collect()),
        interpretation: Some(l2d_core::marks::InputInterpretation::ArchiveLinesV1 {
            max_record_bytes,
        }),
    })
}

#[test]
fn score_rows_join_under_the_source_their_manifest_records_and_no_other() {
    use sha2::{Digest, Sha256};

    let dir = tempfile::tempdir().unwrap();
    let path = mixed_archive(dir.path());
    let zip = ZipInputSettings::default();
    let scope = open_archive(&path, &zip, &settings(dir.path(), "work"));
    let digest = format!("{:x}", Sha256::digest(std::fs::read(&path).unwrap()));
    let rows = [(0u32, 1u64), (0, 2_500), (0, 36)];
    let join = |produced_under: &MarkedSource| {
        let mut found = Vec::new();
        scope
            .join_keys(
                produced_under,
                rows.map(|(entry, line)| {
                    NativeKey::Position(ArchivePosition { entry, line }.pack())
                }),
                &mut budget(),
                |_, original| {
                    found.push((original.first, original.occurrences));
                    Ok(())
                },
            )
            .map(|_| found)
    };

    let max = zip.max_record_bytes;
    let found = join(&score_manifest_source(&path, &digest, &[], max)).unwrap();
    // Request 0 and request 35 occur five times over the three entries, request 2499
    // three times.
    assert_eq!(
        found,
        [
            (Locator::ArchiveLine { entry: 0, line: 1 }, 5),
            (
                Locator::ArchiveLine {
                    entry: 0,
                    line: 2_500
                },
                3
            ),
            (Locator::ArchiveLine { entry: 0, line: 36 }, 5),
        ]
    );

    let error = join(&score_manifest_source(&path, &"0".repeat(64), &[], max)).unwrap_err();
    assert!(matches!(error, JoinError::SourceChanged { .. }), "{error}");
    let error = join(&score_manifest_source(&path, &digest, &["first.log"], max)).unwrap_err();
    assert!(matches!(error, JoinError::Filters { .. }), "{error}");
    let error = join(&score_manifest_source(&path, &digest, &[], 4_096)).unwrap_err();
    assert!(matches!(error, JoinError::Interpretation { .. }), "{error}");
    let copy = dir.path().join("copy.zip");
    std::fs::copy(&path, &copy).unwrap();
    let error = join(&score_manifest_source(&copy, &digest, &[], max)).unwrap_err();
    assert!(matches!(error, JoinError::Path { .. }), "{error}");
}
