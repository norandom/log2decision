//! Verifies a runtime directory against one or more release manifests.
//! Shares file hashes across candidate manifests and checks the provisioning record.

use std::path::{Path, PathBuf};
use std::time::UNIX_EPOCH;

use l2d_core::L2dError;

use super::file_checks::{stray_dlls, version_note};
use super::receipt::{WRITTEN_BY_CHECK, recorded_hashes, refresh_receipt, write_receipt};
use super::{
    CheckDepth, ManifestFile, PROVISION_HINT, ReceiptRead, RecordRefresh, RecordState,
    RuntimeFiles, RuntimeManifest, file_version, read_receipt, sha256_of,
};

/// Hashes computed during one check, by file name, so that a directory that is tried
/// against two manifests is read once.
type HashCache = std::cell::RefCell<std::collections::HashMap<String, (u64, Option<u64>, String)>>;

fn cached_sha256(
    cache: &HashCache,
    name: &str,
    path: &Path,
    metadata: &std::fs::Metadata,
) -> Result<String, L2dError> {
    let key = (metadata.len(), modified_unix_ns(metadata));
    if let Some((bytes, modified, sha256)) = cache.borrow().get(name)
        && (*bytes, *modified) == key
    {
        return Ok(sha256.clone());
    }
    let sha256 = sha256_of(path)?;
    cache
        .borrow_mut()
        .insert(name.to_string(), (key.0, key.1, sha256.clone()));
    Ok(sha256)
}

impl RuntimeFiles {
    /// Checks `dir` against the manifest compiled into the tool. Call it before the
    /// runtime is loaded.
    ///
    /// A missing directory or file is [`L2dError::Missing`] with its expected path; files
    /// of the wrong size or content, a stray DLL and a directory recorded for another
    /// release are [`L2dError::Refused`], and the reason names every finding. In a
    /// directory without a record every file is hashed and the record is written.
    ///
    /// The built release can have a manifest per source (AMD's wheel, AMD's NuGet
    /// package). The directory must match one of them with all its files;
    /// [`RuntimeFiles::source`] says which.
    pub fn check(dir: &Path, depth: CheckDepth) -> Result<Self, L2dError> {
        Self::check_among(RuntimeManifest::built(), dir, depth)
    }

    /// [`RuntimeFiles::check`] against given manifests of one release: the directory
    /// passes when it matches one of them, all files from that one. The manifest whose
    /// hashes the directory's record holds is tried first, so that a start with a record
    /// hashes nothing; each file is hashed at most once whatever the number of
    /// manifests. When none matches, the error is that of the first one tried, and it
    /// says so if the directory mixes files of two sources.
    pub fn check_among(
        manifests: &[RuntimeManifest],
        dir: &Path,
        depth: CheckDepth,
    ) -> Result<Self, L2dError> {
        let cache = HashCache::default();
        let recorded = recorded_hashes(dir);
        let mut order: Vec<&RuntimeManifest> = manifests.iter().collect();
        order.sort_by_key(|manifest| {
            !manifest
                .files
                .iter()
                .all(|file| recorded.get(&file.name.to_ascii_lowercase()) == Some(&file.sha256))
        });
        let mut first_error = None;
        for manifest in order {
            match Self::check_one(manifest, dir, depth, &cache) {
                Ok(files) => return Ok(files),
                Err(error) => {
                    first_error.get_or_insert(error);
                }
            }
        }
        match first_error {
            Some(L2dError::Refused { reason }) => Err(L2dError::Refused {
                reason: format!("{reason}{}", mixed_sources_note(manifests, &cache)),
            }),
            Some(error) => Err(error),
            None => Err(L2dError::InvalidInput {
                detail: "runtime manifest: there is none to check against".into(),
            }),
        }
    }

    /// [`RuntimeFiles::check`] against one given manifest.
    pub fn check_against(
        manifest: &RuntimeManifest,
        dir: &Path,
        depth: CheckDepth,
    ) -> Result<Self, L2dError> {
        Self::check_one(manifest, dir, depth, &HashCache::default())
    }

    fn check_one(
        manifest: &RuntimeManifest,
        dir: &Path,
        depth: CheckDepth,
        cache: &HashCache,
    ) -> Result<Self, L2dError> {
        if !dir.is_dir() {
            return Err(L2dError::Missing {
                item: format!(
                    "runtime directory with the files of {} ({PROVISION_HINT})",
                    manifest.release_text()
                ),
                expected_at: dir.to_path_buf(),
            });
        }
        if manifest.files.is_empty() {
            return Err(L2dError::InvalidInput {
                detail: "runtime manifest: it names no file".into(),
            });
        }
        // A record that cannot be read is treated as no record: every file is hashed, and
        // when all are right a new record replaces it. The record is only what lets a
        // start skip hashing; the hashes decide, and refusing a directory whose files
        // are right would gain nothing. (A record of another release or of another
        // format can be read, says something, and is refused below.)
        //
        // A record that is there but could not be opened just now (another process has
        // it open, access was denied for a moment) is something else: it may be a good
        // record. Nothing is trusted for this start, and it is neither replaced nor
        // rewritten.
        let (receipt, unreadable, unavailable) = match read_receipt(manifest, dir)? {
            ReceiptRead::None => (None, None, None),
            ReceiptRead::Found(receipt) => (Some(*receipt), None, None),
            ReceiptRead::Unreadable(reason) => (None, Some(reason), None),
            ReceiptRead::Unavailable(reason) => (None, None, Some(reason)),
        };

        let mut missing: Vec<&ManifestFile> = Vec::new();
        let mut wrong: Vec<String> = Vec::new();
        let mut hashed = Vec::new();
        // What a record written by this check holds: the modification times the hashes
        // were computed under, read before the files are.
        let mut verified: Vec<serde_json::Value> = Vec::new();
        // Files that are right but not as the record has them: the record is refreshed.
        let mut stale: Vec<serde_json::Value> = Vec::new();
        // Whether the record holds another content for one of them (a hash that is not
        // this manifest's): then it describes another source and is not kept.
        let mut record_of_other_content = false;
        for file in &manifest.files {
            let path = dir.join(&file.name);
            let metadata = match std::fs::metadata(&path) {
                Ok(metadata) if metadata.is_file() => metadata,
                Ok(_) => {
                    wrong.push(format!("{} is not a file", path.display()));
                    continue;
                }
                Err(_) => {
                    missing.push(file);
                    continue;
                }
            };
            if metadata.len() != file.bytes {
                wrong.push(format!(
                    "{} has {} bytes, the release has {} bytes{}",
                    path.display(),
                    metadata.len(),
                    file.bytes,
                    version_note(&path, file)
                ));
                continue;
            }
            let modified = modified_unix_ns(&metadata);
            // Trusted without a hash only when a record names the file with this
            // modification time AND with the size and SHA-256 this manifest has for it.
            // The second part binds the record to the manifest: a directory verified
            // against another source of the same release (the wheel and the NuGet package
            // hold different builds) is not trusted by a build that carries this one.
            // Without a record nothing is trusted.
            let recorded_as_it_is = receipt.as_ref().is_some_and(|receipt| {
                receipt
                    .files
                    .iter()
                    .find(|recorded| recorded.name.eq_ignore_ascii_case(&file.name))
                    .is_some_and(|recorded| {
                        Some(recorded.modified_unix_ns) == modified
                            && recorded.bytes == Some(file.bytes)
                            && recorded.sha256.as_deref() == Some(file.sha256.as_str())
                    })
            });
            if depth == CheckDepth::Full || !recorded_as_it_is {
                let found = cached_sha256(cache, &file.name, &path, &metadata)?;
                if found == file.sha256 {
                    hashed.push(file.name.clone());
                    record_of_other_content |= receipt.as_ref().is_some_and(|receipt| {
                        receipt.files.iter().any(|recorded| {
                            recorded.name.eq_ignore_ascii_case(&file.name)
                                && recorded
                                    .sha256
                                    .as_deref()
                                    .is_some_and(|sha256| sha256 != file.sha256)
                        })
                    });
                    let entry = serde_json::json!({
                        "name": file.name,
                        "bytes": file.bytes,
                        "sha256": file.sha256,
                        "modified_unix_ns": modified,
                    });
                    if receipt.is_some() && !recorded_as_it_is {
                        stale.push(entry.clone());
                    }
                    verified.push(entry);
                } else {
                    wrong.push(format!(
                        "{} has SHA-256 {found}, the release has {}{}",
                        path.display(),
                        file.sha256,
                        version_note(&path, file)
                    ));
                }
            }
        }
        for stray in stray_dlls(manifest, dir)? {
            wrong.push(format!(
                "{} is not part of the release{} (the directory was proven with exactly the \
                 {} files of the manifest; a DLL beside them can be loaded in their place)",
                stray.display(),
                file_version(&stray)
                    .map(|version| format!("; it reports file version {version}"))
                    .unwrap_or_default(),
                manifest.files.len()
            ));
        }

        let expected_at = |file: &ManifestFile| dir.join(&file.name).display().to_string();
        if !wrong.is_empty() {
            wrong.extend(
                missing
                    .iter()
                    .map(|file| format!("{} is missing", expected_at(file))),
            );
            return Err(L2dError::Refused {
                reason: format!(
                    "the runtime directory {} does not hold the files of {}: {} \
                     ({PROVISION_HINT})",
                    dir.display(),
                    manifest.release_text(),
                    wrong.join("; ")
                ),
            });
        }
        if let Some(first) = missing.first() {
            let item = if missing.len() == 1 {
                format!("runtime file {} of {}", first.name, manifest.release_text())
            } else {
                format!(
                    "{} of {} runtime files of {}: {}",
                    missing.len(),
                    manifest.files.len(),
                    manifest.release_text(),
                    missing
                        .iter()
                        .map(|file| format!("{} (expected at {})", file.name, expected_at(file)))
                        .collect::<Vec<_>>()
                        .join(", ")
                )
            };
            return Err(L2dError::Missing {
                item: format!("{item}; {PROVISION_HINT}"),
                expected_at: dir.join(&first.name),
            });
        }
        let record = match &receipt {
            Some(receipt) if receipt.written_by.as_deref() == Some(WRITTEN_BY_CHECK) => {
                RecordState::Check
            }
            Some(_) => RecordState::Provisioning,
            // No record, or none that could be read: every file was hashed above and is
            // right.
            None if unavailable.is_some() => RecordState::Unavailable {
                reason: unavailable.unwrap_or_default(),
            },
            None => match (write_receipt(manifest, dir, &verified), unreadable) {
                (Ok(()), None) => RecordState::Written,
                (Ok(()), Some(reason)) => RecordState::Replaced { reason },
                (Err(reason), None) => RecordState::NotWritten { reason },
                (Err(reason), Some(unreadable)) => RecordState::NotWritten {
                    reason: format!("{unreadable}; {reason}"),
                },
            },
        };
        // Every file is right here. A record that no longer has their modification times
        // is brought up to date, so that only this start was slow.
        let refresh = match &receipt {
            Some(receipt) if !stale.is_empty() => {
                let files = stale
                    .iter()
                    .filter_map(|entry| entry["name"].as_str().map(str::to_string))
                    .collect();
                if record_of_other_content {
                    // The record was made for other content (the other source of the
                    // release): its source no longer describes these files, so it is not
                    // patched but replaced by a record of this check. Every file was
                    // hashed, since none had this manifest's hash in the record.
                    match write_receipt(manifest, dir, &verified) {
                        Ok(()) => RecordRefresh::Rewritten { files },
                        Err(reason) => RecordRefresh::Failed { files, reason },
                    }
                } else {
                    match refresh_receipt(dir, receipt, &stale) {
                        Ok(()) => RecordRefresh::Refreshed { files },
                        Err(reason) => RecordRefresh::Failed { files, reason },
                    }
                }
            }
            _ => RecordRefresh::NotNeeded,
        };
        Ok(RuntimeFiles {
            dir: dir.to_path_buf(),
            release: manifest.release.clone(),
            onnxruntime: manifest.onnxruntime.clone(),
            library: manifest.files[0].name.clone(),
            source: manifest.source.kind.clone(),
            record,
            refresh,
            hashed,
        })
    }

    /// The library `ort` is initialised from: the first file of the manifest the directory
    /// was checked against (`onnxruntime.dll` in the manifest of the tool). The path is
    /// below [`RuntimeFiles::dir`] as that was given; make it absolute, without the `\\?\`
    /// prefix, before it is passed to `ort::init_from`.
    pub fn onnxruntime_dll(&self) -> PathBuf {
        self.dir.join(&self.library)
    }
}

/// For a directory that matched none of several manifests of a release: whether it holds
/// files of more than one of them, by the hashes computed during the check.
fn mixed_sources_note(manifests: &[RuntimeManifest], cache: &HashCache) -> String {
    let cache = cache.borrow();
    let parts: Vec<String> = manifests
        .iter()
        .filter_map(|manifest| {
            let names: Vec<&str> = manifest
                .files
                .iter()
                .filter(|file| {
                    cache
                        .get(&file.name)
                        .is_some_and(|(_, _, sha256)| *sha256 == file.sha256)
                })
                .map(|file| file.name.as_str())
                .collect();
            (!names.is_empty()).then(|| {
                format!(
                    "{} from the source `{}` ({} {})",
                    names.join(", "),
                    manifest.source.kind,
                    manifest.source.package,
                    manifest.source.version
                )
            })
        })
        .collect();
    if parts.len() < 2 {
        return String::new();
    }
    format!(
        "; the directory mixes files of {} sources of the release: {}. All files must come \
         from one source",
        parts.len(),
        parts.join("; ")
    )
}

fn modified_unix_ns(metadata: &std::fs::Metadata) -> Option<u64> {
    let since_epoch = metadata.modified().ok()?.duration_since(UNIX_EPOCH).ok()?;
    u64::try_from(since_epoch.as_nanos()).ok()
}
