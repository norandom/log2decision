//! Reads, writes, and refreshes the runtime provisioning record.
//! Describes the record and refresh outcomes exposed by a runtime check.

use std::path::Path;
use std::time::UNIX_EPOCH;

use super::{RECEIPT_FILE, RECEIPT_FORMAT, Receipt, RuntimeManifest};

/// What this check did to a record it found.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RecordRefresh {
    /// Nothing: every file has the modification time of the record, or there was no
    /// record to refresh.
    NotNeeded,
    /// These files had another modification time than the record (or were not in it);
    /// they were hashed, found right, and the record now holds their times. The next
    /// start hashes nothing.
    Refreshed { files: Vec<String> },
    /// The record held other content for these files than this manifest (it was made for
    /// another source of the release); they were hashed and found right, and a record of
    /// this check replaced it, since its source no longer described the files.
    Rewritten { files: Vec<String> },
    /// As `Refreshed`, but the record could not be rewritten: the files are right, and
    /// they are hashed again at every start until the directory is writable.
    Failed { files: Vec<String>, reason: String },
}

impl RecordRefresh {
    /// The refresh in words, for the tool's output; empty when nothing was done.
    pub fn describe(&self) -> String {
        match self {
            RecordRefresh::NotNeeded => String::new(),
            RecordRefresh::Refreshed { files } => format!(
                "{} changed since the record, hashed and found right; the record was \
                 brought up to date",
                files.join(", ")
            ),
            RecordRefresh::Rewritten { files } => format!(
                "the record was made for other content of {} (another source of the \
                 release); they were hashed and found right, and a new record of the check \
                 replaced it",
                files.join(", ")
            ),
            RecordRefresh::Failed { files, reason } => format!(
                "{} changed since the record, hashed and found right; the record could not \
                 be brought up to date ({reason}), so they are hashed at every start",
                files.join(", ")
            ),
        }
    }
}

/// The record of a checked directory.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RecordState {
    /// Found; written by the provisioning step.
    Provisioning,
    /// Found; written by an earlier check that hashed every file.
    Check,
    /// There was none: every file was hashed and the record written by this check.
    Written,
    /// There was one that could not be read (the reason): it was treated as none, every
    /// file was hashed, and a new record replaced it.
    Replaced { reason: String },
    /// There was none (or none that could be read) and it could not be written: every
    /// file was hashed, and will be again at every start until the directory is writable.
    NotWritten { reason: String },
    /// There is one, but it could not be opened for this check (in use by another
    /// process, access denied, a folder in its place): every file was hashed, and the
    /// record was left as it is.
    Unavailable { reason: String },
}

impl RecordState {
    /// The state in words, for the tool's output.
    pub fn describe(&self) -> String {
        match self {
            RecordState::Provisioning => "written by the provisioning step".into(),
            RecordState::Check => "written by an earlier check".into(),
            RecordState::Written => {
                "there was none; every file was hashed and the record written".into()
            }
            RecordState::Replaced { reason } => format!(
                "the one found could not be read ({reason}); every file was hashed and a \
                 new record written in its place"
            ),
            RecordState::Unavailable { reason } => format!(
                "it could not be opened ({reason}); every file was hashed and the record \
                 left as it is"
            ),
            RecordState::NotWritten { reason } => format!(
                "there is none and it could not be written ({reason}); every file is hashed \
                 at every start"
            ),
        }
    }
}

/// The SHA-256 the record of `dir` holds per file (names in lower case), to choose the
/// manifest to try first. Empty when there is no record or it cannot be used; whether it
/// can is judged by `read_receipt`, not here.
pub(super) fn recorded_hashes(dir: &Path) -> std::collections::HashMap<String, String> {
    let Ok(text) = std::fs::read_to_string(dir.join(RECEIPT_FILE)) else {
        return Default::default();
    };
    let Ok(whole) = serde_json::from_str::<serde_json::Value>(&text) else {
        return Default::default();
    };
    whole["files"]
        .as_array()
        .map(|files| {
            files
                .iter()
                .filter_map(|file| {
                    Some((
                        file["name"].as_str()?.to_ascii_lowercase(),
                        file["sha256"].as_str()?.to_string(),
                    ))
                })
                .collect()
        })
        .unwrap_or_default()
}

/// `written_by` of a record this check wrote.
pub(super) const WRITTEN_BY_CHECK: &str = "check";

/// Writes the record of a directory whose files were all hashed and found right. The
/// error is the reason it could not be written; the check then stands without it.
pub(super) fn write_receipt(
    manifest: &RuntimeManifest,
    dir: &Path,
    verified: &[serde_json::Value],
) -> Result<(), String> {
    let complete = verified.len() == manifest.files.len()
        && verified
            .iter()
            .all(|file| file["modified_unix_ns"].is_u64());
    if !complete {
        return Err("a modification time could not be read".into());
    }
    let record = serde_json::json!({
        "format": RECEIPT_FORMAT,
        "release": manifest.release,
        "onnxruntime": manifest.onnxruntime,
        // Not the provisioning step: this check hashed the files it found. Where they
        // came from is not known here, so no source is recorded.
        "written_by": WRITTEN_BY_CHECK,
        "verified_unix_s": unix_seconds_now(),
        // Which manifest of the release the files matched.
        "matched_source": manifest.source.kind,
        "files": verified,
    });
    write_record(dir, &record)
}

/// Brings a record up to date after files that it did not have with their present
/// modification time were hashed and found right. Everything else of the record stays:
/// `written_by` still names who verified the directory first, and a provisioning record
/// keeps its source. The refresh itself is noted under `reverified`.
pub(super) fn refresh_receipt(
    dir: &Path,
    receipt: &Receipt,
    stale: &[serde_json::Value],
) -> Result<(), String> {
    if !stale.iter().all(|file| file["modified_unix_ns"].is_u64()) {
        return Err("a modification time could not be read".into());
    }
    let mut record = receipt.whole.clone();
    let files = record
        .get_mut("files")
        .and_then(|files| files.as_array_mut())
        .ok_or("the record has no list of files")?;
    for entry in stale {
        let name = entry["name"].as_str().unwrap_or_default();
        let recorded = files.iter_mut().find(|recorded| {
            recorded["name"]
                .as_str()
                .is_some_and(|recorded| recorded.eq_ignore_ascii_case(name))
        });
        match recorded {
            Some(recorded) => *recorded = entry.clone(),
            None => files.push(entry.clone()),
        }
    }
    record["reverified"] = serde_json::json!({
        "by": WRITTEN_BY_CHECK,
        "unix_s": unix_seconds_now(),
        "files": stale.iter().map(|entry| entry["name"].clone()).collect::<Vec<_>>(),
    });
    write_record(dir, &record)
}

fn unix_seconds_now() -> u64 {
    std::time::SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|since_epoch| since_epoch.as_secs())
        .unwrap_or(0)
}

/// Writes a record into `dir`, whole or not at all.
fn write_record(dir: &Path, record: &serde_json::Value) -> Result<(), String> {
    let text = serde_json::to_string_pretty(record).map_err(|error| error.to_string())?;
    let path = dir.join(RECEIPT_FILE);
    // Through a file of this process, renamed into place: two processes that check the
    // same directory at once each write a whole record.
    let partial = dir.join(format!(".{RECEIPT_FILE}.{}.partial", std::process::id()));
    let written = std::fs::write(&partial, text + "\n")
        .and_then(|()| std::fs::rename(&partial, &path))
        .map_err(|error| format!("writing {}: {error}", path.display()));
    match &written {
        Ok(()) => remove_leftover_partials(dir),
        Err(_) => {
            let _ = std::fs::remove_file(&partial);
        }
    }
    written
}

/// Temporary record files that an interrupted write left in `dir` (of this tool or of
/// the provisioning step) are removed once a record was written. Only files older than a
/// minute: a younger one may be another process's write that is under way.
fn remove_leftover_partials(dir: &Path) {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    let prefix = format!(".{RECEIPT_FILE}.");
    for entry in entries.flatten() {
        let name = entry.file_name();
        let name = name.to_string_lossy();
        if !(name.starts_with(&prefix) && name.ends_with(".partial")) {
            continue;
        }
        let old = entry.metadata().is_ok_and(|metadata| {
            metadata.is_file()
                && metadata
                    .modified()
                    .ok()
                    .and_then(|modified| modified.elapsed().ok())
                    .is_some_and(|age| age.as_secs() > 60)
        });
        if old {
            let _ = std::fs::remove_file(entry.path());
        }
    }
}
