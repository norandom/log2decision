//! Reading a source into a scope's relation: the errors of a read, the batches written
//! to the spool, what the summary of a read takes in memory, and what the read left
//! out.

use std::collections::BTreeMap;
use std::fs::File;
use std::io::Read;
use std::path::Path;

use l2d_core::polars::prelude::{Column, DataFrame, PolarsError};
use l2d_core::resource::ResourceGuard;
use l2d_core::{ArchiveSummary, EntrySkip, InputSummary, L2dError, LogsFrame};
use sha2::{Digest, Sha256};

use super::index::{ID_BYTES, Index, Spool};

use super::{CountReason, MAX_REASONS, NativeId, OTHER_REASONS, ScopeCompleteness, Unit};

fn frame_failed(error: PolarsError) -> L2dError {
    L2dError::Runtime {
        detail: format!("reading a batch for a triager scope failed: {error}"),
    }
}

pub(super) fn refused(reason: impl Into<String>) -> L2dError {
    L2dError::Refused {
        reason: reason.into(),
    }
}

fn native_id(source: &str, text: &str) -> Result<[u8; ID_BYTES], L2dError> {
    NativeId::from_hex(&l2d_store::log_id(source, text))
        .map(|id| id.0)
        .ok_or_else(|| L2dError::Runtime {
            detail: "a log ID is not 64 hexadecimal characters".into(),
        })
}

/// Writes the originals of one batch; their counts too when the batch states the
/// final ones.
pub(super) fn spool_logs(
    spool: &mut Spool,
    logs: &LogsFrame,
    id_source: &str,
    counts: bool,
) -> Result<(), L2dError> {
    let frame = logs.frame();
    let texts = frame
        .column(LogsFrame::TEXT)
        .and_then(Column::str)
        .map_err(frame_failed)?;
    let positions = frame
        .column(LogsFrame::FIRST_POSITION)
        .and_then(Column::u64)
        .map_err(frame_failed)?;
    let occurrences = frame
        .column(LogsFrame::OCCURRENCES)
        .and_then(Column::u32)
        .map_err(frame_failed)?;
    for ((text, position), count) in texts.iter().zip(positions.iter()).zip(occurrences.iter()) {
        let (Some(text), Some(position), Some(count)) = (text, position, count) else {
            return Err(L2dError::Runtime {
                detail: "a batch for a triager scope holds a null".into(),
            });
        };
        spool.push(position, &native_id(id_source, text)?)?;
        if counts {
            spool.count(count)?;
        }
    }
    Ok(())
}

pub(super) fn hash_file(path: &Path) -> Result<String, L2dError> {
    let failed = |error: std::io::Error| L2dError::Runtime {
        detail: format!("reading {} again failed: {error}", path.display()),
    };
    let mut file = File::open(path).map_err(failed)?;
    let mut hash = Sha256::new();
    let mut buffer = vec![0u8; 64 * 1024];
    loop {
        let read = file.read(&mut buffer).map_err(failed)?;
        if read == 0 {
            return Ok(format!("{:x}", hash.finalize()));
        }
        hash.update(&buffer[..read]);
    }
}

/// The final resource record is written also when the operation failed; a failure to
/// write it is reported only when the operation itself succeeded.
pub(super) fn finish<T>(guard: ResourceGuard, result: Result<T, L2dError>) -> Result<T, L2dError> {
    let recorded = guard.finish();
    let value = result?;
    recorded?;
    Ok(value)
}

/// What the summary of a file read takes in memory: its skipped records with the room
/// their list and their reasons have, its path and its hash.
pub fn input_summary_bytes(summary: &InputSummary) -> u64 {
    let skipped = summary.skipped.capacity() * std::mem::size_of::<l2d_core::SkippedRecord>()
        + summary
            .skipped
            .iter()
            .map(|record| record.reason.capacity())
            .sum::<usize>();
    (std::mem::size_of::<InputSummary>()
        + summary.source_path.capacity()
        + summary.content_sha256.capacity()
        + skipped) as u64
}

/// What the summary of an archive read takes in memory: [`input_summary_bytes`] and
/// its entry reports with their paths and reasons.
pub fn archive_summary_bytes(summary: &ArchiveSummary) -> u64 {
    let entries = summary.entries.capacity() * std::mem::size_of::<l2d_core::EntryReport>()
        + summary
            .entries
            .iter()
            .map(|entry| {
                entry.path.capacity()
                    + match &entry.skipped {
                        Some(EntrySkip::Damaged(reason)) => reason.capacity(),
                        _ => 0,
                    }
            })
            .sum::<usize>();
    input_summary_bytes(&summary.input) + entries as u64
}

/// Counts what a read left out, by unit and reason.
pub(super) fn completeness(
    index: &Index,
    summary: &InputSummary,
    entries: &[l2d_core::EntryReport],
) -> Result<ScopeCompleteness, L2dError> {
    let skipped_records = summary.skipped.len() as u64;
    if summary.distinct_texts != index.rows()
        || index.occurrences().saturating_add(skipped_records) != summary.records
    {
        return Err(L2dError::Runtime {
            detail: format!(
                "the scope's relation holds {} originals with {} occurrences, and the reader \
                 reports {} distinct texts in {} records of which {skipped_records} were skipped",
                index.rows(),
                index.occurrences(),
                summary.distinct_texts,
                summary.records
            ),
        });
    }
    let mut reasons: BTreeMap<(Unit, &str), u64> = BTreeMap::new();
    let mut kept = 0;
    for skipped in &summary.skipped {
        let known = reasons.contains_key(&(Unit::Records, skipped.reason.as_str()));
        let reason = if known || kept < MAX_REASONS {
            kept += usize::from(!known);
            skipped.reason.as_str()
        } else {
            OTHER_REASONS
        };
        *reasons.entry((Unit::Records, reason)).or_default() += 1;
    }
    let (mut read, mut incomplete, mut unsupported, mut excluded) = (0u64, 0u64, 0u64, 0u64);
    let mut methods: BTreeMap<u16, u64> = BTreeMap::new();
    for entry in entries {
        let reason = match &entry.skipped {
            None => {
                read += 1;
                continue;
            }
            Some(EntrySkip::NoPatternMatch) => {
                excluded += 1;
                "matches no entry pattern"
            }
            Some(EntrySkip::Directory) => {
                excluded += 1;
                "directory"
            }
            Some(EntrySkip::Damaged(_)) => {
                incomplete += 1;
                "damaged"
            }
            Some(EntrySkip::NotReached) => {
                incomplete += 1;
                "not reached"
            }
            Some(EntrySkip::UnsupportedMethod(method)) => {
                unsupported += 1;
                *methods.entry(*method).or_default() += 1;
                continue;
            }
            Some(EntrySkip::NotText) => {
                unsupported += 1;
                "not text"
            }
            Some(EntrySkip::Encrypted) => {
                unsupported += 1;
                "encrypted"
            }
            Some(EntrySkip::NestedArchive) => {
                unsupported += 1;
                "nested archive"
            }
            Some(EntrySkip::Link) => {
                unsupported += 1;
                "symbolic link"
            }
        };
        *reasons.entry((Unit::Entries, reason)).or_default() += 1;
    }
    let mut reasons: Vec<CountReason> = reasons
        .into_iter()
        .map(|((unit, reason), count)| CountReason {
            unit,
            count,
            reason: reason.to_string(),
        })
        .collect();
    reasons.extend(methods.into_iter().map(|(method, count)| CountReason {
        unit: Unit::Entries,
        count,
        reason: EntrySkip::UnsupportedMethod(method).to_string(),
    }));
    Ok(ScopeCompleteness {
        complete: skipped_records == 0 && incomplete == 0 && unsupported == 0,
        records_scanned: summary.records,
        occurrences: index.occurrences(),
        originals: index.rows(),
        skipped_records,
        entries_read: read,
        entries_incomplete: incomplete,
        entries_unsupported: unsupported,
        entries_excluded: excluded,
        reasons,
    })
}

/// Writes the stored logs of one batch: row, ID and occurrence count.
pub(super) fn spool_stored(spool: &mut Spool, frame: &DataFrame) -> Result<(), L2dError> {
    let rows = frame
        .column(l2d_store::SEQ)
        .and_then(Column::i64)
        .map_err(frame_failed)?;
    let ids = frame
        .column(l2d_store::query::ID)
        .and_then(Column::str)
        .map_err(frame_failed)?;
    let occurrences = frame
        .column(l2d_store::OCCURRENCES)
        .and_then(Column::u32)
        .map_err(frame_failed)?;
    for ((row, id), count) in rows.iter().zip(ids.iter()).zip(occurrences.iter()) {
        let stored = row
            .and_then(|row| u64::try_from(row).ok())
            .zip(id.and_then(NativeId::from_hex))
            .zip(count);
        let Some(((row, id), count)) = stored else {
            return Err(L2dError::Runtime {
                detail: "a stored log has no usable row, ID or occurrence count".into(),
            });
        };
        spool.push(row, &id.0)?;
        spool.count(count)?;
    }
    Ok(())
}
