//! Reading a mark-set file back: its bytes parsed, and every field checked before a
//! mark set is made of them.

use std::fs;
use std::path::Path;

use crate::error::L2dError;

use super::{
    FORMAT, FORMAT_REVIEWED_SELECTION, FORMAT_WITH_REDACTIONS, FileIn, KIND, MarkQuery, MarkSet,
    MarkedSource, check_label, check_redactions, io_failure, not_a_mark_set,
};

/// Whether `items` ascend strictly and each is among `marked`.
fn ascending_within<T: Ord>(items: &[T], marked: &[T]) -> bool {
    items.windows(2).all(|pair| pair[0] < pair[1])
        && items.iter().all(|item| marked.binary_search(item).is_ok())
}

/// Reads and checks the file at `path`, expected to hold the mark set `name`.
pub(super) fn read_file(path: &Path, name: &str) -> Result<MarkSet, L2dError> {
    let bytes = fs::read(path).map_err(|error| io_failure("reading", path, &error))?;
    parse_file(&bytes, path, name)
}

/// Checks the bytes of a mark-set file read from `path`, expected to hold the mark set
/// `name`.
pub(super) fn parse_file(bytes: &[u8], path: &Path, name: &str) -> Result<MarkSet, L2dError> {
    let file: FileIn = serde_json::from_slice(bytes)
        .map_err(|error| not_a_mark_set(path, format!("it is not readable: {error}")))?;
    check_file(file, path, name)
}

pub(super) fn check_file(file: FileIn, path: &Path, name: &str) -> Result<MarkSet, L2dError> {
    if (![FORMAT, FORMAT_WITH_REDACTIONS, FORMAT_REVIEWED_SELECTION].contains(&file.format))
        || file.kind != KIND
    {
        return Err(not_a_mark_set(
            path,
            format!(
                "it has format {} and kind '{}', expected {FORMAT} or \
                 {FORMAT_WITH_REDACTIONS} and '{KIND}'",
                file.format, file.kind
            ),
        ));
    }
    if file.format != FORMAT_REVIEWED_SELECTION
        && (file.format == FORMAT_WITH_REDACTIONS) == file.redactions.is_empty()
    {
        return Err(not_a_mark_set(
            path,
            format!(
                "it has format {} with {} redaction rules; format {FORMAT} holds none and \
                 format {FORMAT_WITH_REDACTIONS} holds at least one",
                file.format,
                file.redactions.len()
            ),
        ));
    }
    let reviewed = matches!(file.query, MarkQuery::ReviewedSelection { .. });
    if reviewed != (file.format == FORMAT_REVIEWED_SELECTION) {
        return Err(not_a_mark_set(
            path,
            "reviewed-selection provenance requires explicit format 3",
        ));
    }
    if let MarkQuery::ReviewedSelection {
        selection_revision,
        review_revision,
    } = &file.query
        && [selection_revision, review_revision].iter().any(|s| {
            s.len() != 64
                || !s
                    .bytes()
                    .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
        })
    {
        return Err(not_a_mark_set(path, "invalid reviewed-selection revision"));
    }
    check_redactions(&file.redactions).map_err(|error| match error {
        L2dError::InvalidInput { detail } => not_a_mark_set(path, detail),
        other => other,
    })?;
    if file.name != name {
        return Err(not_a_mark_set(
            path,
            format!("it names the mark set `{}`, not `{name}`", file.name),
        ));
    }
    check_label(file.label).map_err(|_| not_a_mark_set(path, "its label is not bad or good"))?;
    let of_store = matches!(file.source, MarkedSource::Store(_));
    if of_store && (!file.positions.is_empty() || !file.deselected.is_empty()) {
        return Err(not_a_mark_set(
            path,
            "it was made on a store but holds positions",
        ));
    }
    if !of_store && (!file.ids.is_empty() || !file.deselected_ids.is_empty()) {
        return Err(not_a_mark_set(
            path,
            "it was made on an input but holds ids",
        ));
    }
    if !file.positions.windows(2).all(|pair| pair[0] < pair[1]) {
        return Err(not_a_mark_set(
            path,
            "its positions or ids are not in ascending order, or an id is not one",
        ));
    }
    let count = (file.positions.len() + file.ids.len()) as u64;
    if file.count != count {
        return Err(not_a_mark_set(
            path,
            format!(
                "its count is {} but it holds {count} marked logs",
                file.count
            ),
        ));
    }
    let mut subset = true;
    file.deselected_ids.each(|id| {
        subset &= file.ids.contains(id)?;
        Ok(())
    })?;
    if !ascending_within(&file.deselected, &file.positions) || !subset {
        return Err(not_a_mark_set(
            path,
            "its de-selected logs are not marked ones in ascending order",
        ));
    }
    Ok(MarkSet {
        name: file.name,
        label: file.label,
        query: file.query,
        source: file.source,
        positions: file.positions,
        deselected: file.deselected,
        ids: file.ids,
        deselected_ids: file.deselected_ids,
        redactions: file.redactions,
    })
}
