//! What a mark set was made on: the input (a file or an archive) with the reader
//! interpretation its positions are bound to, the store, and what marking needs of a
//! store.

use std::fs;
use std::io;
use std::path::Path;

use polars::prelude::DataFrame;
use serde::{Deserialize, Serialize};

use crate::error::L2dError;
use crate::memory::MemoryBudget;
use crate::types::LogsFrame;
use crate::zip_input::ZipInputSettings;

use super::io_failure;

/// The input a mark set was made on.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MarkedInput {
    /// Stable absolute source location. Legacy artifacts can contain the original spelling.
    pub path: String,
    /// The SHA-256 of the input file (of the archive file for an archive).
    pub content_sha256: String,
    /// For an archive, the entry patterns it was read with (empty: every entry); `None`
    /// for a file.
    pub archive_entries: Option<Vec<String>>,
    /// Binds reviewed positions to the effective reader interpretation. Older files
    /// still deserialize, but need a new review before their positions can be used.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub interpretation: Option<InputInterpretation>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum InputInterpretation {
    FileRowsV1 { sha256: String },
    ArchiveLinesV1 { max_record_bytes: u64 },
}

impl InputInterpretation {
    /// Hash the ordered frame without duplicating log text, including endpoint keys,
    /// omissions versus empty strings, and counts after deduplication.
    pub fn file(logs: &LogsFrame, budget: &MemoryBudget) -> Result<Self, L2dError> {
        use sha2::{Digest, Sha256};
        fn field(hash: &mut Sha256, value: &str) {
            hash.update((value.len() as u64).to_le_bytes());
            hash.update(value.as_bytes());
        }
        let frame = logs.frame();
        let strings = |name| {
            frame
                .column(name)
                .expect("checked frame")
                .str()
                .expect("string")
        };
        let texts = strings(LogsFrame::TEXT);
        let labels = strings(LogsFrame::LABEL);
        let groups = strings(LogsFrame::GROUP);
        let positions = frame
            .column(LogsFrame::FIRST_POSITION)
            .expect("checked frame")
            .u64()
            .expect("position");
        let occurrences = frame
            .column(LogsFrame::OCCURRENCES)
            .expect("checked frame")
            .u32()
            .expect("occurrences");
        let mut hash = Sha256::new();
        hash.update(b"l2d-file-rows-v1");
        let mut add = |i| {
            let pos = positions.get(i).expect("non-null position");
            hash.update(pos.to_le_bytes());
            hash.update(occurrences.get(i).expect("non-null count").to_le_bytes());
            field(&mut hash, texts.get(i).expect("non-null text"));
            field(&mut hash, labels.get(i).expect("non-null label"));
            let group = groups.get(i);
            hash.update([u8::from(group.is_some())]);
            if let Some(group) = group {
                field(&mut hash, group);
            }
        };
        // Input adapters emit first-position order. Discovery can also present the
        // same rows in another order. Only that case needs an index reservation.
        if positions.into_no_null_iter().is_sorted() {
            (0..logs.len()).for_each(&mut add);
        } else {
            let bytes = (logs.len() as u64).saturating_mul(std::mem::size_of::<usize>() as u64);
            budget.require_whole(bytes, "ordering original positions for the history digest")?;
            let mut indices: Vec<_> = (0..logs.len()).collect();
            indices.sort_unstable_by_key(|i| positions.get(*i).expect("non-null position"));
            indices.into_iter().for_each(add);
        }
        Ok(Self::FileRowsV1 {
            sha256: format!("{:x}", hash.finalize()),
        })
    }
    pub fn archive(settings: &ZipInputSettings) -> Self {
        Self::ArchiveLinesV1 {
            max_record_bytes: settings.max_record_bytes,
        }
    }
}

impl MarkedInput {
    /// Physical inputs use the resolved filesystem location. Library callers also
    /// mark materialized frames whose supplied source name has no backing file.
    /// Anchor those names now; reopening still requires the original bytes and rows.
    pub fn source_location(path: &Path) -> Result<String, L2dError> {
        let location = match fs::canonicalize(path) {
            Ok(physical) => physical,
            Err(error) if error.kind() == io::ErrorKind::NotFound => {
                std::path::absolute(path).map_err(|e| io_failure("resolving", path, &e))?
            }
            Err(error) => return Err(io_failure("resolving", path, &error)),
        };
        location
            .into_os_string()
            .into_string()
            .map_err(|_| L2dError::Refused {
                reason: format!(
                    "the source location {} cannot be recorded losslessly in JSON",
                    path.display()
                ),
            })
    }

    /// An older relative reference has no saved base and cannot establish which
    /// physical source the analyst used.
    pub fn saved_location(&self) -> Result<&Path, L2dError> {
        let path = Path::new(&self.path);
        if path.is_absolute() {
            return Ok(path);
        }
        Err(L2dError::Refused {
            reason: format!(
                "the saved source {} is relative and has no recorded working directory; repeat the search or mark under a new name",
                path.display()
            ),
        })
    }

    pub fn require_interpretation(&self, actual: &InputInterpretation) -> Result<(), L2dError> {
        if self.interpretation.as_ref() == Some(actual) {
            return Ok(());
        }
        Err(L2dError::Refused {
            reason: format!(
                "the saved mark source {} has a different or unverified input interpretation; read it as originally reviewed, or mark it again under a new name",
                self.path
            ),
        })
    }
}

/// The store a mark set was made on.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MarkedStore {
    /// The store's name (`stores/<name>.db`).
    pub name: String,
    /// The SHA-256 over the ids of all its logs in sorted order.
    pub content_sha256: String,
}

/// What a mark set was made on.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum MarkedSource {
    Input(MarkedInput),
    Store(MarkedStore),
}

impl MarkedSource {
    /// Pair unmodified legacy absolute spellings with newly resolved paths only
    /// when the file, reader interpretation and original bytes all agree.
    pub fn same_history(&self, other: &Self) -> bool {
        if self == other {
            return true;
        }
        let (Self::Input(a), Self::Input(b)) = (self, other) else {
            return false;
        };
        if a.content_sha256 != b.content_sha256
            || a.archive_entries != b.archive_entries
            || a.interpretation.is_none()
            || a.interpretation != b.interpretation
        {
            return false;
        }
        let (Ok(first), Ok(second)) = (a.saved_location(), b.saved_location()) else {
            return false;
        };
        matches!((first.canonicalize(),second.canonicalize()),(Ok(x),Ok(y)) if x==y)
    }
}

/// What marking needs of a store. `l2d-store` implements it for its `Store`; this
/// crate defines it because it cannot depend on that one (owner decision of
/// 2026-11-16).
///
/// Every method works within `budget` on top of what the caller holds in it, and gives
/// the budget back as it found it, whatever the outcome.
pub trait MarkStore {
    /// The store's name.
    fn store_name(&self) -> &str;

    /// The SHA-256, in lower-case hexadecimal, over the ids of all stored logs in
    /// sorted order, read as a stream: nothing grows with the number of logs.
    fn content_sha256(&self, budget: &mut MemoryBudget) -> Result<String, L2dError>;

    /// Hands `each` the id of every stored log whose text contains `phrase` byte for
    /// byte, found through the store's text index. Before it hands out the first, the
    /// store counts the matches and asks the budget for `id_bytes` for each beside what
    /// its search holds; [`L2dError::Refused`] with the figures when that does not fit.
    fn phrase_ids(
        &self,
        phrase: &str,
        id_bytes: u64,
        budget: &mut MemoryBudget,
        each: &mut dyn FnMut(&str),
    ) -> Result<(), L2dError>;

    /// Hands `each` the stored logs in batches, in the order they were stored, as frames
    /// of `seq` (Int64), `id` and `text` (String). A batch is cut so that it, and
    /// `per_row` bytes for each of its rows, fit beside what the read holds and what the
    /// caller holds beside it: `beside` before the first batch, and after each batch
    /// what `each` returns. [`L2dError::Refused`] with the figures when not even one
    /// row of the longest text fits.
    fn text_batches(
        &self,
        beside: u64,
        per_row: u64,
        budget: &mut MemoryBudget,
        each: &mut dyn FnMut(&DataFrame) -> Result<u64, L2dError>,
    ) -> Result<(), L2dError>;
}
