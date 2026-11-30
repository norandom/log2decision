//! What an open scope states, and the originals and rows of its relation looked up by
//! record ID, native identity or row.

use l2d_core::{ArchivePosition, L2dError, MarkedSource};
use sha2::{Digest, Sha256};

use super::index::{ID_BYTES, KEY_BYTES};
use l2d_core::zip_input::{DiskDedup, SelectedBytes};

use super::{
    Locator, NativeId, Original, OriginalId, RowBlock, Scope, ScopeBinding, ScopeCompleteness,
    SourceKind,
};

impl Scope {
    /// The immutable handle: the SHA-256 of [`Scope::binding`].
    pub fn handle(&self) -> &str {
        &self.handle
    }

    pub fn binding(&self) -> &ScopeBinding {
        &self.binding
    }

    pub fn source(&self) -> &MarkedSource {
        &self.binding.source
    }

    pub fn kind(&self) -> SourceKind {
        self.kind
    }

    pub fn completeness(&self) -> &ScopeCompleteness {
        &self.completeness
    }

    /// The distinct originals of the scope.
    pub fn originals(&self) -> u64 {
        self.index.rows()
    }

    /// The accepted records of the scope: the occurrences of its originals.
    pub fn occurrences(&self) -> u64 {
        self.index.occurrences()
    }

    /// Whether the relation is read from the work directory.
    pub fn index_on_disk(&self) -> bool {
        self.index.on_disk()
    }

    /// Whether the archive's deduplication went on on disk while the scope was opened.
    /// Part of what the open cost, not of what the scope binds.
    pub fn dedup_on_disk(&self) -> bool {
        self.dedup.is_some()
    }

    /// What the archive's deduplication wrote to disk while the scope was opened;
    /// `None` when it stayed in memory. Part of what the open cost.
    pub fn disk_dedup(&self) -> Option<DiskDedup> {
        self.dedup
    }

    /// The entries of the archive the scope selected with their bytes, packed and
    /// unpacked; `None` for a file or a store. Part of what the open cost.
    pub fn selected_bytes(&self) -> Option<SelectedBytes> {
        self.selected
    }

    /// How many entries of the archive were read at the same time while the scope was
    /// opened; `None` for a file or a store. Part of what the open cost, not of what
    /// the scope binds.
    pub fn archive_readers(&self) -> Option<usize> {
        self.archive_readers
    }

    /// What the scope keeps in memory. Its owner holds this in the budget for as long
    /// as the scope lives.
    pub fn held_bytes(&self) -> u64 {
        self.index.held_bytes() + self.retained
    }

    /// What the scope keeps in its work directory.
    pub fn disk_bytes(&self) -> u64 {
        self.index.disk_bytes()
    }

    /// The most the relation took in the work directory while the scope was opened,
    /// the archive's own deduplication aside. Part of what the open cost.
    pub fn disk_peak_bytes(&self) -> u64 {
        self.index.disk_peak()
    }

    /// Whether the source handed its originals out in another order than their
    /// record IDs, so that the relation was sorted on disk. Part of what the open
    /// cost, not of what the scope binds.
    pub fn index_sorted(&self) -> bool {
        self.index.sorted()
    }

    /// The original a record ID of this scope names; `None` when it names none.
    pub fn original(&self, id: OriginalId) -> Result<Option<Original>, L2dError> {
        match self.index.find_position(id.0)? {
            Some(row) => self.original_at(row).map(Some),
            None => Ok(None),
        }
    }

    /// The row of the relation that holds the original first read at `position`.
    ///
    /// Rows are in the order of the record IDs, whatever order the source handed its
    /// originals out in: the lowest record ID is row 0. A row is still no part of a
    /// result: results name originals by their record ID.
    pub(crate) fn row_of(&self, position: u64) -> Result<Option<u64>, L2dError> {
        self.index.find_position(position)
    }

    /// The row of the original whose text is `text`: its native identity
    /// ([`NativeId`], the ID `l2d_store::log_id` gives the source and the text) looked up
    /// in the relation. For a pass over the source that sees every occurrence of an
    /// original, repeats included, and attributes each to its original (task 3.1).
    /// Allocates nothing. [`L2dError::Runtime`] for a scope whose source has no path
    /// that IDs are derived from (a store).
    pub(crate) fn row_of_text(&self, text: &str) -> Result<Option<u64>, L2dError> {
        let source = self
            .binding
            .policy_id_source
            .as_deref()
            .ok_or_else(|| L2dError::Runtime {
                detail: "a scope over a store names its originals by stored ID, not by text".into(),
            })?;
        // As `l2d_store::log_id`, without the hexadecimal form.
        let mut hasher = Sha256::new();
        hasher.update((source.len() as u64).to_le_bytes());
        hasher.update(source.as_bytes());
        hasher.update(text.as_bytes());
        let id: [u8; ID_BYTES] = hasher.finalize().into();
        self.index.find_id(&id)
    }

    /// [`Scope::row_of`] for many lookups in a row, as a read of a source or of a
    /// membership file makes them: `near` keeps the run of rows around the last row
    /// found, and a position within that run is found there without a read. The rows
    /// are in the order of their positions, so a source that hands its originals out
    /// in that order reads the relation once, a run at a time, instead of once per
    /// original; that matters when the relation is on disk.
    pub(crate) fn row_near(
        &self,
        position: u64,
        near: &mut RowBlock,
    ) -> Result<Option<u64>, L2dError> {
        if near.rows > 0 {
            let last = near.first + near.rows as u64 - 1;
            if (near.position(near.first)..=near.position(last)).contains(&position) {
                // The run holds every row between its ends: a position that is not
                // in it names no original.
                let (mut low, mut high) = (near.first, last + 1);
                while low < high {
                    let middle = low + (high - low) / 2;
                    match near.position(middle).cmp(&position) {
                        std::cmp::Ordering::Equal => return Ok(Some(middle)),
                        std::cmp::Ordering::Less => low = middle + 1,
                        std::cmp::Ordering::Greater => high = middle,
                    }
                }
                return Ok(None);
            }
        }
        let found = self.row_of(position)?;
        if let Some(row) = found {
            self.rows(row - row % RowBlock::ROWS, true, near)?;
        }
        Ok(found)
    }

    /// Reads the rows from `first` on into `block`, at most [`RowBlock::ROWS`] and to
    /// the end of the relation: their occurrence counts, and with `positions` their
    /// record IDs. Returns how many rows the block holds.
    pub(crate) fn rows(
        &self,
        first: u64,
        positions: bool,
        block: &mut RowBlock,
    ) -> Result<u64, L2dError> {
        let rows = RowBlock::ROWS.min(self.index.rows().saturating_sub(first)) as usize;
        let keys = positions.then(|| &mut block.keys[..rows * KEY_BYTES as usize]);
        self.index
            .read_rows(first, keys, &mut block.counts[..rows * 4])?;
        block.first = first;
        block.rows = rows;
        Ok(rows as u64)
    }

    /// The original in `row` of the relation; see [`Scope::row_of`].
    pub(crate) fn row(&self, row: u64) -> Result<Original, L2dError> {
        self.original_at(row)
    }

    pub(super) fn original_at(&self, row: u64) -> Result<Original, L2dError> {
        let entry = self.index.entry(row)?;
        let first = match self.kind {
            SourceKind::File => Locator::FileRecord {
                position: entry.position,
            },
            SourceKind::Archive => {
                let at = ArchivePosition::unpack(entry.position);
                Locator::ArchiveLine {
                    entry: at.entry,
                    line: at.line,
                }
            }
            SourceKind::Store => Locator::StoreRow {
                seq: i64::try_from(entry.position).map_err(|_| L2dError::Runtime {
                    detail: "a stored row lies beyond the rows of a store".into(),
                })?,
            },
        };
        Ok(Original {
            id: OriginalId(entry.position),
            first,
            occurrences: u64::from(entry.count),
            native_id: NativeId(entry.id),
        })
    }
}
