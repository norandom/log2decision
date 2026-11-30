//! Occurrence projections (triager task 3.1; requirements 1.3, 2.4, 4.3, 5.2, 6.1, 6.3
//! and 6.4): the declared timestamp and field values of every occurrence of a snapshot,
//! repeats included, kept beside the relation so that field and time drill-down reads
//! committed tables only.
//!
//! A scope keeps the first position and the exact count of an original. A projection
//! is one more admitted pass over the source (design.md, "What the foundation already
//! supplies"): the archive's reader hands every accepted occurrence to an observer
//! before identical texts are collapsed (`ZipBatches::observe`), and each occurrence is
//! attributed to its original by its native identity. The pass runs when a client
//! declares projections at `triager_open`, or as an explicit re-scan of an open
//! snapshot (`triager_open` with `snapshot`). Nothing else reads the source for it.
//!
//! # What an occurrence carries
//!
//! - `source`: the archive entry it was read from, always;
//! - each declared field: the value of Splunk-style automatic `key=value` extraction
//!   from the record's text (`from: "kv"`, the semantics of the terminal search,
//!   `flow::query::field::kv_value`), or the first capture group of a regular
//!   expression over the entry path (`from: "entry"`);
//! - the declared timestamp: the record's leading ISO 8601 timestamp (`from: "text"`),
//!   the value of a `key=value` field (`from: "kv"`) or a capture of the entry path
//!   (`from: "entry"`), read as ISO 8601 with `Z` or an offset (`parse_iso`, as the
//!   terminal's `_time`) or, with `format: "date"`, as a `YYYY-MM-DD` day at 00:00 UTC.
//!   A timestamp without a zone is not trusted: it is counted as invalid.
//!
//! Text-derived values are the same for every occurrence of an original; entry-derived
//! values differ when one text was read from several entries. Missing values (no key,
//! no capture), invalid values (a timestamp that does not read, a value longer than
//! [`MAX_VALUE_BYTES`]) and values beyond the retained limit of a field (`max_values`,
//! the first values seen in read order) are counted apart and never guessed.
//!
//! # The table
//!
//! One fixed-width record per occurrence: the row of its original, its packed position,
//! its time and the value IDs of its fields, sorted by row and position
//! (`crate::extsort`). A table is in memory when the budget admits it and the host did
//! not place tables on disk, and in the work directory otherwise; both are read in
//! blocks of [`READER_RECORDS`]. The order does not depend on the batch size, on how
//! many entries were read at once or on where deduplication went, so neither does
//! anything computed from it.
//!
//! # One projection a snapshot
//!
//! A re-scan keeps every declaration of the snapshot's latest projection and adds the
//! new ones; a declaration under a name that is declared otherwise is refused. Field
//! and time views are evaluated against the latest projection, which declares all a
//! view's filter names. A projection is bound to its snapshot: another source,
//! revision, entry filter or reader setting is another snapshot with no projection.

use std::sync::Arc;

use l2d_core::{ArchivePosition, L2dError};
use serde_json::{Value, json};

use super::state::Snapshot;
use super::tables::Table;

// The children keep their paths `super::<module>::...` of the service's modules:
// these imports make them resolve through this module.
use super::{facets, inspect, ops};

mod build;
mod declare;
mod extract;
mod filter;
mod missing;
mod spec;
mod times;

use extract::{Extractor, io_failed};
use times::value_time;

pub(crate) use build::run;
pub(crate) use declare::{FieldFrom, FieldSpec, Spec, TimeFormat, TimeFrom, TimeSpec};
pub(crate) use extract::{ProjectSource, ProjectTask, build_fixed_bytes, dictionaries_bytes};
pub(crate) use filter::{Clause, Filter, Resolved, covering, resolve};
pub(crate) use missing::missing;
pub(crate) use spec::dictionary_bytes;
pub(crate) use times::{iso, leading_time, parse_instant};

/// The most declared fields of a projection, beside `source`.
pub(crate) const MAX_FIELDS: usize = 8;
/// The most regular expressions over entry paths a projection declares.
pub(crate) const MAX_CAPTURES: usize = 4;
/// The most bytes of one capture expression.
pub(crate) const MAX_CAPTURE_BYTES: usize = 256;
/// Values a field retains when the request names no limit, and the most it may name.
pub(crate) const DEFAULT_MAX_VALUES: u64 = 10_000;
pub(crate) const MAX_MAX_VALUES: u64 = 100_000;
/// The most bytes of one field value; a longer one is counted as invalid.
pub(crate) const MAX_VALUE_BYTES: usize = 256;
/// The built-in field of every occurrence: the archive entry it was read from.
pub(crate) const SOURCE_FIELD: &str = "source";
/// The revision of the extraction rules: part of what a projection binds.
pub(crate) const EXTRACTOR_REVISION: &str = "triager-projection-v1 (kv: flow::query::field::kv_value; time: iso8601 with zone, date as 00:00 UTC)";
/// The most clauses of a field or time view's occurrence filter: one a drill.
pub(crate) const MAX_CLAUSES: usize = 16;

/// The records a table is read through at a time.
pub(crate) const READER_RECORDS: usize = 4_096;
/// What a record takes beside its value IDs: row, position and time.
const RECORD_FIXED_BYTES: usize = 24;
/// The widest record.
pub(crate) const MAX_RECORD_BYTES: usize = RECORD_FIXED_BYTES + 4 * MAX_FIELDS;
/// The buffer a table is read through.
pub(crate) const READER_BYTES: u64 = (READER_RECORDS * MAX_RECORD_BYTES) as u64;
/// The buffer the spool of a projection is written through.
const SPOOL_BUFFER_BYTES: u64 = 64 * 1024;
/// What a build holds beside its shares: the value IDs of the current entry, the record
/// on its way, the digest and the result.
const BUILD_FIXED_BYTES: u64 = 256 * 1024;

pub(crate) const TIME_MISSING: i64 = i64::MIN;
pub(crate) const TIME_INVALID: i64 = i64::MIN + 1;
pub(crate) const VALUE_MISSING: u32 = u32::MAX;
pub(crate) const VALUE_OVERFLOW: u32 = u32::MAX - 1;
pub(crate) const VALUE_INVALID: u32 = u32::MAX - 2;

// --- The projection --------------------------------------------------------------------

/// The values a field retained, by ID, and whether each reads as a number.
pub(crate) struct Dictionary {
    pub values: Vec<Box<str>>,
    pub numeric: Vec<bool>,
    /// Whether an occurrence had a value beyond the retained limit.
    pub overflowed: bool,
}

impl Dictionary {
    pub fn held_bytes(&self) -> u64 {
        (self.values.capacity() * std::mem::size_of::<Box<str>>()
            + self.values.iter().map(|value| value.len()).sum::<usize>()
            + self.numeric.capacity()) as u64
    }

    pub fn find(&self, value: &str) -> Option<u32> {
        self.values
            .iter()
            .position(|known| &**known == value)
            .map(|at| at as u32)
    }
}

/// One immutable occurrence projection of a snapshot.
pub(crate) struct Projection {
    pub handle: String,
    pub snapshot: Arc<Snapshot>,
    pub spec: Spec,
    /// A digest of the table's records: the same for the same occurrences, whatever
    /// the batch size or the placement.
    pub revision: String,
    pub dictionaries: Vec<Dictionary>,
    pub table: Table,
    pub records: u64,
    pub width: usize,
    pub result: String,
    /// What it held when it was committed; as [`super::state::Set::held`].
    pub held: u64,
}

impl Projection {
    /// The value of field `field` with ID `id`, or the class it stands for.
    pub fn value(&self, field: usize, id: u32) -> Option<&str> {
        self.dictionaries[field]
            .values
            .get(id as usize)
            .map(|value| &**value)
    }

    /// The path of the archive entry with index `entry`.
    pub fn entry_path(&self, entry: u32) -> &str {
        self.snapshot
            .summary
            .entries
            .get(entry as usize)
            .map_or("", |report| report.path.as_str())
    }

    pub fn entries(&self) -> usize {
        self.snapshot.summary.entries.len()
    }

    /// The first record of the occurrences of `row`, or where they would be.
    pub fn first_of_row(&self, row: u64) -> Result<u64, L2dError> {
        let (mut low, mut high) = (0u64, self.records);
        let mut cell = [0u8; 8];
        while low < high {
            let middle = low + (high - low) / 2;
            self.table.read(middle * self.width as u64, &mut cell)?;
            if u64::from_le_bytes(cell) < row {
                low = middle + 1;
            } else {
                high = middle;
            }
        }
        Ok(low)
    }

    /// What the result names of the table.
    pub fn describe(&self) -> Value {
        json!({
            "projection": self.handle,
            "revision": self.revision,
            "declared": self.spec.describe(),
            "occurrences": self.records,
            "table": {
                "on_disk": self.table.is_on_disk(),
                "bytes": self.table.byte_len(),
                "record_bytes": self.width,
            },
        })
    }
}

/// One occurrence as a table record holds it.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Occurrence {
    pub row: u64,
    pub position: u64,
    pub time: i64,
    pub ids: [u32; MAX_FIELDS],
}

impl Occurrence {
    pub fn entry(&self) -> u32 {
        ArchivePosition::unpack(self.position).entry
    }

    pub fn line(&self) -> u64 {
        ArchivePosition::unpack(self.position).line
    }

    pub fn has_time(&self) -> bool {
        self.time > TIME_INVALID
    }

    pub(crate) fn decode(record: &[u8], fields: usize) -> Self {
        let word = |at: usize| u64::from_le_bytes(record[at..at + 8].try_into().expect("8 bytes"));
        let mut ids = [VALUE_MISSING; MAX_FIELDS];
        for (field, id) in ids.iter_mut().enumerate().take(fields) {
            let at = RECORD_FIXED_BYTES + 4 * field;
            *id = u32::from_le_bytes(record[at..at + 4].try_into().expect("4 bytes"));
        }
        Self {
            row: word(0),
            position: word(8),
            time: word(16) as i64,
            ids,
        }
    }

    fn encode(&self, fields: usize, out: &mut [u8]) {
        out[0..8].copy_from_slice(&self.row.to_le_bytes());
        out[8..16].copy_from_slice(&self.position.to_le_bytes());
        out[16..24].copy_from_slice(&self.time.to_le_bytes());
        for field in 0..fields {
            let at = RECORD_FIXED_BYTES + 4 * field;
            out[at..at + 4].copy_from_slice(&self.ids[field].to_le_bytes());
        }
    }
}

/// Reads the records of a table in order, [`READER_RECORDS`] at a time through a
/// buffer of at most [`READER_BYTES`], which the caller holds in the budget.
pub(crate) struct Reader<'p> {
    projection: &'p Projection,
    buffer: Vec<u8>,
    next: u64,
    at: usize,
    filled: usize,
    /// The records read so far.
    pub read: u64,
}

impl<'p> Reader<'p> {
    pub fn new(projection: &'p Projection, from: u64) -> Self {
        Self {
            projection,
            buffer: vec![0u8; READER_RECORDS * projection.width],
            next: from,
            at: 0,
            filled: 0,
            read: 0,
        }
    }

    pub fn next(&mut self) -> Result<Option<Occurrence>, L2dError> {
        let width = self.projection.width;
        if self.at == self.filled {
            let left = self.projection.records.saturating_sub(self.next);
            if left == 0 {
                return Ok(None);
            }
            let records = left.min(READER_RECORDS as u64) as usize;
            self.projection.table.read(
                self.next * width as u64,
                &mut self.buffer[..records * width],
            )?;
            self.next += records as u64;
            self.at = 0;
            self.filled = records * width;
        }
        let occurrence = Occurrence::decode(
            &self.buffer[self.at..self.at + width],
            self.projection.spec.fields.len(),
        );
        self.at += width;
        self.read += 1;
        Ok(Some(occurrence))
    }
}

#[cfg(test)]
mod tests;
