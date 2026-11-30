//! The local relation between the distinct originals of a scope and their native keys.
//!
//! One original is one fixed-width row: its first native position (the record of a
//! file, the packed entry and line of an archive, the `seq` of a stored log), its
//! 32-byte native identity (`l2d_store::log_id`) and its occurrence count. Two
//! open-addressing tables find a row by position and by identity.
//!
//! The rows are written to the work directory while the source is read, so a scan
//! keeps nothing per original in memory. Once the number of originals is known the
//! rows are put in the order of their positions, which is the order of the record IDs:
//! a source that hands its originals out in another order (several entries read at
//! once, deduplication on disk) has its rows sorted on disk within the memory the
//! budget admits (`crate::extsort`). A row number therefore does not depend on batch
//! sizes or spill, and a page of records is a run of rows. The relation is then loaded
//! into memory when the budget admits all of it, and stays on disk otherwise. Both
//! placements run the same code over [`Bytes`], so a lookup gives the same answer in
//! either.

use std::path::Path;

use l2d_core::{L2dError, MemoryBudget};
use sha2::{Digest, Sha256};

mod spool;
mod work;

use work::Bytes;

pub(super) use spool::Spool;
pub(super) use work::Work;
pub(crate) use work::{read_at, write_at};

pub(super) const ID_BYTES: usize = 32;
const POSITION_BYTES: u64 = 8;
pub(super) const KEY_BYTES: u64 = POSITION_BYTES + ID_BYTES as u64;
const COUNT_BYTES: u64 = 4;
const SLOT_BYTES: u64 = 8;
/// The buffer of each of the two files written during a scan.
const BUFFER_BYTES: usize = 64 * 1024;
/// How many rows are written between two looks at the free disk space, and how many
/// rows the tables are built from at a time.
const CHUNK_ROWS: u64 = 1_024;

const KEYS: &str = "keys.bin";
const COUNTS: &str = "counts.bin";
const BY_POSITION: &str = "by-position.bin";
const BY_ID: &str = "by-id.bin";
/// The rows with their counts while they are put in order, and the ordered rows.
const UNORDERED: &str = "rows-unordered.bin";
const ORDERED: &str = "rows-ordered.bin";
const ROW_BYTES: u64 = KEY_BYTES + COUNT_BYTES;

fn failed(doing: &str, path: &Path, error: &dyn std::fmt::Display) -> L2dError {
    L2dError::Runtime {
        detail: format!("{doing} {} failed: {error}", path.display()),
    }
}

fn corrupt(detail: &str) -> L2dError {
    L2dError::Runtime {
        detail: format!("the scope's locator index is inconsistent: {detail}"),
    }
}

/// One original as the relation keeps it.
pub(super) struct Entry {
    pub(super) position: u64,
    pub(super) id: [u8; ID_BYTES],
    pub(super) count: u32,
}

/// Where a key is, or the free slot it would take.
enum Probe {
    Found(u64),
    Free(u64),
}

/// Follows the slots of `table` from `hash` until the row whose key bytes at `offset`
/// equal `key`, or a free slot. The tables are at most half full, so this ends.
fn probe(
    table: &Bytes,
    keys: &Bytes,
    mask: u64,
    hash: u64,
    offset: u64,
    key: &[u8],
) -> Result<Probe, L2dError> {
    let mut slot = hash & mask;
    let mut other = [0u8; ID_BYTES];
    let other = &mut other[..key.len()];
    for _ in 0..=mask {
        let mut stored = [0u8; SLOT_BYTES as usize];
        table.read(slot * SLOT_BYTES, &mut stored)?;
        let Some(row) = u64::from_le_bytes(stored).checked_sub(1) else {
            return Ok(Probe::Free(slot));
        };
        keys.read(row * KEY_BYTES + offset, other)?;
        if other == key {
            return Ok(Probe::Found(row));
        }
        slot = (slot + 1) & mask;
    }
    Err(corrupt("a lookup table has no free slot"))
}

/// Spreads a position over the slots (the finalizer of SplitMix64).
fn mix(position: u64) -> u64 {
    let mut value = position.wrapping_add(0x9e37_79b9_7f4a_7c15);
    value = (value ^ (value >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    value = (value ^ (value >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    value ^ (value >> 31)
}

/// The identities are SHA-256 digests: their first bytes are spread already.
fn id_hash(id: &[u8; ID_BYTES]) -> u64 {
    let mut first = [0u8; 8];
    first.copy_from_slice(&id[..8]);
    u64::from_le_bytes(first)
}

/// The relation of a scope: see the module description.
pub(super) struct Index {
    keys: Bytes,
    counts: Bytes,
    by_position: Bytes,
    by_id: Bytes,
    rows: u64,
    mask: u64,
    occurrences: u64,
    digest: String,
    disk_bytes: u64,
    disk_peak: u64,
    /// Whether the source handed its originals out in another order than their
    /// positions, so that the rows were sorted.
    sorted: bool,
    // Last, so that the files above are closed before they are removed.
    work: Work,
}

impl Index {
    /// Fills both tables from the rows, and takes the totals and the digest.
    fn build(&mut self) -> Result<(), L2dError> {
        let mut keys = vec![0u8; (CHUNK_ROWS * KEY_BYTES) as usize];
        let mut counts = vec![0u8; (CHUNK_ROWS * COUNT_BYTES) as usize];
        let mut sum = 0u128;
        let mut row = 0u64;
        while row < self.rows {
            let rows = CHUNK_ROWS.min(self.rows - row) as usize;
            let keys = &mut keys[..rows * KEY_BYTES as usize];
            let counts = &mut counts[..rows * COUNT_BYTES as usize];
            self.keys.read(row * KEY_BYTES, keys)?;
            self.counts.read(row * COUNT_BYTES, counts)?;
            let (keys, _) = keys.as_chunks::<{ KEY_BYTES as usize }>();
            let (counts, _) = counts.as_chunks::<{ COUNT_BYTES as usize }>();
            for (key, count) in keys.iter().zip(counts) {
                let (position, id) = key.split_at(POSITION_BYTES as usize);
                let position_hash = mix(u64::from_le_bytes(position.try_into().expect("8 bytes")));
                let id_hash = id_hash(id.try_into().expect("32 bytes"));
                let count_value = u32::from_le_bytes(*count);
                if count_value == 0 {
                    return Err(corrupt("an original has no occurrence"));
                }
                if count_value == u32::MAX {
                    return Err(L2dError::Refused {
                        reason: format!(
                            "an original of the source occurred {} times or more; the readers \
                             stop counting there, so its exact count is unknown and no scope is \
                             opened",
                            u32::MAX
                        ),
                    });
                }
                let stored = (row + 1).to_le_bytes();
                match probe(
                    &self.by_position,
                    &self.keys,
                    self.mask,
                    position_hash,
                    0,
                    position,
                )? {
                    Probe::Free(slot) => self.by_position.write(slot * SLOT_BYTES, &stored)?,
                    Probe::Found(_) => {
                        return Err(corrupt("two originals share one first position"));
                    }
                }
                match probe(
                    &self.by_id,
                    &self.keys,
                    self.mask,
                    id_hash,
                    POSITION_BYTES,
                    id,
                )? {
                    Probe::Free(slot) => self.by_id.write(slot * SLOT_BYTES, &stored)?,
                    Probe::Found(_) => {
                        return Err(corrupt("two originals share one native identity"));
                    }
                }
                // Order does not matter to a sum, so the digest is the same however the
                // source handed its originals out.
                let mut hash = Sha256::new();
                hash.update(key);
                hash.update(count);
                let mut part = [0u8; 16];
                part.copy_from_slice(&hash.finalize()[..16]);
                sum = sum.wrapping_add(u128::from_le_bytes(part));
                self.occurrences += u64::from(count_value);
                row += 1;
            }
        }
        self.digest = format!("{sum:032x}");
        Ok(())
    }

    pub(super) fn rows(&self) -> u64 {
        self.rows
    }

    pub(super) fn occurrences(&self) -> u64 {
        self.occurrences
    }

    /// A digest over every original's position, identity and count, whatever their
    /// order.
    pub(super) fn digest(&self) -> &str {
        &self.digest
    }

    pub(super) fn on_disk(&self) -> bool {
        self.disk_bytes > 0
    }

    pub(super) fn disk_bytes(&self) -> u64 {
        self.disk_bytes
    }

    /// The most the relation took in the work directory while it was built.
    pub(super) fn disk_peak(&self) -> u64 {
        self.disk_peak
    }

    pub(super) fn sorted(&self) -> bool {
        self.sorted
    }

    pub(super) fn held_bytes(&self) -> u64 {
        self.keys.held() + self.counts.held() + self.by_position.held() + self.by_id.held()
    }

    pub(super) fn entry(&self, row: u64) -> Result<Entry, L2dError> {
        if row >= self.rows {
            return Err(corrupt("a row lies beyond the originals"));
        }
        let mut key = [0u8; KEY_BYTES as usize];
        let mut count = [0u8; COUNT_BYTES as usize];
        self.keys.read(row * KEY_BYTES, &mut key)?;
        self.counts.read(row * COUNT_BYTES, &mut count)?;
        let (position, id) = key.split_at(POSITION_BYTES as usize);
        Ok(Entry {
            position: u64::from_le_bytes(position.try_into().expect("8 bytes")),
            id: id.try_into().expect("32 bytes"),
            count: u32::from_le_bytes(count),
        })
    }

    /// The counts, and with `keys` the positions and identities, of the rows from
    /// `row` on: as many rows as `counts` holds counts of four bytes.
    pub(super) fn read_rows(
        &self,
        row: u64,
        keys: Option<&mut [u8]>,
        counts: &mut [u8],
    ) -> Result<(), L2dError> {
        let rows = (counts.len() / COUNT_BYTES as usize) as u64;
        if row.checked_add(rows).is_none_or(|end| end > self.rows) {
            return Err(corrupt("a run of rows lies beyond the originals"));
        }
        if let Some(keys) = keys {
            debug_assert_eq!(keys.len() as u64, rows * KEY_BYTES);
            self.keys.read(row * KEY_BYTES, keys)?;
        }
        self.counts.read(row * COUNT_BYTES, counts)
    }

    /// The row of the original first read at `position`.
    pub(super) fn find_position(&self, position: u64) -> Result<Option<u64>, L2dError> {
        let key = position.to_le_bytes();
        let found = probe(
            &self.by_position,
            &self.keys,
            self.mask,
            mix(position),
            0,
            &key,
        )?;
        Ok(match found {
            Probe::Found(row) => Some(row),
            Probe::Free(_) => None,
        })
    }

    /// The row of the original with the native identity `id`.
    pub(super) fn find_id(&self, id: &[u8; ID_BYTES]) -> Result<Option<u64>, L2dError> {
        let found = probe(
            &self.by_id,
            &self.keys,
            self.mask,
            id_hash(id),
            POSITION_BYTES,
            id,
        )?;
        Ok(match found {
            Probe::Found(row) => Some(row),
            Probe::Free(_) => None,
        })
    }

    /// One bit per original for a join: in memory when `budget` admits it, in an
    /// unnamed file of the work directory otherwise.
    pub(super) fn seen(&self, budget: &MemoryBudget) -> Result<Seen, L2dError> {
        let bytes = self.rows.div_ceil(8).max(1);
        if budget
            .require_whole(bytes, "noting the originals a join has resolved")
            .is_ok()
        {
            return Ok(Seen {
                bits: Bytes::Memory(vec![0u8; bytes as usize]),
            });
        }
        self.work.require_disk(
            bytes,
            "the originals a join has resolved",
            "nothing was joined",
        )?;
        let file = tempfile::tempfile_in(self.work.path())
            .and_then(|file| file.set_len(bytes).map(|()| file))
            .map_err(|error| failed("creating a file in", self.work.path(), &error))?;
        budget.note_spill();
        Ok(Seen {
            bits: Bytes::Disk(file),
        })
    }
}

/// Which originals a join has resolved so far.
pub(super) struct Seen {
    bits: Bytes,
}

impl Seen {
    pub(super) fn held_bytes(&self) -> u64 {
        self.bits.held()
    }

    /// Notes `row`; `true` when it was noted before.
    pub(super) fn mark(&mut self, row: u64) -> Result<bool, L2dError> {
        let mut byte = [0u8];
        self.bits.read(row / 8, &mut byte)?;
        let bit = 1u8 << (row % 8);
        if byte[0] & bit != 0 {
            return Ok(true);
        }
        byte[0] |= bit;
        self.bits.write(row / 8, &byte)?;
        Ok(false)
    }
}

#[cfg(test)]
mod tests;
