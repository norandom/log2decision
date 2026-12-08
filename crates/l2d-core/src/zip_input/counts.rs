//! The occurrence counts over the archive of the rows handed out: asked of the archive,
//! and read out in chunks through the set in memory and the key and count files of
//! deduplication on disk.

use std::collections::HashMap;

use crate::error::L2dError;
use crate::zip_spill::CountFile;

use super::ZipInput;

impl ZipInput {
    /// The occurrence counts over the archive of the rows handed out so far, in the
    /// order they were handed out, in chunks. Needs a directory for deduplication on
    /// disk ([`ZipInput::spill_into`]): without one the single item is an error.
    pub fn occurrence_counts(&mut self) -> OccurrenceCounts<'_> {
        let files = match &mut self.spill {
            Some(spill) => spill.count_readers(),
            None => Err(L2dError::Runtime {
                detail: "the occurrence counts of the rows are read from the directory for \
                         deduplication on disk, and none was named"
                    .into(),
            }),
        };
        let (keys, counts, failed) = match files {
            Ok((keys, counts)) => (Some(keys), counts, None),
            Err(error) => (None, None, Some(error)),
        };
        OccurrenceCounts {
            set: &self.counts,
            keys,
            counts,
            failed,
        }
    }
}

// --- Occurrence counts ---------------------------------------------------------------------

/// The occurrence counts of the rows handed out: see [`ZipInput::occurrence_counts`].
pub struct OccurrenceCounts<'a> {
    set: &'a HashMap<[u8; 16], u32>,
    /// The keys of the rows handed out during the read.
    keys: Option<CountFile>,
    /// The counts of the rows handed out from disk.
    counts: Option<CountFile>,
    failed: Option<L2dError>,
}

impl Iterator for OccurrenceCounts<'_> {
    type Item = Result<Vec<u32>, L2dError>;

    fn next(&mut self) -> Option<Self::Item> {
        if let Some(error) = self.failed.take() {
            return Some(Err(error));
        }
        let set = self.set;
        let from_keys = self.keys.as_mut().map(|keys| {
            keys.next_chunk().map(|chunk| {
                chunk
                    .as_chunks::<16>()
                    .0
                    .iter()
                    .map(|key| set.get(key).copied().unwrap_or(0))
                    .collect::<Vec<u32>>()
            })
        });
        let from_counts = |file: &mut CountFile| {
            file.next_chunk().map(|chunk| {
                chunk
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|count| u32::from_le_bytes(*count))
                    .collect::<Vec<u32>>()
            })
        };
        let chunk = match from_keys {
            Some(Ok(counts)) if !counts.is_empty() => return Some(Ok(counts)),
            Some(Err(error)) => Err(error),
            _ => {
                self.keys = None;
                match self.counts.as_mut().map(from_counts) {
                    Some(Ok(counts)) if !counts.is_empty() => return Some(Ok(counts)),
                    Some(Err(error)) => Err(error),
                    _ => Ok(()),
                }
            }
        };
        self.keys = None;
        self.counts = None;
        chunk.err().map(Err)
    }
}
