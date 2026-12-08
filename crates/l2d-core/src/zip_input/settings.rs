//! What the analyst sets for reading an archive (`ZipInputSettings`, with its default)
//! and the free-disk check a caller asks to be taken at the freeze (`FreezeDiskCheck`).

use super::DEFAULT_MAX_RECORD_BYTES;

// Named by intra-doc links only.
#[cfg(doc)]
use super::{DEFAULT_ENTRIES_AT_ONCE, MAX_ENTRIES_AT_ONCE, MAX_RECORD_BYTES, ZipInput};

/// What the analyst may set for reading an archive.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ZipInputSettings {
    /// `--entry`: glob patterns over the entry path (`*` and `?` also match `/`,
    /// `[...]` is a character class; case-sensitive). An entry is read when it matches
    /// one of them; without patterns every entry is tried.
    pub entries: Vec<String>,
    /// `--max-record-bytes`: a line longer than this is skipped and reported. 1 to
    /// [`MAX_RECORD_BYTES`].
    pub max_record_bytes: u64,
    /// `--entries-at-once`: how many entries are read at the same time, 1 to
    /// [`MAX_ENTRIES_AT_ONCE`]; 1 reads one entry after the other on the calling
    /// thread. `None` takes [`DEFAULT_ENTRIES_AT_ONCE`] when their readers take at most
    /// an eighth of what the memory limit leaves, and 1 otherwise. Never more than
    /// the entries that will be opened. The rows, counts and summary do not depend on
    /// it ([`ZipInput::entries_at_once`]).
    pub entries_at_once: Option<usize>,
}

impl Default for ZipInputSettings {
    fn default() -> Self {
        Self {
            entries: Vec::new(),
            max_record_bytes: DEFAULT_MAX_RECORD_BYTES,
            entries_at_once: None,
        }
    }
}

/// The free-disk check taken when the set of distinct texts is frozen and the read
/// goes on on disk ([`ZipInput::check_disk_at_freeze`]).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct FreezeDiskCheck {
    /// What the run needs on the same disk beside deduplication on disk, each named
    /// (the result parts of `baseline score`).
    pub beside: Vec<(String, u64)>,
    /// The free space to compare with in place of the operating system's figure.
    pub free_bytes: Option<u64>,
}
