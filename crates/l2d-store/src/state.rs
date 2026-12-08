//! What an open store is and keeps: its name, file, encoder identity, runtime release,
//! format and creation; the memory it keeps between adds and giving it back; the check
//! that the file still describes it; its stored logs; and the checks of an identity and
//! an origin against it.

use std::path::Path;

use l2d_core::EncoderIdentity;
use rusqlite::Connection;

use crate::error::{describe, describe_release};
use crate::{
    IDLE_BYTES, RELEASE_TEXT_BYTES, RETAINED_TEXT_FACTOR, Store, StoreError, VectorOrigin, failed,
    sqlite,
};

// Named by intra-doc links only.
#[cfg(doc)]
use crate::{OLDEST_SCHEMA_VERSION, SCHEMA_VERSION, query, vector};

impl Store {
    /// The name the store was created or opened with.
    pub fn name(&self) -> &str {
        &self.name
    }

    /// The database file.
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// The one encoder identity of the store's vectors.
    pub fn identity(&self) -> &EncoderIdentity {
        &self.meta.identity
    }

    /// The release of the AMD runtime the store's vectors were made under; none for a
    /// store of vectors that were not made by it through this tool, and for a store
    /// written before the release was recorded (format 1).
    pub fn runtime_release(&self) -> Option<&str> {
        self.meta.runtime_release.as_deref()
    }

    /// The format of the store's file: [`SCHEMA_VERSION`] for a store this version
    /// created, [`OLDEST_SCHEMA_VERSION`] for one written before the runtime release
    /// and the flags `text_longer_than_input` and `empty` were recorded.
    pub fn format(&self) -> u32 {
        self.format
    }

    /// When the store was created: UTC, `YYYY-MM-DDTHH:MM:SSZ`.
    pub fn created_at(&self) -> &str {
        &self.meta.created_at
    }

    /// The version of the tool that created the store.
    pub fn tool_version(&self) -> &str {
        &self.meta.tool_version
    }

    /// The most of SQLite's memory this open store keeps now, between adds: what a
    /// caller that keeps a store open counts against its memory limit.
    ///
    /// It is [`IDLE_BYTES`] at most, because every add ends by giving back what it took:
    /// the page cache always, and the table of the text index, by opening the
    /// connection again, when the add indexed a text longer than
    /// [`RELEASE_TEXT_BYTES`]. Only if that reopening failed (the add itself is not
    /// undone by it) is the figure larger, by [`RETAINED_TEXT_FACTOR`] bytes for each
    /// byte of the longest text; later adds then count that text in their own share and
    /// try again to give it back. The reopening also counts as failed when the file
    /// opens but no longer names this store's encoder and creation: the store then
    /// keeps its connection (every operation checks the file itself, see
    /// [`Store::add_with`]).
    ///
    /// Searching and reading rows back ([`query`], [`vector`]) end by releasing the
    /// page cache as well, so the figure holds after them too; a search counts what is
    /// retained above [`IDLE_BYTES`] in its own share.
    pub fn retained_bytes(&self) -> u64 {
        if self.indexed_text_bytes <= RELEASE_TEXT_BYTES {
            IDLE_BYTES
        } else {
            IDLE_BYTES + RETAINED_TEXT_FACTOR * self.indexed_text_bytes
        }
    }

    /// Gives back what an add took of SQLite's memory (see [`Store::retained_bytes`]).
    /// Failures are not reported: the outcome of the add stands, and what could not be
    /// given back stays counted.
    ///
    /// The file is read again when it is opened again, and it has to describe this
    /// store still: the same encoder identity, creation time and tool version. If it
    /// does not (another program wrote to it), the new connection is dropped and the
    /// old one is kept as after a reopening that failed. Nothing is remembered about
    /// it: every operation that stores or reads rows reads the file's description
    /// itself, in its own transaction ([`Store::require_same_file`]).
    pub(super) fn release(&mut self) {
        if self.indexed_text_bytes > RELEASE_TEXT_BYTES
            && let Ok((connection, meta, format)) = sqlite::open(&self.path)
            && meta == self.meta
            && format == self.format
        {
            // The old connection is closed when it is dropped by the assignment.
            self.connection = connection;
            self.indexed_text_bytes = 0;
            return;
        }
        let _ = self.connection.execute_batch("PRAGMA shrink_memory");
    }

    /// [`StoreError::Failed`], naming both, unless the file still describes this open
    /// store: the encoder identity, the creation time and the tool version of its
    /// `meta` row, read through `connection` (inside the transaction of the operation
    /// that asks, so that what is checked is what is then written to or read).
    ///
    /// Another program can write to the file while the store is open. Without this
    /// check an add would store vectors under an identity the file no longer has, and a
    /// search would compare vectors with those of another encoder.
    pub(crate) fn require_same_file(&self, connection: &Connection) -> Result<(), StoreError> {
        let found = sqlite::read_meta(connection)
            .map_err(|error| failed("reading the description of the store", &self.path, error))?;
        if found == self.meta {
            return Ok(());
        }
        let say = |meta: &sqlite::Meta| {
            format!(
                "the encoder {} with {}, created at {} by version {} of the tool",
                describe(&meta.identity),
                describe_release(&meta.runtime_release),
                meta.created_at,
                meta.tool_version
            )
        };
        Err(failed(
            "using the open store",
            &self.path,
            format!(
                "the file changed under it: it was opened as a store of {}, and now says {}; \
                 nothing was stored or read through this open store; open it again",
                say(&self.meta),
                say(&found)
            ),
        ))
    }

    /// The bytes of the longest stored text; 0 for an empty store.
    ///
    /// The file keeps an index over the lengths of the texts (`logs_text_bytes`), so
    /// this is one look-up. A store written before that index existed answers by
    /// reading the length of every row, until its next add creates the index.
    pub fn longest_text_bytes(&self) -> Result<u64, StoreError> {
        self.connection
            .query_row(sqlite::LONGEST_TEXT_SQL, [], |row| row.get(0))
            .map_err(|error| failed("reading the longest text of", &self.path, error))
    }

    /// The number of stored logs.
    pub fn len(&self) -> Result<u64, StoreError> {
        self.connection
            .query_row("SELECT count(*) FROM logs", [], |row| row.get(0))
            .map_err(|error| failed("counting the logs of", &self.path, error))
    }

    /// Whether the store holds no log.
    pub fn is_empty(&self) -> Result<bool, StoreError> {
        self.len().map(|logs| logs == 0)
    }

    /// [`StoreError::IdentityMismatch`], naming both, unless `given` is the identity of
    /// the store's encoder: name, revision and dimension.
    pub fn require_identity(&self, given: &EncoderIdentity) -> Result<(), StoreError> {
        if *given == self.meta.identity {
            Ok(())
        } else {
            Err(StoreError::IdentityMismatch {
                store: self.meta.identity.clone(),
                given: given.clone(),
            })
        }
    }

    /// Unless vectors of `origin` belong in this store: [`StoreError::IdentityMismatch`]
    /// for another encoder identity (checked first), [`StoreError::ReleaseMismatch`] for
    /// another release of the AMD runtime, or when only one of the two has a release.
    /// Both sides are named, and a store of format 1 says that it was written before
    /// releases were recorded. Every add, every fill, every search by vector and every
    /// export of vectors starts with this; a caller that encodes for a store asks it
    /// before it encodes.
    pub fn require_origin(&self, origin: VectorOrigin<'_>) -> Result<(), StoreError> {
        self.require_identity(origin.identity)?;
        if origin.runtime_release == self.runtime_release() {
            Ok(())
        } else {
            Err(StoreError::ReleaseMismatch {
                store: self.meta.runtime_release.clone(),
                given: origin.runtime_release.map(str::to_string),
                store_format: self.format,
            })
        }
    }
}
