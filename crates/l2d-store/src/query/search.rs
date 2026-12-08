//! The searches of a store by text, label and source: what a search holds of the
//! budget, a search in one read transaction, the logs a filter names counted and read
//! back, and how a search finds its logs.

use l2d_core::polars::prelude::DataFrame;
use l2d_core::{L2dError, MemoryBudget, MemorySettings};

use crate::{IDLE_BYTES, Store, StoreError, VectorOrigin, failed};

use super::{
    Compiled, Explain, Filter, INDEX_TEXT_FACTOR, Matching, PHRASE_BYTE_BYTES, READ_FIXED_BYTES,
    RowsBuilder, SEARCH_FIXED_BYTES, Share, TEXT_READ_FACTOR, row_bytes, row_columns,
};

// Named by intra-doc links only.
#[cfg(doc)]
use super::stored_schema;

impl Store {
    pub(crate) fn failure(&self, error: rusqlite::Error) -> StoreError {
        failed("searching the store", self.path(), error)
    }

    /// What a search with `compiled` holds of the budget (see the module description).
    pub(crate) fn share(&self, compiled: &Compiled) -> Result<Share, StoreError> {
        let mut bytes = SEARCH_FIXED_BYTES;
        let mut parts = format!("{SEARCH_FIXED_BYTES} bytes for the database itself");
        let retained = self.retained_bytes().saturating_sub(IDLE_BYTES);
        if retained > 0 {
            bytes += retained;
            parts.push_str(&format!(
                ", {retained} bytes that the open store still keeps of a long text it indexed \
                 (it could not be opened again after that add)"
            ));
        }
        let mut longest = 0;
        if compiled.reads_text() && !compiled.nothing {
            longest = self.longest_text_bytes()?;
            let copies: u64 = compiled
                .folded
                .iter()
                .map(|phrase| phrase.len() as u64)
                .sum();
            let reading = TEXT_READ_FACTOR * longest + copies;
            bytes += reading;
            parts.push_str(&format!(
                ", {reading} bytes for reading the stored texts one at a time to compare them \
                 ({TEXT_READ_FACTOR} for each of the {longest} bytes of the longest stored \
                 text, and {copies} for the lower-case copies of the phrases)"
            ));
            if !compiled.pieces.is_empty() {
                let piece_bytes: u64 = compiled.pieces.iter().map(|piece| piece.len() as u64).sum();
                let characters: u64 = compiled
                    .pieces
                    .iter()
                    .map(|piece| piece.chars().count() as u64)
                    .sum();
                let index =
                    PHRASE_BYTE_BYTES * piece_bytes + INDEX_TEXT_FACTOR * characters * longest;
                bytes += index;
                parts.push_str(&format!(
                    ", {index} bytes for the text index, which is given {} pieces of the \
                     phrases, {characters} characters in {piece_bytes} bytes \
                     ({PHRASE_BYTE_BYTES} for each byte, and {INDEX_TEXT_FACTOR} for each \
                     character and each of the {longest} bytes of the longest stored text)",
                    compiled.pieces.len()
                ));
            }
        }
        Ok(Share {
            bytes,
            parts,
            longest_text_bytes: longest,
        })
    }

    /// Runs a search: in one read transaction, after checking that the file is still
    /// this store's ([`Store::require_same_file`]), with the search's share and
    /// `more` bytes (described by `more_parts`) held of the budget on top of what the
    /// caller holds. Refused, before a row is read, when that is not left. Whatever the
    /// outcome, SQLite's page cache and the budget are given back afterwards. `run`
    /// gets the budget and the bytes held.
    pub(crate) fn search<T>(
        &self,
        compiled: &Compiled,
        more: u64,
        more_parts: &str,
        budget: &mut MemoryBudget,
        run: impl FnOnce(&mut MemoryBudget, u64) -> Result<T, StoreError>,
    ) -> Result<T, StoreError> {
        let left = budget.left_bytes();
        // What the caller holds already (its frames) stays counted during the search.
        let held = budget.usable_bytes() - left;
        let result = (|| {
            let transaction = self
                .connection
                .unchecked_transaction()
                .map_err(|error| self.failure(error))?;
            self.require_same_file(&transaction)?;
            let share = self.share(compiled)?;
            let own = share.bytes.saturating_add(more);
            if left < own {
                return Err(StoreError::Memory(L2dError::Refused {
                    reason: format!(
                        "searching the store {} needs {own} bytes before it reads a row: \
                         {}{more_parts}; but {left} bytes are left of the memory limit of {} \
                         bytes; nothing was read",
                        self.name(),
                        share.parts,
                        budget.limit_bytes()
                    ),
                }));
            }
            budget.hold(held + own);
            // The transaction ends when this returns: the rows counted are the rows read.
            run(budget, own)
        })();
        let _ = self.connection.execute_batch("PRAGMA shrink_memory");
        budget.hold(held);
        result
    }

    /// Counts the logs `compiled` names, up to `limit`, and adds up what reading them
    /// back takes.
    pub(crate) fn measure(
        &self,
        compiled: &Compiled,
        limit: usize,
    ) -> Result<Matching, StoreError> {
        let mut matching = Matching {
            rows: 0,
            read_bytes: READ_FIXED_BYTES,
        };
        if compiled.nothing || limit == 0 {
            return Ok(matching);
        }
        let vector = 4 * u64::from(self.identity().dimension) + 8;
        let mut columns = String::from(
            "octet_length(logs.text), octet_length(logs.source), \
             ifnull(octet_length(logs.group_key), 0)",
        );
        if compiled.reads_text() {
            columns.push_str(", logs.text");
        }
        let fail = |error| self.failure(error);
        let mut statement = self
            .connection
            .prepare(&compiled.sql(&columns))
            .map_err(fail)?;
        let mut rows = statement
            .query(compiled.parameters().as_slice())
            .map_err(fail)?;
        let mut longest = 0u64;
        while let Some(row) = rows.next().map_err(fail)? {
            if !compiled.accepts(row, 0, 3).map_err(fail)? {
                continue;
            }
            let text: u64 = row.get(0).map_err(fail)?;
            let source: u64 = row.get(1).map_err(fail)?;
            let group: u64 = row.get(2).map_err(fail)?;
            longest = longest.max(text);
            matching.read_bytes += row_bytes(text, source, group, vector);
            matching.rows += 1;
            if matching.rows == limit as u64 {
                break;
            }
        }
        // SQLite's copy of the text of the row that is being read back.
        matching.read_bytes += TEXT_READ_FACTOR * longest;
        Ok(matching)
    }

    /// Reads the first `rows` logs `compiled` names into a stored rows frame.
    fn load(&self, compiled: &Compiled, rows: u64) -> Result<DataFrame, StoreError> {
        let dimension = usize::from(self.identity().dimension);
        let mut builder = RowsBuilder::new(rows as usize, dimension, true);
        if rows > 0 {
            let fail = |error| self.failure(error);
            let columns = format!(
                "octet_length(logs.text), {}, logs.vector",
                row_columns(self.format())
            );
            let mut statement = self
                .connection
                .prepare(&compiled.sql(&columns))
                .map_err(fail)?;
            let mut cursor = statement
                .query(compiled.parameters().as_slice())
                .map_err(fail)?;
            let mut read = 0u64;
            while read < rows
                && let Some(row) = cursor.next().map_err(fail)?
            {
                if compiled.accepts(row, 0, 2).map_err(fail)? {
                    builder.push(row, 1).map_err(fail)?;
                    read += 1;
                }
            }
            if read != rows {
                return Err(failed(
                    "searching the store",
                    self.path(),
                    format!(
                        "{rows} logs matched when they were counted, {read} when they were read"
                    ),
                ));
            }
        }
        DataFrame::new(builder.finish())
            .map_err(|error| failed("searching the store", self.path(), error))
    }

    /// Counts, asks the budget, reads: the common part of the text search and the
    /// export.
    fn read_back(
        &self,
        filter: &Filter,
        limit: usize,
        budget: &mut MemoryBudget,
    ) -> Result<DataFrame, StoreError> {
        let compiled = Compiled::new(filter)?;
        self.search(&compiled, 0, "", budget, |budget, _| {
            let matching = self.measure(&compiled, limit)?;
            budget
                .require_whole(
                    matching.read_bytes,
                    &format!(
                        "reading the {} matching logs of the store {} back",
                        matching.rows,
                        self.name()
                    ),
                )
                .map_err(StoreError::Memory)?;
            self.load(&compiled, matching.rows)
        })
    }

    /// [`Store::text_search_with`] under a budget observed now with the default
    /// settings, in which nothing is held: for callers that hold nothing that matters.
    pub fn text_search(&self, filter: &Filter, limit: usize) -> Result<DataFrame, StoreError> {
        let mut budget =
            MemoryBudget::observe(&MemorySettings::default()).map_err(StoreError::Memory)?;
        self.text_search_with(filter, limit, &mut budget)
    }

    /// The first `limit` logs that `filter` names, in the order they were stored, as a
    /// stored rows frame ([`stored_schema`]): requirement 5.2, and 5.5 for the label and
    /// the source. See the module description for what a filter means, who decides a
    /// match, how phrases are kept from being read as syntax, and for the memory.
    ///
    /// - An empty phrase is [`StoreError::InvalidQuery`].
    /// - When the search's own share ([`Explain::held_bytes`]) is not left of the
    ///   budget, or the matching rows do not fit, the search is refused
    ///   ([`StoreError::Memory`]) before a row is read back, with the memory needed and
    ///   the limit. A smaller `limit` or a narrower filter needs less for the rows.
    /// - When the file no longer describes this open store, [`StoreError::Failed`],
    ///   naming what it was opened as and what the file says now.
    ///
    /// Nothing in the store is changed. The budget holds afterwards what it held
    /// before.
    ///
    /// The rows carry their vectors, as every stored rows frame does, and no origin is
    /// asked here: a search by phrase compares no vector. A caller that goes on to
    /// compare the vectors of these rows with others calls [`Store::require_origin`]
    /// first, or reads them with [`Store::vectors_with`], which does.
    pub fn text_search_with(
        &self,
        filter: &Filter,
        limit: usize,
        budget: &mut MemoryBudget,
    ) -> Result<DataFrame, StoreError> {
        self.read_back(filter, limit, budget)
    }

    /// [`Store::vectors_with`] under a budget observed now with the default settings,
    /// in which nothing is held.
    pub fn vectors(
        &self,
        origin: VectorOrigin<'_>,
        filter: &Filter,
    ) -> Result<DataFrame, StoreError> {
        let mut budget =
            MemoryBudget::observe(&MemorySettings::default()).map_err(StoreError::Memory)?;
        self.vectors_with(origin, filter, &mut budget)
    }

    /// Every log that `filter` names with its vector, in the order they were stored, as
    /// a stored rows frame: the export for the assessment of a vector set and for the
    /// shift test. The vectors come back bit for bit as they were added.
    ///
    /// The vectors leave the store here to be compared outside it, so the caller says
    /// which vectors it expects, as for a search by vector: `origin` is the encoder
    /// identity and the runtime release of the vectors it will compare these with (or
    /// [`VectorOrigin::without_release`]). Another identity than the store's is
    /// [`StoreError::IdentityMismatch`], another release
    /// [`StoreError::ReleaseMismatch`], both before anything is read.
    ///
    /// The whole result is in memory at once, so it is counted first and refused with
    /// the estimate and the limit when it does not fit (requirement 12.5); otherwise
    /// as [`Store::text_search_with`] without a limit.
    pub fn vectors_with(
        &self,
        origin: VectorOrigin<'_>,
        filter: &Filter,
        budget: &mut MemoryBudget,
    ) -> Result<DataFrame, StoreError> {
        self.require_origin(origin)?;
        self.read_back(filter, usize::MAX, budget)
    }

    /// How many logs `filter` names, up to `limit`, and what reading them back would
    /// ask of the budget, without reading them back. Errors as
    /// [`Store::text_search_with`], except that the rows themselves need not fit.
    pub fn matching_with(
        &self,
        filter: &Filter,
        limit: usize,
        budget: &mut MemoryBudget,
    ) -> Result<Matching, StoreError> {
        let compiled = Compiled::new(filter)?;
        self.search(&compiled, 0, "", budget, |_, _| {
            self.measure(&compiled, limit)
        })
    }

    /// How a search with `filter` finds its logs: the pieces of the phrases that the
    /// text index is given, the phrases that are answered by a scan, what the search
    /// holds of the budget, and SQLite's description of how it reads the rows (which
    /// names the SQL index of a label or source restriction).
    pub fn explain(&self, filter: &Filter) -> Result<Explain, StoreError> {
        self.require_same_file(&self.connection)?;
        let compiled = Compiled::new(filter)?;
        let share = self.share(&compiled)?;
        let fail = |error| self.failure(error);
        let sql = format!(
            "EXPLAIN QUERY PLAN {}",
            compiled.sql("logs.seq, logs.vector")
        );
        let mut statement = self.connection.prepare(&sql).map_err(fail)?;
        let steps = statement
            .query_map(compiled.parameters().as_slice(), |row| row.get(3))
            .map_err(fail)?
            .collect::<rusqlite::Result<Vec<String>>>()
            .map_err(fail)?;
        drop(statement);
        Ok(Explain {
            text_index: compiled.match_query.is_some(),
            index_pieces: compiled.pieces,
            scanned_phrases: compiled
                .scanned
                .iter()
                .map(|phrase| phrase.to_string())
                .collect(),
            longest_text_bytes: share.longest_text_bytes,
            held_bytes: share.bytes,
            steps,
        })
    }
}
