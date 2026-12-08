//! The search by vector on a store: the read generation, the check of a store for
//! original-record vector evidence, the nearest stored logs of each query vector, the
//! pass over the stored vectors in batches, and the hits read back as rows.

use std::collections::BinaryHeap;

use l2d_core::polars::prelude::{Column, DataFrame};
use l2d_core::{BatchPlan, MemoryBudget, MemorySettings};

use crate::query::{
    Compiled, DISTANCE, QUERY, READ_FIXED_BYTES, RowsBuilder, TEXT_READ_FACTOR, decode, row_bytes,
    row_columns,
};
use crate::{Filter, Store, StoreError, VectorOrigin, failed};

use super::{HIT_BYTES, NEAREST_ROW_BYTES, Near, Nearest, rank};

impl Store {
    /// A connection-local generation for a multi-search read. Compare before and
    /// after the operation on THIS Store; any other connection's committed write
    /// invalidates it, including label/vector changes and changes later reverted.
    /// Local writes require `&mut Store` and cannot overlap a shared borrow.
    /// This is a consistency guard, not a persisted dataset identity.
    pub fn read_generation(&self) -> Result<u64, StoreError> {
        self.require_same_file(&self.connection)?;
        self.connection
            .query_row("PRAGMA data_version", [], |r| r.get(0))
            .map_err(|e| self.failure(e))
    }

    /// Validate a store for original-record vector evidence without changing the
    /// general squared-L2 search contract (which permits zero vectors). Streams
    /// one vector at a time under the search budget; never loads the corpus.
    /// Legacy unknown flags, partial/empty records and zero vectors are unsupported.
    pub fn require_original_vectors_with(
        &self,
        origin: VectorOrigin<'_>,
        budget: &mut MemoryBudget,
    ) -> Result<BatchPlan, StoreError> {
        self.require_origin(origin)?;
        let unsupported = |detail: String| StoreError::InvalidQuery { detail };
        if self.format < 2 {
            return Err(unsupported(
                "unsupported original-record profile: legacy store has unknown record flags".into(),
            ));
        }
        let filter = Filter::default();
        let compiled = Compiled::new(&filter)?;
        let bytes = 8 * u64::from(self.identity().dimension) + 4096;
        self.search(&compiled, bytes, ", original-vector validation scratch", budget, |budget, _| {
            let count = self.len()?;
            let diagnostics = count.saturating_mul(256);
            budget.require_whole(diagnostics, "original-vector validation batch diagnostics").map_err(StoreError::Memory)?;
            budget.hold(budget.held_bytes().saturating_add(diagnostics));
            let mut plan = budget.plan(count, 1).map_err(StoreError::Memory)?;
            let mut next = 0;
            let mut statement = self.connection.prepare(
                "SELECT vector,truncated,text_longer_than_input,empty FROM logs ORDER BY seq"
            ).map_err(|e| self.failure(e))?;
            let mut rows = statement.query([]).map_err(|e| self.failure(e))?;
            let mut values = Vec::with_capacity(usize::from(self.identity().dimension));
            let mut done = 0;
            while let Some(row) = rows.next().map_err(|e| self.failure(e))? {
                if done == next {
                    next += budget.next_batch_rows(&mut plan, done).map_err(StoreError::Memory)?;
                }
                for column in 1..=3 {
                    if row.get::<_, Option<bool>>(column).map_err(|e| self.failure(e))? != Some(false) {
                        return Err(unsupported(format!("unsupported original-record profile at stored row {done}: partial, empty or unknown record flags")));
                    }
                }
                let blob = row.get_ref(0).map_err(|e| self.failure(e))?.as_blob().map_err(|e| self.failure(e.into()))?;
                values.clear();
                decode(blob, usize::from(self.identity().dimension), &mut values).map_err(|e| self.failure(e))?;
                if values.iter().all(|&x| x == 0.) || values.iter().any(|x| !x.is_finite()) {
                    return Err(unsupported(format!("unsupported zero/nonfinite vector at stored row {done}")));
                }
                done += 1;
            }
            Ok(plan)
        })
    }

    /// [`Store::nearest_with`] under a budget observed now with the default settings,
    /// in which nothing is held: for callers that hold nothing that matters.
    pub fn nearest(
        &self,
        queries: &[f32],
        origin: VectorOrigin<'_>,
        k: usize,
        filter: &Filter,
    ) -> Result<Nearest, StoreError> {
        let mut budget =
            MemoryBudget::observe(&MemorySettings::default()).map_err(StoreError::Memory)?;
        self.nearest_with(queries, origin, k, filter, &mut budget)
    }

    /// For each query vector, the `k` stored logs nearest to it by squared L2 distance
    /// among the logs that `filter` names (see the module description for the
    /// distance, the order among equal distances, and the memory).
    ///
    /// `queries` holds the query vectors one after the other, each of the store's
    /// dimension, of `origin`: the encoder that produced them and, if they were made by
    /// the AMD runtime, its release ([`VectorOrigin::made_under`]; otherwise
    /// [`VectorOrigin::without_release`]).
    ///
    /// - Another identity than the store's is [`StoreError::IdentityMismatch`], naming
    ///   both (requirement 5.6); it is checked before anything else.
    /// - Another runtime release than the store's is [`StoreError::ReleaseMismatch`],
    ///   naming both: vectors of different releases are not compared.
    /// - `queries` that is not whole vectors, or holds a value that is not finite, and
    ///   a filter that cannot be searched for, are [`StoreError::InvalidQuery`].
    /// - Fewer logs than `k` pass the filter: all of them are returned.
    /// - No query, `k` = 0, or a phrase no stored text can hold: no hits. Nothing is
    ///   read and nothing is asked of the budget, so this is never refused;
    ///   `candidates` is 0 and there is no plan.
    /// - When the budget does not have the search's own share, the smallest batch or
    ///   the hits, the search is refused ([`StoreError::Memory`]) with the memory
    ///   needed and the limit.
    /// - When the file no longer describes this open store, [`StoreError::Failed`],
    ///   naming what it was opened as and what the file says now.
    ///
    /// The hits do not depend on the batch size. Nothing in the store is changed, and
    /// the budget holds afterwards what it held before.
    pub fn nearest_with(
        &self,
        queries: &[f32],
        origin: VectorOrigin<'_>,
        k: usize,
        filter: &Filter,
        budget: &mut MemoryBudget,
    ) -> Result<Nearest, StoreError> {
        self.require_origin(origin)?;
        let dimension = usize::from(self.identity().dimension);
        if !queries.len().is_multiple_of(dimension) {
            return Err(StoreError::InvalidQuery {
                detail: format!(
                    "{} values were given as query vectors; the store's encoder has the \
                     dimension {dimension}, so that is {} whole vectors and {} values more",
                    queries.len(),
                    queries.len() / dimension,
                    queries.len() % dimension
                ),
            });
        }
        if let Some(at) = queries.iter().position(|value| !value.is_finite()) {
            return Err(StoreError::InvalidQuery {
                detail: format!(
                    "query {}: value {} of the vector is {}, not a finite number",
                    at / dimension + 1,
                    at % dimension + 1,
                    queries[at]
                ),
            });
        }
        let compiled = Compiled::new(filter)?;
        let count = queries.len() / dimension;
        let nothing = |plan: Option<BatchPlan>, held_bytes: u64| -> Result<Nearest, StoreError> {
            Ok(Nearest {
                hits: hits_frame(
                    Vec::new(),
                    Vec::new(),
                    RowsBuilder::new(0, dimension, false),
                )
                .map_err(|error| failed("searching the store", self.path(), error))?,
                queries: count as u64,
                candidates: 0,
                held_bytes,
                hits_bytes: 0,
                plan,
            })
        };
        if count == 0 || k == 0 || compiled.nothing {
            return nothing(None, 0);
        }

        let vector_bytes = 4 * dimension as u64;
        let row = vector_bytes + NEAREST_ROW_BYTES;
        // At most `k` hits are kept per query, and no more than the store holds.
        let stored = self.len()?;
        let keep = k.min(usize::try_from(stored).unwrap_or(usize::MAX));
        if keep == 0 {
            return nothing(None, 0);
        }
        let best_bytes = (count as u64)
            .saturating_mul((keep as u64 + 1).saturating_mul(HIT_BYTES) + 32)
            .saturating_add(vector_bytes);
        let more_parts = format!(
            ", and {best_bytes} bytes for the {keep} best hits of each of the {count} queries"
        );
        self.search(&compiled, best_bytes, &more_parts, budget, |budget, own| {
            let mut plan = budget.plan(stored, row).map_err(StoreError::Memory)?;
            let scan = self.scan(&compiled, queries, keep, stored, &mut plan, budget)?;
            let (hits, hits_bytes) = self.hits(&scan.best, budget)?;
            Ok(Nearest {
                hits,
                queries: count as u64,
                candidates: scan.candidates,
                held_bytes: own,
                hits_bytes,
                plan: Some(plan),
            })
        })
    }

    /// Reads the stored vectors that `compiled` names in batches and ranks them against
    /// every query.
    fn scan(
        &self,
        compiled: &Compiled,
        queries: &[f32],
        keep: usize,
        stored: u64,
        plan: &mut BatchPlan,
        budget: &mut MemoryBudget,
    ) -> Result<Scan, StoreError> {
        let dimension = usize::from(self.identity().dimension);
        // The largest batch of the plan, or the whole store when that is less.
        let capacity = usize::try_from(plan.batch_rows.min(stored).max(1)).unwrap_or(usize::MAX);
        let mut vectors: Vec<f32> = Vec::with_capacity(capacity * dimension);
        let mut seqs: Vec<i64> = Vec::with_capacity(capacity);
        let mut difference = vec![0.0f32; dimension];
        let mut best: Vec<BinaryHeap<Near>> = (0..queries.len() / dimension)
            .map(|_| BinaryHeap::with_capacity(keep + 1))
            .collect();

        let fail = |error| self.failure(error);
        let columns = if compiled.reads_text() {
            "logs.seq, logs.vector, octet_length(logs.text), logs.text"
        } else {
            "logs.seq, logs.vector"
        };
        let mut statement = self
            .connection
            .prepare(&compiled.sql(columns))
            .map_err(fail)?;
        let mut rows = statement
            .query(compiled.parameters().as_slice())
            .map_err(fail)?;
        let mut candidates = 0u64;
        let mut exhausted = false;
        while !exhausted {
            let batch = budget
                .next_batch_rows(plan, candidates)
                .map_err(StoreError::Memory)?
                .min(capacity as u64) as usize;
            vectors.clear();
            seqs.clear();
            while seqs.len() < batch {
                let Some(row) = rows.next().map_err(fail)? else {
                    exhausted = true;
                    break;
                };
                if !compiled.accepts(row, 2, 3).map_err(fail)? {
                    continue;
                }
                let blob = row
                    .get_ref(1)
                    .and_then(|value| value.as_blob().map_err(rusqlite::Error::from))
                    .map_err(fail)?;
                decode(blob, dimension, &mut vectors).map_err(fail)?;
                seqs.push(row.get(0).map_err(fail)?);
            }
            rank(
                &vectors,
                &seqs,
                queries,
                dimension,
                keep,
                &mut best,
                &mut difference,
            );
            candidates += seqs.len() as u64;
        }
        Ok(Scan {
            best: best.into_iter().map(BinaryHeap::into_sorted_vec).collect(),
            candidates,
        })
    }

    /// Reads the hits back as rows, after asking the budget for them.
    fn hits(
        &self,
        best: &[Vec<Near>],
        budget: &MemoryBudget,
    ) -> Result<(DataFrame, u64), StoreError> {
        let fail = |error| self.failure(error);
        let total: usize = best.iter().map(Vec::len).sum();
        let mut sizes = self
            .connection
            .prepare(
                "SELECT octet_length(text), octet_length(source), \
                 ifnull(octet_length(group_key), 0) FROM logs WHERE seq = ?1",
            )
            .map_err(fail)?;
        let mut bytes = 0u64;
        let mut longest = 0u64;
        for near in best.iter().flatten() {
            let (text, source, group): (u64, u64, u64) = sizes
                .query_row([near.seq], |row| {
                    Ok((row.get(0)?, row.get(1)?, row.get(2)?))
                })
                .map_err(fail)?;
            // The number of the query and the distance, beside the row.
            bytes += row_bytes(text, source, group, 16);
            longest = longest.max(text);
        }
        bytes += READ_FIXED_BYTES + TEXT_READ_FACTOR * longest;
        budget
            .require_whole(
                bytes,
                &format!(
                    "reading the {total} nearest logs found in the store {} back",
                    self.name()
                ),
            )
            .map_err(StoreError::Memory)?;

        let mut builder = RowsBuilder::new(total, usize::from(self.identity().dimension), false);
        let mut query_numbers: Vec<u32> = Vec::with_capacity(total);
        let mut distances: Vec<f32> = Vec::with_capacity(total);
        let mut fetch = self
            .connection
            .prepare(&format!(
                "SELECT {} FROM logs WHERE seq = ?1",
                row_columns(self.format())
            ))
            .map_err(fail)?;
        for (query, hits) in best.iter().enumerate() {
            for near in hits {
                fetch
                    .query_row([near.seq], |row| builder.push(row, 0))
                    .map_err(fail)?;
                query_numbers.push(query as u32);
                distances.push(near.distance);
            }
        }
        let frame = hits_frame(query_numbers, distances, builder)
            .map_err(|error| failed("searching the store", self.path(), error))?;
        Ok((frame, bytes))
    }
}

/// What a pass over the stored vectors found.
struct Scan {
    /// The best hits of each query, nearest first.
    best: Vec<Vec<Near>>,
    candidates: u64,
}

fn hits_frame(
    queries: Vec<u32>,
    distances: Vec<f32>,
    rows: RowsBuilder,
) -> l2d_core::polars::prelude::PolarsResult<DataFrame> {
    let mut columns = vec![
        Column::new(QUERY.into(), queries),
        Column::new(DISTANCE.into(), distances),
    ];
    columns.extend(rows.finish());
    DataFrame::new(columns)
}
