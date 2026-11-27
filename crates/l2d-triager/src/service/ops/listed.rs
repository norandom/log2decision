//! A selection whose producer names its records itself.

use std::sync::Arc;

use l2d_core::L2dError;
use serde_json::{Map, Value};

use super::super::membership::State;
use super::super::state::{Population, Producer, Set};
use super::super::wire::{self, Fault};
use super::{ARTIFACT_FIXED_BYTES, Cost, Sealed, Sink, TALLY_BYTES, Worker, registry, seal};
use crate::scope::RowBlock;

/// A selection whose producer names its records itself: a pattern of a refinement,
/// the neighbours of an exemplar, the decisions of a saved policy report or the
/// judgments collected for a run.
pub(crate) struct Listed<'a> {
    pub scope: &'a Population,
    pub producer: Producer,
    /// Whether a value is kept beside every named record, as a score is.
    pub with_values: bool,
    /// Why a member of the scope the producer does not name is not evaluated.
    pub reason: &'static str,
    pub extra: Map<String, Value>,
    /// What the caller holds beside `worker.base` while the records are fed: the
    /// loaded artifact they come from.
    pub held: u64,
    pub cost: Cost,
}

/// The handle of the selection `producer` makes in `scope`, and the set when it was
/// made before: the same producer revision over the same population is the same set.
pub(crate) fn known_selection(
    worker: &Worker<'_>,
    scope: &Population,
    producer: &Producer,
) -> (String, Option<Arc<Set>>) {
    let handle = wire::handle(
        "set",
        &worker.shared.config.project,
        &[
            &scope.snapshot().handle,
            scope.handle(),
            &producer.describe().to_string(),
        ],
    );
    let known = registry(worker.shared).set(&handle);
    (handle, known)
}

/// Takes one named record of a listed selection: its position, the code of its state
/// and the value kept beside it.
pub(crate) type Put<'a> = &'a mut dyn FnMut(u64, u8, f32) -> Result<(), L2dError>;

/// What [`select_listed`] holds beside its tables and the caller's share: the run of
/// rows the named records are found in, the blocks its members are counted from, the
/// result and the artifact's own structure.
pub(crate) const LISTED_FIXED_BYTES: u64 =
    RowBlock::BYTES + TALLY_BYTES + ARTIFACT_FIXED_BYTES + 64 * 1024;

/// Makes the selection of a producer that names its records: `feed` gives every named
/// record's position, the code of its state and the value kept beside it. A record
/// outside the scope fills no coverage, and one the producer does not name is not
/// evaluated. Returns the result and, unless the set was made before, the set to
/// commit.
///
/// The tables are kept in memory when the budget admits them beside what the caller
/// holds and on disk otherwise, as those of every selection. A position that names no
/// original of the snapshot is refused.
pub(crate) fn select_listed(
    worker: &mut Worker<'_>,
    listed: Listed<'_>,
    feed: &mut dyn FnMut(Put<'_>) -> Result<(), L2dError>,
) -> Result<(String, Option<Arc<Set>>), Fault> {
    let Listed {
        scope,
        producer,
        with_values,
        reason,
        extra,
        held,
        mut cost,
    } = listed;
    let (handle, known) = known_selection(worker, scope, &producer);
    if let Some(known) = known {
        return Ok((known.result.clone(), None));
    }
    let snapshot = scope.snapshot().clone();
    let rows = snapshot.scope.originals();
    let fixed = LISTED_FIXED_BYTES.saturating_add(producer.held_bytes());
    let beside = worker.base.saturating_add(held);
    worker.budget.hold(beside);
    worker.budget.require_whole(
        fixed,
        "making a selection from the records its producer names: the rows they are found \
         in and the blocks its members are counted from,",
    )?;
    worker.budget.hold(beside.saturating_add(fixed));
    let (tables, on_disk, sort_bytes) = Sink::plan(worker, rows, with_values);
    worker.budget.require_whole(
        tables,
        if on_disk {
            "placing the states of every original on disk: the spool's buffer and the \
             memory its rows are sorted in,"
        } else {
            "keeping the states of every original,"
        },
    )?;
    worker
        .budget
        .hold(beside.saturating_add(fixed).saturating_add(tables));
    let mut sink = Sink::create(worker, rows, with_values, on_disk, sort_bytes)?;
    let mut near = RowBlock::new();
    let mut named = 0u64;
    feed(&mut |position, code, value| {
        let row = snapshot
            .scope
            .row_near(position, &mut near)?
            .ok_or_else(|| L2dError::Refused {
                reason: format!(
                    "the producer names the record {}, which is no original of the snapshot; \
                     nothing was committed",
                    wire::record_id(position)
                ),
            })?;
        named += 1;
        if scope.state(row)? != State::In {
            return Ok(());
        }
        sink.put(row, code, value.to_bits())
    })?;
    worker.check_cancel()?;
    let (states, scores) = sink.finish(&|_, _| L2dError::Runtime {
        detail: "a producer named one record with two states".into(),
    })?;
    cost.set("index_rows_read", named);
    if on_disk {
        cost.set("disk_peak_bytes", Sink::disk_peak(rows, with_values));
    }
    let described = producer.describe();
    let (result, set) = seal(
        worker,
        Sealed {
            scope,
            handle,
            described,
            producer,
            states,
            scores: scores.map(Arc::new),
            owns_scores: with_values,
            cost,
            reason,
            extra,
        },
    )?;
    worker.budget.hold(worker.base.saturating_add(set.held));
    Ok((result, Some(set)))
}
