//! The fill itself: `encode_into_store`, which tracks the run and gives the budget back
//! holding what it held, and `fill`, which checks the store and the memory limit before
//! a text is encoded, then encodes and adds the logs batch by batch in one transaction
//! of the store and commits it.

use l2d_core::{L2dError, LogsFrame, MemoryBudget};
use l2d_encoder::{EncoderError, TextInput};
use l2d_store::{
    ADD_FIXED_BYTES, ADD_TEXT_FACTOR, Fill, LogFlags, Store, StoreError, VectorOrigin, rows_frame,
};

use super::{
    Batches, FillCause, FillError, FillReport, Fit, LogEncoder, fill_row_bytes, not_logs,
    own_row_bytes, usable_rows,
};

/// Encodes the distinct texts of `logs` with `encoder` and adds them, with their vectors
/// and the three flags the encoder reports for each, to `store` as logs from `source`
/// (see the module description).
///
/// - A store of another encoder identity or of another runtime release than the
///   encoder's is refused, naming both, before a text is encoded
///   ([`StoreError::IdentityMismatch`], [`StoreError::ReleaseMismatch`]).
/// - When the budget does not leave the store's share of the add, the smallest batch of
///   average rows, or a batch of its own for every row, the fill is refused before a
///   text is encoded ([`FillCause::Memory`]).
/// - Texts the store cannot hold are left out and listed in [`FillReport::skipped`].
/// - A log that is stored already (the same source and text) has its occurrences added;
///   nothing else of it changes.
/// - The fill is one transaction of the store: a failure of the encoder, of the budget
///   or of an add in any batch leaves the store as it was before the call, and the
///   same logs can then be encoded into it again ([`FillError`]).
///
/// `logs` holds distinct texts (the input adapters see to that); the encoder is not
/// asked to deduplicate. `source` is stored as given and is part of a log's identity:
/// the caller settles one spelling of it. The stored rows do not depend on the batches.
pub fn encode_into_store<E: LogEncoder>(
    encoder: &mut E,
    store: &mut Store,
    logs: &LogsFrame,
    source: &str,
    budget: &mut MemoryBudget,
) -> Result<FillReport, FillError> {
    let guard = l2d_core::resource::ResourceGuard::tracked(
        "store fill",
        l2d_core::resource::busy_choice(),
        budget.usage(),
    )
    .map_err(|error| FillError {
        cause: Box::new(FillCause::Memory(error)),
        logs: logs.len() as u64,
        encoded: 0,
    })?;
    let held_before = budget.held_bytes();
    let mut encoded = 0u64;
    let result = fill(
        encoder,
        store,
        logs,
        source,
        budget,
        held_before,
        &mut encoded,
    );
    budget.hold(held_before);
    // A record-write failure after commit must not become a FillError, whose
    // contract says that nothing was stored. Preserve the transaction's outcome.
    if let Err(error) = guard.finish() {
        eprintln!("{error}");
    }
    result.map_err(|cause| FillError {
        cause: Box::new(cause),
        logs: logs.len() as u64,
        encoded,
    })
}

/// The fill. `encoded` counts the texts the encoder has turned into vectors, for the
/// error of a fill that stops.
fn fill<E: LogEncoder>(
    encoder: &mut E,
    store: &mut Store,
    logs: &LogsFrame,
    source: &str,
    budget: &mut MemoryBudget,
    held_before: u64,
    encoded: &mut u64,
) -> Result<FillReport, FillCause> {
    let total = logs.len();
    let identity = encoder.identity().clone();
    let release = encoder.runtime_release().to_string();
    let origin = VectorOrigin::made_under(&identity, &release);
    store.require_origin(origin).map_err(FillCause::Store)?;

    let usable = usable_rows(logs).map_err(FillCause::Store)?;
    let rows = (total - usable.unusable.len()) as u64;
    let source_bytes = source.len() as u64;
    let logs_row_bytes = (logs.frame().estimated_size() as u64).div_ceil((total as u64).max(1));
    let bytes_per_row = fill_row_bytes(identity.dimension, source_bytes, logs_row_bytes);
    let own_row_bytes = own_row_bytes(identity.dimension, source_bytes);

    // What the fill holds between its batches, beside what the caller holds: what the
    // open store keeps, and the store's share of an add for the longest text of the
    // frame. The share is checked before the encoder runs: reading is charged far less
    // per byte than indexing, so logs that were read can still be too much to add.
    let retained = store.retained_bytes();
    let share = store.add_share_bytes(usable.longest_bytes);
    let base = held_before + retained;
    if rows > 0 {
        let left = budget.left_bytes();
        if left < retained + share {
            return Err(FillCause::Memory(L2dError::Refused {
                reason: format!(
                    "adding these logs to the store {} needs {share} bytes for the store \
                     itself ({ADD_FIXED_BYTES} bytes for the database and {ADD_TEXT_FACTOR} \
                     bytes for each byte of the longest text it has to index; the longest of \
                     these logs has {} bytes, row {}) beside the {retained} bytes the open \
                     store keeps, but {left} bytes are left of the memory limit of {} bytes \
                     ({held_before} bytes are held already); a lower limit for the length of \
                     a record makes the add fit",
                    store.name(),
                    usable.longest_bytes,
                    usable.longest_row,
                    budget.limit_bytes()
                ),
            }));
        }
        budget.hold(base + share);
    }
    let mut plan = budget
        .plan(rows, bytes_per_row)
        .map_err(FillCause::Memory)?;
    let mut report = FillReport {
        logs: total as u64,
        encoded: 0,
        added: 0,
        repeated: 0,
        skipped: usable.skipped,
        truncated: 0,
        longer_than_input: 0,
        empty_inputs: 0,
        adds: 0,
        batches_cut: 0,
        add_held_bytes: 0,
        longest_text_bytes: usable.longest_bytes,
        plan: plan.clone(),
    };
    if rows == 0 {
        return Ok(report);
    }

    let texts = logs
        .frame()
        .column(LogsFrame::TEXT)
        .and_then(|column| column.str())
        .map_err(|error| FillCause::Store(not_logs(error)))?;
    // The limit, less what is held between batches, is what a batch may take. It does
    // not change during the fill, so what can never fit is known now.
    let batches = Batches {
        frame: logs.frame(),
        unusable: &usable.unusable,
        row_bytes: fill_row_bytes(identity.dimension, source_bytes, 0),
        left: budget.left_bytes(),
    };
    let too_large = |row: usize, need: u64, budget: &MemoryBudget| {
        FillCause::Memory(L2dError::Refused {
            reason: format!(
                "the log in row {} (a text of {} bytes) needs {need} bytes while it is \
                 encoded and added as a batch of its own, but {} bytes are left of the memory \
                 limit of {} bytes: {held_before} bytes are held already, the open store \
                 keeps {retained} bytes and its share of an add is {share} bytes; a lower \
                 limit for the length of a record or a higher memory limit makes it fit",
                row + 1,
                texts.get(row).map_or(0, str::len),
                batches.left,
                budget.limit_bytes()
            ),
        })
    };
    if let Some((row, need)) = batches
        .first_too_large(rows, plan.batch_rows)
        .map_err(FillCause::Store)?
    {
        return Err(too_large(row, need, budget));
    }

    let dimension = usize::from(identity.dimension);
    // Reused from batch to batch, and no larger than the batch at hand.
    let mut batch_texts: Vec<&str> = Vec::new();
    let mut vectors: Vec<f32> = Vec::new();
    let mut inputs: Vec<TextInput> = Vec::new();
    let mut flags: Vec<LogFlags> = Vec::new();
    // The smallest and the largest batch that were encoded and added.
    let mut smallest = u64::MAX;
    let mut largest = 0u64;
    // One transaction for all batches: dropped without a commit, it is rolled back.
    let mut filling: Fill<'_> = store.begin_fill(origin).map_err(FillCause::Store)?;
    // The next row of the frame, and the rows encoded and added so far.
    let mut at = 0usize;
    let mut done = 0u64;
    while done < rows {
        // The store's share is held while the batch is sized: the add takes it next.
        budget.hold(base + share);
        let planned = budget
            .next_batch_rows(&mut plan, done)
            .map_err(FillCause::Memory)?
            .min(rows - done);
        let batch = match batches
            .fitting(at, planned as usize)
            .map_err(FillCause::Store)?
        {
            Fit::Fits(batch) => batch,
            // Not reached after the check above; refused all the same.
            Fit::TooLarge { row, need } => return Err(too_large(row, need, budget)),
        };
        let take = batch.rows;
        report.batches_cut += u64::from((take as u64) < planned);

        batch_texts.clear();
        vectors.clear();
        inputs.clear();
        flags.clear();
        if batch_texts.capacity() > take {
            // A smaller batch than before: what it does not need is given back, so that
            // what is held is what is counted.
            batch_texts.shrink_to(take);
            vectors.shrink_to(take * dimension);
            inputs.shrink_to(take);
            flags.shrink_to(take);
        }
        batch_texts.extend(
            (batch.first..batch.next)
                .filter(|row| !batches.is_unusable(*row))
                .map(|row| texts.get(row).unwrap_or_default()),
        );
        encoder
            .encode_into(&batch_texts, &mut vectors, &mut inputs)
            .map_err(FillCause::Encoder)?;
        if vectors.len() != take * dimension || inputs.len() != take {
            return Err(FillCause::Encoder(EncoderError::Failed {
                detail: format!(
                    "the encoder returned {} values and {} flags for {take} texts; its \
                     identity says {dimension} values per text",
                    vectors.len(),
                    inputs.len()
                ),
            }));
        }
        *encoded += take as u64;
        flags.extend(inputs.iter().map(|input| LogFlags {
            truncated: input.truncated,
            text_longer_than_input: input.text_longer_than_input,
            empty: input.empty,
        }));

        let frame = LogsFrame::new(batch.frame)
            .map_err(|error| StoreError::InvalidRows {
                detail: error.to_string(),
            })
            .and_then(|batch| rows_frame(&batch, source, &vectors, identity.dimension, &flags))
            .map_err(FillCause::Store)?;
        // What this batch holds here stays counted while the store adds it; the store
        // counts its own share itself.
        budget.hold(base + take as u64 * own_row_bytes);
        let added = filling.add_with(&frame, budget).map_err(FillCause::Store)?;

        report.added += added.added;
        report.repeated += added.repeated;
        report.adds += 1;
        report.add_held_bytes = report.add_held_bytes.max(added.held_bytes);
        report.encoded += take as u64;
        for input in &inputs {
            report.truncated += u64::from(input.truncated);
            report.longer_than_input += u64::from(input.text_longer_than_input);
            report.empty_inputs += u64::from(input.empty);
        }
        smallest = smallest.min(take as u64);
        largest = largest.max(take as u64);
        at = batch.next;
        done += take as u64;
    }
    // Every batch is in: now they are stored, together.
    filling.commit().map_err(FillCause::Store)?;
    // The batches the plan reports are the ones that were used.
    plan.min_rows_used = smallest;
    plan.max_rows_used = largest;
    report.plan = plan;
    Ok(report)
}
