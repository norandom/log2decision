//! What a fill reports: what it encoded and stored (`FillReport`, which it also puts
//! into a run record), and why it stopped (`FillCause`, `FillError`), with the error's
//! message and its form as an error of `l2d-core`.

use l2d_core::{BatchPlan, L2dError, RunRecord, SkippedRecord};
use l2d_encoder::EncoderError;
use l2d_store::{Store, StoreError};

use super::STORE_KEY;

// Named by intra-doc links only.
#[cfg(doc)]
use super::{encode_into_store, fill_row_bytes};
#[cfg(doc)]
use l2d_encoder::TextInput;

/// What [`encode_into_store`] did.
#[derive(Debug, Clone, PartialEq)]
pub struct FillReport {
    /// The rows of the logs frame: its distinct texts.
    pub logs: u64,
    /// The texts that were encoded and handed to the store: `logs` less the skipped.
    pub encoded: u64,
    /// The logs that became new stored logs.
    pub added: u64,
    /// The logs that were stored already: their occurrences were added.
    pub repeated: u64,
    /// The logs the store cannot hold, by their position in the source, with the reason.
    /// They were not encoded.
    pub skipped: Vec<SkippedRecord>,
    /// Of the encoded texts: those whose part that the encoder reads was cut
    /// ([`TextInput::truncated`]). Stored with the log, as the two that follow are.
    pub truncated: u64,
    /// Those that are longer than the encoder's input as a whole
    /// ([`TextInput::text_longer_than_input`]).
    pub longer_than_input: u64,
    /// Those whose input was empty ([`TextInput::empty`]). They share one vector.
    pub empty_inputs: u64,
    /// The batches: each was one call of the encoder and one add to the store, all of
    /// them in one transaction.
    pub adds: u64,
    /// The batches that were made smaller than the plan's size at that point because
    /// their own rows needed more than was left of the memory limit (their texts are
    /// longer than the frame's average).
    pub batches_cut: u64,
    /// The most the store held of the budget for itself during one of those adds
    /// (`AddReport::held_bytes`); 0 without an add.
    pub add_held_bytes: u64,
    /// The bytes of the longest text that was stored.
    pub longest_text_bytes: u64,
    /// The free memory observed, the limit, the bytes per row ([`fill_row_bytes`] with
    /// the frame's average row), the changes of the batch size the free memory caused,
    /// and the smallest and largest batch that were encoded and added (requirement 12.3,
    /// 12.8): the last batch and a batch that was cut count as what they were.
    pub plan: BatchPlan,
}

impl FillReport {
    /// Puts the batch plan (under `batch_plan`) and what was stored (under
    /// [`STORE_KEY`]: the store's name, encoder revision and runtime release, and the
    /// counts of this report) into the settings of a run record, beside what is there:
    /// the record a session's `finish` returns. The inputs are the caller's to add.
    pub fn record(&self, store: &Store, record: &mut RunRecord) -> Result<(), L2dError> {
        record.record_batch_plan(&self.plan)?;
        let stored = serde_json::json!({
            "name": store.name(),
            "encoder_revision": store.identity().revision,
            "runtime_release": store.runtime_release(),
            "logs": self.logs,
            "encoded": self.encoded,
            "added": self.added,
            "repeated": self.repeated,
            "skipped": self.skipped.len(),
            "truncated": self.truncated,
            "longer_than_input": self.longer_than_input,
            "empty_inputs": self.empty_inputs,
            "adds": self.adds,
            "batches_cut": self.batches_cut,
            "add_held_bytes": self.add_held_bytes,
            "longest_text_bytes": self.longest_text_bytes,
        });
        match &mut record.settings {
            serde_json::Value::Object(settings) => {
                settings.insert(STORE_KEY.to_string(), stored);
                Ok(())
            }
            // `record_batch_plan` made the settings an object or failed.
            _ => Err(L2dError::Runtime {
                detail: "the settings of the run record are not a JSON object".to_string(),
            }),
        }
    }
}

/// What stopped a fill.
#[derive(Debug, Clone, PartialEq)]
pub enum FillCause {
    /// The store: another encoder identity or runtime release, a failed add or commit.
    Store(StoreError),
    /// The encoder failed on a batch.
    Encoder(EncoderError),
    /// The memory budget does not allow it.
    Memory(L2dError),
}

/// Why [`encode_into_store`] stopped. Nothing of the logs is stored then: the fill is
/// one transaction, and the store is as it was before the call.
#[derive(Debug, Clone, PartialEq)]
pub struct FillError {
    /// Boxed, so that the error stays small beside the report.
    pub cause: Box<FillCause>,
    /// The rows of the logs frame, none of which was stored.
    pub logs: u64,
    /// The texts the encoder had turned into vectors when the fill stopped. That work
    /// is lost with the fill; 0 when the fill was refused before the encoder ran, or
    /// when its first batch failed.
    pub encoded: u64,
}

impl FillError {
    /// What the failure left, as the end of the message.
    fn outcome(&self) -> String {
        if self.encoded == 0 {
            format!(
                "; nothing was encoded and nothing of these {} logs was stored: the store is \
                 as it was",
                self.logs
            )
        } else {
            format!(
                "; the fill was rolled back: nothing of these {} logs was stored, although \
                 {} of them had been encoded; the store is as it was before, so the same \
                 logs can be encoded into it again",
                self.logs, self.encoded
            )
        }
    }
}

impl std::fmt::Display for FillError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match &*self.cause {
            FillCause::Store(error) => write!(f, "{error}")?,
            FillCause::Encoder(error) => write!(f, "{error}")?,
            FillCause::Memory(error) => write!(f, "{error}")?,
        }
        f.write_str(&self.outcome())
    }
}

impl std::error::Error for FillError {}

impl From<FillError> for L2dError {
    fn from(error: FillError) -> Self {
        let outcome = error.outcome();
        let cause = match *error.cause {
            FillCause::Store(cause) => L2dError::from(cause),
            FillCause::Encoder(cause) => L2dError::from(cause),
            FillCause::Memory(cause) => cause,
        };
        match cause {
            L2dError::Refused { reason } => L2dError::Refused {
                reason: reason + &outcome,
            },
            L2dError::Runtime { detail } => L2dError::Runtime {
                detail: detail + &outcome,
            },
            L2dError::InvalidInput { detail } => L2dError::InvalidInput {
                detail: detail + &outcome,
            },
            missing @ L2dError::Missing { .. } => missing,
        }
    }
}
