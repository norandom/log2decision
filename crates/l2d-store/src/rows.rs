//! The store rows frame: the flags stored with a log (`LogFlags`), the identity of a
//! log, the schema of the frame, the frame built from a logs frame, and the check of
//! its columns before an add.

use l2d_core::LogsFrame;
use l2d_core::polars::prelude::{
    ChunkFull, Column, DataFrame, DataType, Field, Float32Type, IntoColumn, ListBuilderTrait,
    ListPrimitiveChunkedBuilder, PolarsError, Schema, StringChunked,
};
use sha2::{Digest, Sha256};

use crate::{
    EMPTY, GROUP, LABEL, OCCURRENCES, SOURCE, StoreError, TEXT, TEXT_LONGER_THAN_INPUT, TRUNCATED,
    VECTOR,
};

/// What the encoder says about its input for one log; stored with the log.
///
/// The first two are the two flags of requirement 1.5: an encoder that reads only a
/// part of the text (its input mode) says separately whether that part was cut and
/// whether the whole text is longer than its input. The store does not interpret them.
/// For vectors that no encoder input stands behind, the caller states what holds; the
/// default is three times no.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct LogFlags {
    /// The part of the text the encoder reads is longer than its input, so the end of
    /// that part is not in the vector.
    pub truncated: bool,
    /// The whole log text is longer than the encoder's input, whatever part is read.
    pub text_longer_than_input: bool,
    /// No byte other than padding reached the model.
    pub empty: bool,
}

/// The identity of a log in a store: the SHA-256, in lower-case hexadecimal, of the
/// length of `source` in bytes (64 bits, little-endian), `source` and `text`.
///
/// The length keeps source and text apart, so that no two pairs share an id by
/// shifting characters from one to the other.
pub fn log_id(source: &str, text: &str) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut hasher = Sha256::new();
    hasher.update((source.len() as u64).to_le_bytes());
    hasher.update(source.as_bytes());
    hasher.update(text.as_bytes());
    let mut id = String::with_capacity(64);
    for byte in hasher.finalize() {
        id.push(char::from(HEX[usize::from(byte >> 4)]));
        id.push(char::from(HEX[usize::from(byte & 0x0f)]));
    }
    id
}

/// The column names and types of the store rows frame, in order.
pub fn rows_schema() -> Schema {
    Schema::from_iter([
        Field::new(TEXT.into(), DataType::String),
        Field::new(SOURCE.into(), DataType::String),
        Field::new(OCCURRENCES.into(), DataType::UInt32),
        Field::new(LABEL.into(), DataType::String),
        Field::new(GROUP.into(), DataType::String),
        Field::new(TRUNCATED.into(), DataType::Boolean),
        Field::new(TEXT_LONGER_THAN_INPUT.into(), DataType::Boolean),
        Field::new(EMPTY.into(), DataType::Boolean),
        Field::new(VECTOR.into(), DataType::List(Box::new(DataType::Float32))),
    ])
}

/// The store rows frame for `logs`, all from `source`.
///
/// `vectors` holds the vectors of the logs one after the other in the order of the
/// frame, `dimension` values each; `flags` holds the three flags of each log. Other
/// lengths are [`StoreError::InvalidRows`]. The text, label, group and occurrence
/// columns are shared with `logs`, not copied.
pub fn rows_frame(
    logs: &LogsFrame,
    source: &str,
    vectors: &[f32],
    dimension: u16,
    flags: &[LogFlags],
) -> Result<DataFrame, StoreError> {
    let rows = logs.len();
    let width = usize::from(dimension);
    if vectors.len() != rows * width {
        return Err(StoreError::InvalidRows {
            detail: format!(
                "{rows} logs need {rows} vectors of dimension {dimension}, that is {} values; \
                 {} values were given ({} whole vectors)",
                rows * width,
                vectors.len(),
                vectors.len().checked_div(width).unwrap_or(0),
            ),
        });
    }
    if flags.len() != rows {
        return Err(StoreError::InvalidRows {
            detail: format!(
                "{rows} logs need the flags of {rows} logs; those of {} were given",
                flags.len()
            ),
        });
    }
    let flag = |name: &str, of: fn(&LogFlags) -> bool| {
        Column::new(name.into(), flags.iter().map(of).collect::<Vec<bool>>())
    };
    let mut builder = ListPrimitiveChunkedBuilder::<Float32Type>::new(
        VECTOR.into(),
        rows,
        vectors.len(),
        DataType::Float32,
    );
    if width > 0 {
        for vector in vectors.chunks_exact(width) {
            builder.append_slice(vector);
        }
    }
    let column = |name: &str| logs.frame().column(name).cloned().map_err(|e| not_rows(&e));
    DataFrame::new(vec![
        column(LogsFrame::TEXT)?,
        StringChunked::full(SOURCE.into(), source, rows).into_column(),
        column(LogsFrame::OCCURRENCES)?,
        column(LogsFrame::LABEL)?,
        column(LogsFrame::GROUP)?,
        flag(TRUNCATED, |flags| flags.truncated),
        flag(TEXT_LONGER_THAN_INPUT, |flags| flags.text_longer_than_input),
        flag(EMPTY, |flags| flags.empty),
        builder.finish().into_column(),
    ])
    .map_err(|error| not_rows(&error))
}

pub(super) fn not_rows(error: &PolarsError) -> StoreError {
    StoreError::InvalidRows {
        detail: error.to_string(),
    }
}

/// Checks the columns of a rows frame: names, types, order, and no absent value outside
/// `group`. The values are checked row by row while they are written.
pub(super) fn check_rows(rows: &DataFrame) -> Result<(), StoreError> {
    let expected = rows_schema();
    let found = rows.schema();
    if **found != expected {
        let list = |schema: &Schema| {
            schema
                .iter()
                .map(|(name, dtype)| format!("{name} {dtype}"))
                .collect::<Vec<_>>()
                .join(", ")
        };
        return Err(StoreError::InvalidRows {
            detail: format!(
                "expected the columns [{}], found [{}]",
                list(&expected),
                list(found)
            ),
        });
    }
    for column in rows.get_columns() {
        let absent = column.null_count();
        if absent > 0 && column.name().as_str() != GROUP {
            return Err(StoreError::InvalidRows {
                detail: format!("column '{}' holds {absent} absent values", column.name()),
            });
        }
    }
    Ok(())
}
