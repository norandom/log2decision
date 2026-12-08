//! The stored rows read back: the columns of a stored row as they are selected, what a
//! row is estimated to take in a frame, the builder of the columns (`RowsBuilder`), and
//! the stored form of a vector read as numbers.

use l2d_core::polars::prelude::{
    Column, DataType, Float32Type, IntoColumn, ListBuilderTrait, ListPrimitiveChunkedBuilder,
    StringChunkedBuilder,
};

use crate::{
    EMPTY, GROUP, LABEL, OCCURRENCES, SCHEMA_VERSION, SOURCE, TEXT, TEXT_LONGER_THAN_INPUT,
    TRUNCATED, VECTOR,
};

use super::{ID, READ_ROW_BYTES};

/// How many columns [`row_columns`] selects.
const ROW_COLUMN_COUNT: usize = 9;

/// The columns of a stored row as they are selected from a file of the format `format`,
/// in the order [`RowsBuilder::push`] reads them; `logs.vector` follows where the vector
/// is read. A file of format 1 has no columns for the flags `text_longer_than_input`
/// and `empty`: they are selected as absent values, which is what such a store knows
/// of them.
pub(crate) fn row_columns(format: u32) -> String {
    let flags = if format >= SCHEMA_VERSION {
        "logs.text_longer_than_input, logs.empty"
    } else {
        "NULL, NULL"
    };
    format!(
        "logs.id, logs.text, logs.source, logs.occurrences, logs.label, logs.group_key, \
         logs.truncated, {flags}"
    )
}

/// What a stored row is estimated to take in a frame.
pub(crate) fn row_bytes(text: u64, source: u64, group: u64, vector: u64) -> u64 {
    READ_ROW_BYTES + 2 * (text + source + group) + vector
}

/// Builds the columns of stored rows from the rows of a statement that selects
/// [`row_columns`], and the vector after them where it is wanted.
pub(crate) struct RowsBuilder {
    id: StringChunkedBuilder,
    text: StringChunkedBuilder,
    source: StringChunkedBuilder,
    occurrences: Vec<u32>,
    label: StringChunkedBuilder,
    group: StringChunkedBuilder,
    truncated: Vec<bool>,
    /// Absent for the rows of a store of format 1.
    text_longer_than_input: Vec<Option<bool>>,
    /// Absent for the rows of a store of format 1.
    empty: Vec<Option<bool>>,
    vector: Option<ListPrimitiveChunkedBuilder<Float32Type>>,
    /// The vector of the row being read; reused from row to row.
    values: Vec<f32>,
    dimension: usize,
}

impl RowsBuilder {
    /// For exactly `rows` rows, so that no column grows while it is filled.
    pub(crate) fn new(rows: usize, dimension: usize, with_vectors: bool) -> Self {
        Self {
            id: StringChunkedBuilder::new(ID.into(), rows),
            text: StringChunkedBuilder::new(TEXT.into(), rows),
            source: StringChunkedBuilder::new(SOURCE.into(), rows),
            occurrences: Vec::with_capacity(rows),
            label: StringChunkedBuilder::new(LABEL.into(), rows),
            group: StringChunkedBuilder::new(GROUP.into(), rows),
            truncated: Vec::with_capacity(rows),
            text_longer_than_input: Vec::with_capacity(rows),
            empty: Vec::with_capacity(rows),
            vector: with_vectors.then(|| {
                ListPrimitiveChunkedBuilder::new(
                    VECTOR.into(),
                    rows,
                    rows * dimension,
                    DataType::Float32,
                )
            }),
            values: Vec::with_capacity(dimension),
            dimension,
        }
    }

    /// Appends the row `row` is at; its [`row_columns`] start at column `first`.
    pub(crate) fn push(&mut self, row: &rusqlite::Row<'_>, first: usize) -> rusqlite::Result<()> {
        let text = |column: usize| -> rusqlite::Result<&str> {
            row.get_ref(first + column)?
                .as_str()
                .map_err(rusqlite::Error::from)
        };
        self.id.append_value(text(0)?);
        self.text.append_value(text(1)?);
        self.source.append_value(text(2)?);
        self.occurrences.push(row.get(first + 3)?);
        self.label.append_value(text(4)?);
        match row.get_ref(first + 5)?.as_str_or_null()? {
            Some(group) => self.group.append_value(group),
            None => self.group.append_null(),
        }
        self.truncated.push(row.get(first + 6)?);
        self.text_longer_than_input.push(row.get(first + 7)?);
        self.empty.push(row.get(first + 8)?);
        if let Some(vector) = &mut self.vector {
            let blob = row.get_ref(first + ROW_COLUMN_COUNT)?.as_blob()?;
            self.values.clear();
            decode(blob, self.dimension, &mut self.values)?;
            vector.append_slice(&self.values);
        }
        Ok(())
    }

    /// The columns, in the order of the stored rows frame.
    pub(crate) fn finish(mut self) -> Vec<Column> {
        let mut columns = vec![
            self.id.finish().into_column(),
            self.text.finish().into_column(),
            self.source.finish().into_column(),
            Column::new(OCCURRENCES.into(), self.occurrences),
            self.label.finish().into_column(),
            self.group.finish().into_column(),
            Column::new(TRUNCATED.into(), self.truncated),
            Column::new(TEXT_LONGER_THAN_INPUT.into(), self.text_longer_than_input),
            Column::new(EMPTY.into(), self.empty),
        ];
        if let Some(vector) = &mut self.vector {
            columns.push(vector.finish().into_column());
        }
        columns
    }
}

/// The stored form of a vector (little-endian 32-bit floats) as numbers, appended to
/// `values`.
pub(crate) fn decode(blob: &[u8], dimension: usize, values: &mut Vec<f32>) -> rusqlite::Result<()> {
    if blob.len() != 4 * dimension {
        return Err(rusqlite::Error::FromSqlConversionFailure(
            0,
            rusqlite::types::Type::Blob,
            format!(
                "a stored vector has {} bytes; the store's dimension {dimension} makes {}",
                blob.len(),
                4 * dimension
            )
            .into(),
        ));
    }
    values.extend(
        blob.as_chunks::<4>()
            .0
            .iter()
            .map(|bytes| f32::from_le_bytes(*bytes)),
    );
    Ok(())
}
