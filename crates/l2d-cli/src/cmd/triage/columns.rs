//! Read scored columns and convert evidence
//! values for the triage lists.

use super::{
    AnyValue, BooleanChunked, Column, DataFrame, DataType, Float32Chunked, IdxSize, L2dError,
    LogsFrame, Map, PolarsError, Row, StringChunked, TRIAGE_ABSTAIN_REASON, TRIAGE_ABSTAINED,
    TRIAGE_BAD_STRATUM, TRIAGE_GOOD_STRATUM, TRIAGE_LABEL_SET, TRIAGE_LIST, TRIAGE_P_BAD,
    TRIAGE_P_GOOD, TRIAGE_RANK, TRIAGE_RATIO, TRIAGE_RATIO_PREFIX, TRIAGE_SCORED_DOWN_BY,
    TRIAGE_SCORER, UInt32Chunked, UInt64Chunked, Value,
};

/// The number of columns of the triage frame before the further scorers' ratios and
/// the evidence: the five of the logs frame and the twelve triage adds.
const FIXED_COLUMNS: usize = 17;
/// The baseline's evidence column: the text has no features.
const NO_FEATURES: &str = l2d_baseline::scorer::SCORES_NO_FEATURES;
fn polars(error: PolarsError) -> L2dError {
    L2dError::Runtime {
        detail: format!("reading the triage result failed: {error}"),
    }
}

/// The columns of the triage frame, for reading it row by row.
pub(super) struct Columns<'a> {
    text: &'a StringChunked,
    label: &'a StringChunked,
    group: &'a StringChunked,
    first_position: &'a UInt64Chunked,
    occurrences: &'a UInt32Chunked,
    scorer: &'a StringChunked,
    ratio: &'a Float32Chunked,
    abstained: &'a BooleanChunked,
    list: &'a StringChunked,
    rank: &'a UInt32Chunked,
    scored_down_by: &'a StringChunked,
    abstain_reason: &'a StringChunked,
    label_set: &'a StringChunked,
    p_good: &'a Float32Chunked,
    p_bad: &'a Float32Chunked,
    good_stratum: &'a StringChunked,
    bad_stratum: &'a StringChunked,
    /// The ratios of the scorers beside the primary one, by kind.
    others: Vec<(&'a str, &'a Float32Chunked)>,
    /// The primary scorer's evidence columns.
    evidence: Vec<&'a Column>,
    /// The baseline's flag, when the frame has it.
    no_features: Option<&'a BooleanChunked>,
}

impl<'a> Columns<'a> {
    pub(super) fn of(frame: &'a DataFrame) -> Result<Self, L2dError> {
        let text = |name: &str| frame.column(name).and_then(Column::str).map_err(polars);
        let number = |name: &str| frame.column(name).and_then(Column::f32).map_err(polars);
        let mut others = Vec::new();
        let mut evidence = Vec::new();
        for column in frame.get_columns().iter().skip(FIXED_COLUMNS) {
            match column.name().as_str().strip_prefix(TRIAGE_RATIO_PREFIX) {
                Some(kind) if column.dtype() == &DataType::Float32 => {
                    others.push((kind, column.f32().map_err(polars)?));
                }
                _ => evidence.push(column),
            }
        }
        let no_features = evidence
            .iter()
            .find(|column| column.name().as_str() == NO_FEATURES)
            .and_then(|column| column.bool().ok());
        Ok(Self {
            text: text(LogsFrame::TEXT)?,
            label: text(LogsFrame::LABEL)?,
            group: text(LogsFrame::GROUP)?,
            first_position: frame
                .column(LogsFrame::FIRST_POSITION)
                .and_then(Column::u64)
                .map_err(polars)?,
            occurrences: frame
                .column(LogsFrame::OCCURRENCES)
                .and_then(Column::u32)
                .map_err(polars)?,
            scorer: text(TRIAGE_SCORER)?,
            ratio: number(TRIAGE_RATIO)?,
            abstained: frame
                .column(TRIAGE_ABSTAINED)
                .and_then(Column::bool)
                .map_err(polars)?,
            list: text(TRIAGE_LIST)?,
            rank: frame
                .column(TRIAGE_RANK)
                .and_then(Column::u32)
                .map_err(polars)?,
            scored_down_by: text(TRIAGE_SCORED_DOWN_BY)?,
            abstain_reason: text(TRIAGE_ABSTAIN_REASON)?,
            label_set: text(TRIAGE_LABEL_SET)?,
            p_good: number(TRIAGE_P_GOOD)?,
            p_bad: number(TRIAGE_P_BAD)?,
            good_stratum: text(TRIAGE_GOOD_STRATUM)?,
            bad_stratum: text(TRIAGE_BAD_STRATUM)?,
            others,
            evidence,
            no_features,
        })
    }

    pub(super) fn evidence_names(&self) -> Vec<&'a str> {
        self.evidence
            .iter()
            .map(|column| column.name().as_str())
            .collect()
    }

    /// How many logs the baseline flagged as without features.
    pub(super) fn no_features_count(&self) -> u64 {
        self.no_features.map_or(0, |flags| {
            flags.iter().flatten().filter(|flag| *flag).count() as u64
        })
    }

    pub(super) fn row(&self, row: IdxSize) -> Row<'a> {
        let at = row as usize;
        let mut ratios = Map::new();
        for (kind, column) in &self.others {
            ratios.insert((*kind).to_string(), serde_json::json!(column.get(at)));
        }
        let mut evidence = Map::new();
        for column in &self.evidence {
            evidence.insert(column.name().to_string(), json_value(column.get(at).ok()));
        }
        Row {
            row: u64::from(row),
            text: self.text.get(at).unwrap_or_default(),
            label: self.label.get(at).unwrap_or("unknown"),
            group: self.group.get(at),
            first_position: self.first_position.get(at).unwrap_or(0),
            occurrences: self.occurrences.get(at).unwrap_or(0),
            scorer: self.scorer.get(at).unwrap_or_default(),
            ratio: self.ratio.get(at),
            abstained: self.abstained.get(at).unwrap_or(false),
            list: self.list.get(at).unwrap_or_default(),
            rank: self.rank.get(at),
            scored_down_by: self.scored_down_by.get(at),
            abstain_reason: self.abstain_reason.get(at),
            label_set: self.label_set.get(at),
            p_good: self.p_good.get(at),
            p_bad: self.p_bad.get(at),
            good_stratum: self.good_stratum.get(at),
            bad_stratum: self.bad_stratum.get(at),
            ratios,
            evidence,
            no_features: self
                .no_features
                .is_some_and(|flags| flags.get(at) == Some(true)),
        }
    }
}

/// A value of an evidence column as JSON: a flag, a number, a word, or `null`.
fn json_value(value: Option<AnyValue<'_>>) -> Value {
    match value {
        None | Some(AnyValue::Null) => Value::Null,
        Some(AnyValue::Boolean(flag)) => Value::Bool(flag),
        Some(AnyValue::String(word)) => Value::String(word.to_string()),
        Some(AnyValue::StringOwned(word)) => Value::String(word.to_string()),
        Some(AnyValue::UInt8(number)) => number.into(),
        Some(AnyValue::UInt16(number)) => number.into(),
        Some(AnyValue::UInt32(number)) => number.into(),
        Some(AnyValue::UInt64(number)) => number.into(),
        Some(AnyValue::Int8(number)) => number.into(),
        Some(AnyValue::Int16(number)) => number.into(),
        Some(AnyValue::Int32(number)) => number.into(),
        Some(AnyValue::Int64(number)) => number.into(),
        Some(AnyValue::Float32(number)) => serde_json::json!(number),
        Some(AnyValue::Float64(number)) => serde_json::json!(number),
        Some(other) => Value::String(other.to_string()),
    }
}
