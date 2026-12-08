//! Scoring the logs batch by batch (`score_in_batches`): per log the primary scorer's
//! ratio and verdict, the p-values of a calibration and the other scorers' ratios; and
//! the primary scorer's evidence columns, kept so that their memory does not depend on
//! the batch size (`Evidence`, `Pieces`, `Words`).

use std::collections::BTreeSet;

use l2d_core::polars::prelude::{
    Column, DataFrame, DataType, IntoColumn, PlSmallStr, PolarsError, StringChunked,
};
use l2d_core::{BatchPlan, LogsFrame, MemoryBudget};

use crate::conformal::{LabelSet, Stratum};
use crate::scorer::{SCORES_ABSTAINED, SCORES_COLUMNS, SCORES_RATIO, Scorer, check_scores};

use super::{
    Judged, Kept, TRIAGE_COLUMNS, TRIAGE_RATIO_PREFIX, TriageError, TriageSettings, Verdict,
    internal,
};

// Named by intra-doc links only.
#[cfg(doc)]
use super::EVIDENCE_COLUMN_BYTES;

/// How many pieces of fixed-width evidence are stacked before they are made one.
const EVIDENCE_PIECES: usize = 64;

/// The fixed-width evidence columns (flags and numbers), batch below batch.
///
/// A frame stacked from many small batches keeps a piece per batch, and each piece
/// costs a few hundred bytes whatever it holds. So the batches are gathered in
/// `pending`, made one piece every [`EVIDENCE_PIECES`] batches and put below `settled`,
/// which is itself made one piece every [`EVIDENCE_PIECES`] times: at most twice that
/// many pieces exist at any time, whatever the batch size. Making fixed-width pieces
/// one copies their values into one new block and frees the old ones.
#[derive(Default)]
struct Pieces {
    settled: Option<DataFrame>,
    settled_pieces: usize,
    pending: Option<DataFrame>,
    pending_pieces: usize,
}

impl Pieces {
    fn stack(below: &mut Option<DataFrame>, piece: DataFrame) -> Result<(), PolarsError> {
        match below {
            None => *below = Some(piece),
            Some(all) => {
                all.vstack_mut(&piece)?;
            }
        }
        Ok(())
    }

    fn push(&mut self, batch: DataFrame) -> Result<(), PolarsError> {
        Self::stack(&mut self.pending, batch)?;
        self.pending_pieces += 1;
        if self.pending_pieces >= EVIDENCE_PIECES {
            self.settle()?;
        }
        Ok(())
    }

    fn settle(&mut self) -> Result<(), PolarsError> {
        let Some(mut pending) = self.pending.take() else {
            return Ok(());
        };
        self.pending_pieces = 0;
        pending.rechunk_mut();
        Self::stack(&mut self.settled, pending)?;
        self.settled_pieces += 1;
        if self.settled_pieces >= EVIDENCE_PIECES
            && let Some(settled) = &mut self.settled
        {
            settled.rechunk_mut();
            self.settled_pieces = 1;
        }
        Ok(())
    }

    /// All batches in one piece per column; `None` when no batch was pushed.
    fn finish(mut self) -> Result<Option<DataFrame>, PolarsError> {
        self.settle()?;
        Ok(self.settled.map(|mut settled| {
            settled.rechunk_mut();
            settled
        }))
    }
}

/// One evidence column of words, kept as its values and nothing else.
///
/// A String column of Polars is views into blocks of bytes, and stacking or merging
/// such columns keeps every block of every batch alive (a block is at least 8 KiB,
/// whatever the batch holds). So the words are copied out of each batch into one
/// growing text, with where each value ends and whether it is null, and the column is
/// built from that once, at the end.
struct Words {
    text: String,
    /// Where each value ends in `text`; a null value ends where it starts.
    ends: Vec<usize>,
    valid: Vec<bool>,
}

impl Words {
    fn new(rows: usize) -> Self {
        Self {
            text: String::new(),
            ends: Vec::with_capacity(rows),
            valid: Vec::with_capacity(rows),
        }
    }

    fn push(&mut self, column: &Column) -> Result<(), PolarsError> {
        for value in column.str()?.iter() {
            if let Some(value) = value {
                self.text.push_str(value);
            }
            self.ends.push(self.text.len());
            self.valid.push(value.is_some());
        }
        Ok(())
    }

    fn finish(mut self, name: PlSmallStr) -> Column {
        self.text.shrink_to_fit();
        let mut start = 0;
        let values: StringChunked = self
            .ends
            .iter()
            .zip(&self.valid)
            .map(|(end, valid)| {
                let value = valid.then(|| &self.text[start..*end]);
                start = *end;
                value
            })
            .collect();
        values.with_name(name).into_column()
    }
}

/// The primary scorer's evidence columns as they accumulate over the batches.
///
/// Evidence columns are String, Boolean or numbers; the first batch fixes their names,
/// types and order. Columns of words go to [`Words`], the others to [`Pieces`], so that
/// what is kept does not depend on the batch size: per log the values themselves (for
/// words up to three times their bytes while the text grows and while the column is
/// built), and per column at most [`EVIDENCE_COLUMN_BYTES`].
pub(super) struct Evidence {
    rows: usize,
    /// The number of evidence columns the scorer's cost states.
    stated: u32,
    schema: Option<Vec<(PlSmallStr, DataType)>>,
    /// One entry per column of words, in column order.
    words: Vec<Words>,
    fixed: Pieces,
}

impl Evidence {
    fn new(rows: usize, stated: u32) -> Self {
        Self {
            rows,
            stated,
            schema: None,
            words: Vec::new(),
            fixed: Pieces::default(),
        }
    }

    /// Takes the evidence columns of one batch; the error says what is wrong with
    /// them.
    fn push(&mut self, batch: DataFrame, taken: &BTreeSet<String>) -> Result<(), String> {
        let schema: Vec<(PlSmallStr, DataType)> = batch
            .get_columns()
            .iter()
            .map(|column| (column.name().clone(), column.dtype().clone()))
            .collect();
        match &self.schema {
            Some(first) if *first == schema => {}
            Some(first) => {
                let describe = |schema: &[(PlSmallStr, DataType)]| {
                    schema
                        .iter()
                        .map(|(name, dtype)| format!("{name} {dtype}"))
                        .collect::<Vec<_>>()
                        .join(", ")
                };
                return Err(format!(
                    "its evidence columns changed from one batch to the next: [{}], then [{}]",
                    describe(first),
                    describe(&schema)
                ));
            }
            None => {
                if schema.len() as u64 > u64::from(self.stated) {
                    return Err(format!(
                        "it has {} evidence columns where its cost states {}",
                        schema.len(),
                        self.stated
                    ));
                }
                for (name, dtype) in &schema {
                    if taken.contains(name.as_str()) {
                        return Err(format!(
                            "its evidence column '{name}' has the name of a column of the \
                             triage frame"
                        ));
                    }
                    if !(*dtype == DataType::String
                        || dtype.is_bool()
                        || dtype.is_primitive_numeric())
                    {
                        return Err(format!(
                            "its evidence column '{name}' has the type {dtype}; evidence \
                             columns are String, Boolean or numbers"
                        ));
                    }
                }
                self.words = schema
                    .iter()
                    .filter(|(_, dtype)| *dtype == DataType::String)
                    .map(|_| Words::new(self.rows))
                    .collect();
                self.schema = Some(schema);
            }
        }
        let polars = |error: PolarsError| format!("reading its evidence columns failed: {error}");
        let mut words = self.words.iter_mut();
        let mut fixed = Vec::new();
        for column in batch.get_columns() {
            if *column.dtype() == DataType::String {
                if let Some(words) = words.next() {
                    words.push(column).map_err(polars)?;
                }
            } else {
                fixed.push(column.clone());
            }
        }
        if !fixed.is_empty() {
            let fixed = DataFrame::new(fixed).map_err(polars)?;
            self.fixed.push(fixed).map_err(polars)?;
        }
        Ok(())
    }

    /// The evidence columns of all batches, in the scorer's order, one piece each;
    /// none when no batch was scored.
    pub(super) fn finish(self) -> Result<Vec<Column>, PolarsError> {
        let Some(schema) = self.schema else {
            return Ok(Vec::new());
        };
        let mut fixed = self
            .fixed
            .finish()?
            .map(DataFrame::take_columns)
            .unwrap_or_default()
            .into_iter();
        let mut words = self.words.into_iter();
        let mut columns = Vec::with_capacity(schema.len());
        for (name, dtype) in schema {
            let column = if dtype == DataType::String {
                words.next().map(|words| words.finish(name))
            } else {
                fixed.next()
            };
            columns.extend(column);
        }
        Ok(columns)
    }
}

/// Scores `logs` batch by batch and keeps, per log, what the ranking needs.
pub(super) fn score_in_batches(
    logs: &LogsFrame,
    scorers: &mut [&mut dyn Scorer],
    primary: usize,
    settings: &TriageSettings<'_>,
    budget: &mut MemoryBudget,
    row_bytes: u64,
    evidence_columns: u32,
) -> Result<(Kept, BatchPlan), TriageError> {
    let rows = logs.len();
    let mut plan = budget
        .plan(rows as u64, row_bytes)
        .map_err(TriageError::Memory)?;
    let mut kept = Kept {
        ratio: Vec::with_capacity(rows),
        verdict: Vec::with_capacity(rows),
        judged: Vec::with_capacity(if settings.calibration.is_some() {
            rows
        } else {
            0
        }),
        others: (1..scorers.len())
            .map(|_| Vec::with_capacity(rows))
            .collect(),
        evidence: Evidence::new(rows, evidence_columns),
    };
    // The names an evidence column must not take.
    let mut taken: BTreeSet<String> = LogsFrame::schema()
        .iter_names()
        .map(|name| name.to_string())
        .chain(TRIAGE_COLUMNS.iter().map(|name| (*name).to_owned()))
        .collect();
    for (index, scorer) in scorers.iter().enumerate() {
        if index != primary {
            taken.insert(format!("{TRIAGE_RATIO_PREFIX}{}", scorer.kind().as_str()));
        }
    }

    let mut done = 0_u64;
    while done < rows as u64 {
        let batch_rows = budget
            .next_batch_rows(&mut plan, done)
            .map_err(TriageError::Memory)?
            .min(rows as u64 - done);
        let batch = LogsFrame::new(logs.frame().slice(done as i64, batch_rows as usize))
            .map_err(|error| internal("taking a batch of the logs", error))?;
        let mut other = 0;
        for (index, scorer) in scorers.iter_mut().enumerate() {
            let kind = scorer.kind();
            let unusable = |detail: String| TriageError::Scores {
                scorer: kind.as_str(),
                detail,
            };
            let scores = scorer.score(&batch).map_err(TriageError::Scorer)?;
            check_scores(&scores, &batch, kind).map_err(unusable)?;
            let polars = |error: PolarsError| internal("reading a scores frame", error);
            let ratios = scores
                .column(SCORES_RATIO)
                .and_then(Column::f32)
                .map_err(polars)?;
            let abstained = scores
                .column(SCORES_ABSTAINED)
                .and_then(Column::bool)
                .map_err(polars)?;
            // Adding zero turns a negative zero into zero: the two are one ratio.
            let ratios = ratios
                .iter()
                .zip(abstained.iter())
                .map(|(ratio, abstained)| match (ratio, abstained) {
                    (Some(ratio), Some(false)) => Some(ratio + 0.0),
                    _ => None,
                });
            if index != primary {
                kept.others[other].extend(ratios);
                other += 1;
                continue;
            }
            let groups = batch
                .frame()
                .column(LogsFrame::GROUP)
                .and_then(Column::str)
                .map_err(polars)?;
            for (ratio, group) in ratios.zip(groups.iter()) {
                let (verdict, judged) = match (ratio, &settings.calibration) {
                    (None, _) => (Verdict::ScorerAbstained, None),
                    (Some(_), None) => (Verdict::Ranked, None),
                    (Some(ratio), Some(calibration)) => {
                        let decision = calibration
                            .calibrator
                            .predict(ratio, group, calibration.error_rate)
                            .map_err(TriageError::Calibration)?;
                        let verdict = match decision.set {
                            LabelSet::Bad => Verdict::Ranked,
                            LabelSet::Good => Verdict::Good,
                            LabelSet::Both => Verdict::Both,
                            LabelSet::Neither => Verdict::Neither,
                        };
                        let judged = Judged {
                            p_good: decision.p_good,
                            p_bad: decision.p_bad,
                            good_own: matches!(decision.good_stratum, Stratum::Group(_)),
                            bad_own: matches!(decision.bad_stratum, Stratum::Group(_)),
                        };
                        (verdict, Some(judged))
                    }
                };
                kept.ratio.push(ratio.unwrap_or(0.0));
                kept.verdict.push(verdict);
                if settings.calibration.is_some() {
                    kept.judged.push(judged);
                }
            }
            let evidence = scores.drop_many(SCORES_COLUMNS);
            kept.evidence.push(evidence, &taken).map_err(unusable)?;
        }
        done += batch_rows;
    }
    Ok((kept, plan))
}
