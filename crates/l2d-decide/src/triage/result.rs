//! The result of a triage run (`TriageResult`: the triage frame, the reading order of
//! its lists, the counts and the plan), and `assemble`, which ranks the logs, applies
//! the review budget and builds the result.

use l2d_core::polars::prelude::{Column, DataFrame, IdxCa, IdxSize, PolarsError};
use l2d_core::{BatchPlan, L2dError, LogsFrame};

use crate::ScorerKind;
use crate::conformal::{EXCHANGEABILITY_NOTE, LabelSet};

use super::{
    AbstainReason, CalibrationUse, Kept, ListUse, STRATUM_GROUP, STRATUM_POOLED, ScoredDownBy,
    TRIAGE_ABSTAIN_REASON, TRIAGE_ABSTAINED, TRIAGE_BAD_STRATUM, TRIAGE_GOOD_STRATUM,
    TRIAGE_LABEL_SET, TRIAGE_LIST, TRIAGE_P_BAD, TRIAGE_P_GOOD, TRIAGE_RANK, TRIAGE_RATIO,
    TRIAGE_RATIO_PREFIX, TRIAGE_SCORED_DOWN_BY, TRIAGE_SCORER, TriageCounts, TriageError,
    TriageList, TriageSettings, Verdict, internal,
};

/// The result of a triage run. See the module documentation.
#[derive(Debug, Clone)]
pub struct TriageResult {
    frame: DataFrame,
    /// The rows of each list in reading order: review, scored down, abstained.
    order: [Vec<IdxSize>; 3],
    primary: ScorerKind,
    scorers: Vec<ScorerKind>,
    review_budget: Option<u64>,
    counts: TriageCounts,
    calibration: Option<CalibrationUse>,
    plan: BatchPlan,
    held_bytes: u64,
}

impl TriageResult {
    /// The triage frame: one row per log, in the order of the logs frame.
    pub fn frame(&self) -> &DataFrame {
        &self.frame
    }

    /// Gives up the result and returns the triage frame.
    pub fn into_frame(self) -> DataFrame {
        self.frame
    }

    /// The scorer that ranked the logs.
    pub fn primary(&self) -> ScorerKind {
        self.primary
    }

    /// Every scorer that scored the logs, in the order given (requirement 6.6).
    pub fn scorers(&self) -> &[ScorerKind] {
        &self.scorers
    }

    /// The review budget that was applied.
    pub fn review_budget(&self) -> Option<u64> {
        self.review_budget
    }

    /// How many logs are in each list.
    pub fn counts(&self) -> &TriageCounts {
        &self.counts
    }

    /// The calibration that placed the logs, if there was one.
    pub fn calibration(&self) -> Option<&CalibrationUse> {
        self.calibration.as_ref()
    }

    /// The batches the logs were scored in (requirement 12.3).
    pub fn plan(&self) -> &BatchPlan {
        &self.plan
    }

    /// The memory triage held beside the batches while it ran, the calibration's
    /// included.
    pub fn held_bytes(&self) -> u64 {
        self.held_bytes
    }

    /// The review list: the rows of the triage frame that are ranked within the
    /// budget, highest ratio first.
    pub fn review(&self) -> Result<DataFrame, L2dError> {
        self.list(TriageList::Review)
    }

    /// The scored-down list: the rows the budget scored down in rank order, then the
    /// rows calibration scored down, highest ratio first.
    pub fn scored_down(&self) -> Result<DataFrame, L2dError> {
        self.list(TriageList::ScoredDown)
    }

    /// The abstained list, in the order of the logs frame.
    pub fn abstained(&self) -> Result<DataFrame, L2dError> {
        self.list(TriageList::Abstained)
    }

    /// The rows of one list as row numbers of the triage frame, in the list's reading
    /// order. Reading a list through these takes no memory beyond the result itself,
    /// where [`TriageResult::list`] makes a second frame (task 1.11: the command prints
    /// row by row).
    pub fn rows(&self, list: TriageList) -> &[IdxSize] {
        &self.order[list as usize]
    }

    /// The rows of one list, in its reading order.
    pub fn list(&self, list: TriageList) -> Result<DataFrame, L2dError> {
        let rows = &self.order[list as usize];
        self.frame
            .take(&IdxCa::from_vec("row".into(), rows.clone()))
            .map_err(|error| L2dError::Runtime {
                detail: format!("reading the {} list failed: {error}", list.as_str()),
            })
    }
}

/// Ranks the logs, applies the budget and builds the result.
pub(super) fn assemble(
    logs: &LogsFrame,
    kept: Kept,
    plan: BatchPlan,
    kinds: &[ScorerKind],
    primary: usize,
    settings: &TriageSettings<'_>,
    held_bytes: u64,
) -> Result<TriageResult, TriageError> {
    let rows = logs.len();
    let Kept {
        ratio,
        verdict,
        judged,
        others,
        evidence,
    } = kept;
    let polars = |error: PolarsError| internal("building the triage frame", error);
    if ratio.len() != rows || verdict.len() != rows || IdxSize::try_from(rows).is_err() {
        return Err(internal(
            "building the triage frame",
            format!("{} of {rows} logs were scored", ratio.len()),
        ));
    }

    // By ratio, highest first; equal ratios in the order of the logs frame.
    let by_ratio = |a: &IdxSize, b: &IdxSize| {
        ratio[*b as usize]
            .total_cmp(&ratio[*a as usize])
            .then(a.cmp(b))
    };
    let of = |wanted: &[Verdict]| -> Vec<IdxSize> {
        (0..rows as IdxSize)
            .filter(|row| wanted.contains(&verdict[*row as usize]))
            .collect()
    };
    let mut ranked = of(&[Verdict::Ranked]);
    ranked.sort_unstable_by(by_ratio);
    let in_review = settings.review_budget.map_or(ranked.len(), |budget| {
        usize::try_from(budget).map_or(ranked.len(), |budget| budget.min(ranked.len()))
    });
    let mut rank: Vec<Option<u32>> = vec![None; rows];
    for (place, row) in ranked.iter().enumerate() {
        rank[*row as usize] = Some(place as u32 + 1);
    }
    let mut by_calibration = of(&[Verdict::Good]);
    by_calibration.sort_unstable_by(by_ratio);
    let abstained = of(&[Verdict::ScorerAbstained, Verdict::Both, Verdict::Neither]);

    let count = |wanted: Verdict| verdict.iter().filter(|found| **found == wanted).count() as u64;
    let counts = TriageCounts {
        logs: rows as u64,
        review: in_review as u64,
        scored_down_by_calibration: by_calibration.len() as u64,
        scored_down_by_budget: (ranked.len() - in_review) as u64,
        scorer_abstained: count(Verdict::ScorerAbstained),
        uncertain: count(Verdict::Both),
        unlike_calibration: count(Verdict::Neither),
    };
    let calibration = settings.calibration.map(|calibration| {
        let mut used = CalibrationUse {
            revision: calibration.calibrator.revision().to_owned(),
            error_rate: calibration.error_rate,
            note: EXCHANGEABILITY_NOTE,
            held_bytes: calibration.calibrator.held_bytes(),
            good: ListUse::default(),
            bad: ListUse::default(),
            set_good: counts.scored_down_by_calibration,
            set_bad: ranked.len() as u64,
            set_both: counts.uncertain,
            set_neither: counts.unlike_calibration,
        };
        for judged in judged.iter().flatten() {
            let (good, bad) = (&mut used.good, &mut used.bad);
            *(if judged.good_own {
                &mut good.group
            } else {
                &mut good.pooled
            }) += 1;
            *(if judged.bad_own {
                &mut bad.group
            } else {
                &mut bad.pooled
            }) += 1;
        }
        used
    });

    // The triage frame, column by column. The logs frame's columns share its buffers.
    let within = |row: usize| rank[row].is_some_and(|rank| rank as usize <= in_review);
    let list = |row: usize| match verdict[row] {
        Verdict::Ranked if within(row) => TriageList::Review,
        Verdict::Ranked | Verdict::Good => TriageList::ScoredDown,
        Verdict::Both | Verdict::Neither | Verdict::ScorerAbstained => TriageList::Abstained,
    };
    let scored_down_by = |row: usize| match verdict[row] {
        Verdict::Ranked if !within(row) => Some(ScoredDownBy::BudgetOnly.as_str()),
        Verdict::Good => Some(ScoredDownBy::Calibration.as_str()),
        _ => None,
    };
    let abstain_reason = |row: usize| match verdict[row] {
        Verdict::ScorerAbstained => Some(AbstainReason::ScorerAbstained.as_str()),
        Verdict::Both => Some(AbstainReason::Uncertain.as_str()),
        Verdict::Neither => Some(AbstainReason::UnlikeCalibration.as_str()),
        Verdict::Ranked | Verdict::Good => None,
    };
    let judged_of = |row: usize| judged.get(row).copied().flatten();
    let label_set = |row: usize| {
        judged_of(row).map(|_| {
            match verdict[row] {
                Verdict::Good => LabelSet::Good,
                Verdict::Both => LabelSet::Both,
                Verdict::Neither => LabelSet::Neither,
                // A judged log that is ranked has the set bad; an abstention is not
                // judged.
                Verdict::Ranked | Verdict::ScorerAbstained => LabelSet::Bad,
            }
            .as_str()
        })
    };
    let stratum = |own: bool| if own { STRATUM_GROUP } else { STRATUM_POOLED };
    let scored = |row: usize| verdict[row] != Verdict::ScorerAbstained;
    let all = 0..rows;
    let text = |name: &str, value: &dyn Fn(usize) -> Option<&'static str>| -> Column {
        Column::new(name.into(), all.clone().map(value).collect::<Vec<_>>())
    };
    let number = |name: &str, value: &dyn Fn(usize) -> Option<f32>| -> Column {
        Column::new(name.into(), all.clone().map(value).collect::<Vec<_>>())
    };

    let mut columns: Vec<Column> = logs.frame().get_columns().to_vec();
    columns.push(text(TRIAGE_SCORER, &|_| Some(kinds[primary].as_str())));
    columns.push(number(TRIAGE_RATIO, &|row| {
        scored(row).then_some(ratio[row])
    }));
    columns.push(Column::new(
        TRIAGE_ABSTAINED.into(),
        all.clone().map(|row| !scored(row)).collect::<Vec<_>>(),
    ));
    columns.push(text(TRIAGE_LIST, &|row| Some(list(row).as_str())));
    columns.push(Column::new(TRIAGE_RANK.into(), rank.clone()));
    columns.push(text(TRIAGE_SCORED_DOWN_BY, &scored_down_by));
    columns.push(text(TRIAGE_ABSTAIN_REASON, &abstain_reason));
    columns.push(text(TRIAGE_LABEL_SET, &label_set));
    columns.push(number(TRIAGE_P_GOOD, &|row| {
        judged_of(row).map(|judged| judged.p_good)
    }));
    columns.push(number(TRIAGE_P_BAD, &|row| {
        judged_of(row).map(|judged| judged.p_bad)
    }));
    columns.push(text(TRIAGE_GOOD_STRATUM, &|row| {
        judged_of(row).map(|judged| stratum(judged.good_own))
    }));
    columns.push(text(TRIAGE_BAD_STRATUM, &|row| {
        judged_of(row).map(|judged| stratum(judged.bad_own))
    }));
    let mut others = others.into_iter();
    for (index, kind) in kinds.iter().enumerate() {
        if index == primary {
            continue;
        }
        let ratios = others.next().unwrap_or_default();
        if ratios.len() != rows {
            return Err(internal(
                "building the triage frame",
                format!(
                    "the {} scorer scored {} of {rows} logs",
                    kind.as_str(),
                    ratios.len()
                ),
            ));
        }
        columns.push(Column::new(
            format!("{TRIAGE_RATIO_PREFIX}{}", kind.as_str()).into(),
            ratios,
        ));
    }
    // One piece per column, as the logs frame's columns are.
    columns.extend(evidence.finish().map_err(polars)?);
    let frame = DataFrame::new(columns).map_err(polars)?;

    let mut scored_down = ranked.split_off(in_review);
    scored_down.extend(by_calibration);
    Ok(TriageResult {
        frame,
        order: [ranked, scored_down, abstained],
        primary: kinds[primary],
        scorers: kinds.to_vec(),
        review_budget: settings.review_budget,
        counts,
        calibration,
        plan,
        held_bytes,
    })
}
