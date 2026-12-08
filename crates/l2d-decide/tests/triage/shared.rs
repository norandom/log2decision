//! Helpers of section Helpers (banner in `main.rs`) that several children use and
//! `main.rs` has no room for: how the scripted scorer scores, `rows_of` and
//! `synthetic_calibrator` (`pub(super)`, imported by `main.rs` with `use shared::*;`).

use super::*;

impl Scorer for Scripted {
    fn kind(&self) -> ScorerKind {
        self.kind
    }

    fn revision(&self) -> &str {
        &self.revision
    }

    fn cost(&self, _logs: &LogsFrame) -> ScoringCost {
        self.cost
    }

    fn score(&mut self, logs: &LogsFrame) -> Result<DataFrame, L2dError> {
        self.batches.push(logs.len());
        if self.broken == Some(Break::Fails) {
            return Err(L2dError::Runtime {
                detail: "the scripted scorer fails".into(),
            });
        }
        let mut texts: Vec<String> = logs.records().map(|record| record.text).collect();
        let mut ratios: Vec<Option<f32>> = texts
            .iter()
            .map(|text| {
                *self
                    .ratios
                    .get(text)
                    .unwrap_or_else(|| panic!("no ratio scripted for '{text}'"))
            })
            .collect();
        let mut abstained: Vec<bool> = ratios.iter().map(Option::is_none).collect();
        let bytes: Vec<u32> = texts.iter().map(|text| text.len() as u32).collect();
        let mut name = self.kind.as_str();
        let mut bytes = bytes;
        match self.broken {
            Some(Break::OneRowShort) => {
                texts.pop();
                ratios.pop();
                abstained.pop();
                bytes.pop();
            }
            Some(Break::OtherText) => texts[0] = "another text".into(),
            Some(Break::OtherName) => name = "someone",
            Some(Break::RatioAboveOne) => ratios[0] = Some(1.5),
            Some(Break::RatioNotANumber) => ratios[0] = Some(f32::NAN),
            Some(Break::NullRatioNotAbstained) => {
                ratios[0] = None;
                abstained[0] = false;
            }
            _ => {}
        }
        let rows = texts.len();
        let mut columns = vec![
            Column::new("text".into(), texts),
            Column::new("scorer".into(), vec![name; rows]),
            Column::new("ratio".into(), ratios),
            Column::new("abstained".into(), abstained),
            Column::new("text_bytes".into(), bytes),
        ];
        match self.broken {
            Some(Break::NoAbstainedColumn) => {
                columns.remove(3);
            }
            Some(Break::RatioAsDouble) => {
                columns[2] = columns[2].cast(&DataType::Float64).unwrap();
            }
            Some(Break::EvidenceInBytes) => {
                columns[4] = Column::new("text_bytes".into(), vec![b"raw".as_slice(); rows]);
            }
            Some(Break::EvidenceColumnNotStated) => {
                columns.push(Column::new("more".into(), vec![1_u32; rows]));
            }
            _ => {}
        }
        Ok(DataFrame::new(columns).expect("the columns have one length"))
    }
}

pub(super) fn rows_of(frame: &DataFrame) -> Vec<Row> {
    let text = |name: &str| -> Vec<Option<String>> {
        frame
            .column(name)
            .unwrap_or_else(|_| panic!("the triage frame has a column '{name}'"))
            .str()
            .unwrap_or_else(|_| panic!("column '{name}' is a String column"))
            .iter()
            .map(|value| value.map(str::to_owned))
            .collect()
    };
    let float = |name: &str| -> Vec<Option<f32>> {
        frame
            .column(name)
            .unwrap_or_else(|_| panic!("the triage frame has a column '{name}'"))
            .f32()
            .unwrap_or_else(|_| panic!("column '{name}' is a Float32 column"))
            .iter()
            .collect()
    };
    let texts = text("text");
    let scorers = text("scorer");
    let lists = text("list");
    let ratios = float("ratio");
    let abstained: Vec<Option<bool>> = frame
        .column("abstained")
        .unwrap()
        .bool()
        .unwrap()
        .iter()
        .collect();
    let ranks: Vec<Option<u32>> = frame
        .column("rank")
        .unwrap()
        .u32()
        .unwrap()
        .iter()
        .collect();
    let by = text("scored_down_by");
    let reasons = text("abstain_reason");
    let sets = text("label_set");
    let (p_good, p_bad) = (float("p_good"), float("p_bad"));
    let (good_stratum, bad_stratum) = (text("good_stratum"), text("bad_stratum"));
    (0..frame.height())
        .map(|row| Row {
            text: texts[row].clone().expect("no text is null"),
            scorer: scorers[row].clone().expect("no scorer is null"),
            ratio: ratios[row],
            abstained: abstained[row].expect("no flag is null"),
            list: lists[row].clone().expect("no list is null"),
            rank: ranks[row],
            scored_down_by: by[row].clone(),
            abstain_reason: reasons[row].clone(),
            label_set: sets[row].clone(),
            p_good: p_good[row],
            p_bad: p_bad[row],
            good_stratum: good_stratum[row].clone(),
            bad_stratum: bad_stratum[row].clone(),
        })
        .collect()
}

/// A calibration on synthetic ratios. The groups `/a` and `/b` hold enough logs of each
/// label for lists of their own, `/c` only for good, and logs without a group or of
/// another group use the pooled lists. In `/a` the labels lie far apart (ratios between
/// them are unlike either), in `/b` they overlap (ratios between them are uncertain).
pub(super) fn synthetic_calibrator(revision: &str) -> ConformalCalibrator {
    let mut draws = Draws(1_010);
    let mut points = Vec::new();
    for (group, good, bad, apart) in [
        (Some("/a"), 150, 150, 0.25),
        (Some("/b"), 150, 150, 0.08),
        (Some("/c"), 150, 20, 0.2),
        (None, 60, 60, 0.2),
    ] {
        for (label, count, centre) in [
            (Label::Good, good, 0.5 - apart),
            (Label::Bad, bad, 0.5 + apart),
        ] {
            for _ in 0..count {
                points.push(CalibrationPoint {
                    ratio: draws.ratio(centre, 0.12),
                    label,
                    group: group.map(str::to_owned),
                });
            }
        }
    }
    ConformalCalibrator::fit_with(
        &points_frame(&points).unwrap(),
        ScorerKind::Baseline,
        revision,
        &CalibrationSettings { min_per_group: 100 },
        &budget(),
    )
    .expect("the synthetic points calibrate")
}
