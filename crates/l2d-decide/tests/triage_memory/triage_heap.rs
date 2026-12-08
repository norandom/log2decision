//! Sections The heap triage takes against what it holds and asks for, and Evidence in
//! words, with their banners and with `synthetic_logs` and `Wordy`, which only these
//! use. The first section's `asked` and `settings` are in `main.rs`.

use super::*;

// ---------------------------------------------------------------------------------------
// The heap triage takes against what it holds and asks for (requirement 12.9)
// ---------------------------------------------------------------------------------------

/// Synthetic request lines: half good around `/shop`, half bad with an injected piece,
/// in three groups.
fn synthetic_logs(count: usize, seed: &str) -> LogsFrame {
    let records: Vec<LogRecord> = (0..count)
        .map(|index| {
            let bad = index % 2 == 1;
            let group = format!("/shop/{}", index % 3);
            let noise = fnv(&format!("{seed}-{index}"));
            let text = if bad {
                format!(
                    "GET {group}?id={noise}&q=%27+OR+1%3D1--+{index}&cmd=..%2F..%2Fetc%2Fpasswd"
                )
            } else {
                format!(
                    "GET {group}?id={noise}&page={}&lang=es&item={index}",
                    noise % 40
                )
            };
            LogRecord {
                text,
                label: if bad { Label::Bad } else { Label::Good },
                group: Some(group),
                first_position: index as u64 + 1,
                occurrences: 1,
            }
        })
        .collect();
    LogsFrame::from_records(&records).unwrap()
}

#[test]
fn the_heap_triage_takes_stays_within_what_it_holds_and_its_batches() {
    let _one = ONE_AT_A_TIME
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    let small = BaselineSettings {
        buckets: 4_096,
        ..BaselineSettings::default()
    };
    let mut scorer =
        BaselineScorer::fit_with(&synthetic_logs(600, "fit"), &[], &small, &budget_of(None))
            .expect("the synthetic logs fit");
    let calibrator = ConformalCalibrator::fit_scorer(
        &mut scorer,
        &synthetic_logs(900, "calibrate"),
        &CalibrationSettings { min_per_group: 100 },
        &budget_of(None),
    )
    .expect("the synthetic logs calibrate");
    let logs = synthetic_logs(20_000, "triage");

    let mut reference: Option<TriageResult> = None;
    for (with_calibration, batch_rows) in [
        (false, None),
        (false, Some(1_024)),
        (true, None),
        (true, Some(1_024)),
        (true, Some(1)),
    ] {
        let settings = settings(with_calibration.then_some(&calibrator), 0.05, Some(500));
        let mut budget = budget_of(batch_rows);
        let (result, heap) =
            measure(|| triage_with(&logs, &mut [&mut scorer], &settings, &mut budget));
        let result = result.expect("the logs are triaged");
        let asked = asked(&result, logs.len());
        println!(
            "L2D_TRIAGE_HEAP calibration={with_calibration} batch_rows={batch_rows:?}: \
             peak={} kept={} asked={asked} ({:.2} of asked) held={} bytes_per_row={}",
            heap.peak,
            heap.kept,
            heap.peak as f64 / asked as f64,
            result.held_bytes(),
            result.plan().bytes_per_row,
        );
        assert!(
            heap.peak <= asked,
            "triage took {} bytes of heap at its peak, above the {asked} it asked for",
            heap.peak
        );
        // The same result whatever the batch size (requirement 12.6).
        match &reference {
            Some(first) if first.calibration().is_some() == with_calibration => {
                assert!(result.frame().equals_missing(first.frame()));
            }
            _ => reference = Some(result),
        }
    }
}

// ---------------------------------------------------------------------------------------
// Evidence in words (review of task 1.10)
// ---------------------------------------------------------------------------------------

/// A scorer under the contract whose evidence is in words: a String column `why` of
/// `width` bytes a row, and with `sparse` a second one that is null on two rows of
/// three. With `abstains` it gives no ratio at all.
struct Wordy {
    width: usize,
    sparse: bool,
    abstains: bool,
}

impl Wordy {
    fn why(&self, text: &str) -> String {
        format!("{:0>width$}", fnv(text), width = self.width)
    }
}

impl Scorer for Wordy {
    fn kind(&self) -> ScorerKind {
        ScorerKind::Baseline
    }

    fn revision(&self) -> &str {
        REVISION
    }

    fn cost(&self, _logs: &LogsFrame) -> ScoringCost {
        // A scores frame of few rows still has a block of 8 KiB for each column of
        // words, and Polars rounds what it reserves; that is the fixed share.
        let columns = 1 + u64::from(self.sparse);
        ScoringCost {
            fixed_bytes: 64 * 1024,
            row_bytes: 64 + columns * (32 + 2 * self.width as u64),
            evidence_row_bytes: columns * (16 + self.width as u64),
            evidence_columns: columns as u32,
        }
    }

    fn score(&mut self, logs: &LogsFrame) -> Result<DataFrame, L2dError> {
        let text = logs.frame().column("text").unwrap().clone();
        let texts: Vec<&str> = text.str().unwrap().iter().flatten().collect();
        let rows = texts.len();
        let ratios: Vec<Option<f32>> = texts
            .iter()
            .map(|text| (!self.abstains).then(|| unit(text) as f32))
            .collect();
        let why: Vec<String> = texts.iter().map(|text| self.why(text)).collect();
        let mut columns = vec![
            text.clone(),
            Column::new("scorer".into(), vec!["baseline"; rows]),
            Column::new("ratio".into(), ratios),
            Column::new("abstained".into(), vec![self.abstains; rows]),
            Column::new("why".into(), why),
        ];
        if self.sparse {
            let seldom: Vec<Option<String>> = texts
                .iter()
                .map(|text| fnv(text).is_multiple_of(3).then(|| self.why(text)))
                .collect();
            columns.push(Column::new("seldom".into(), seldom));
        }
        Ok(DataFrame::new(columns).unwrap())
    }
}

/// The blocking finding of the review: with evidence in words, batches of 2 to 64 rows
/// made triage hold up to fourteen times what it asked, because every batch's column of
/// words brought a block of its own that stayed alive in the stacked frame. The heap
/// must stay within what was asked at every batch size, and the evidence must come
/// through as the scorer gave it.
#[test]
fn evidence_in_words_stays_within_what_triage_asked_at_every_batch_size() {
    let _one = ONE_AT_A_TIME
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    let logs = synthetic_logs(20_000, "words");
    let texts: Vec<String> = logs.records().map(|record| record.text).collect();
    for (width, sparse) in [(13, false), (200, false), (40, true)] {
        let mut scorer = Wordy {
            width,
            sparse,
            abstains: false,
        };
        let mut reference: Option<TriageResult> = None;
        for batch_rows in [
            None,
            Some(1),
            Some(2),
            Some(3),
            Some(7),
            Some(16),
            Some(64),
            Some(1_024),
        ] {
            let settings = settings(None, 0.05, Some(500));
            let mut budget = budget_of(batch_rows);
            let (result, heap) =
                measure(|| triage_with(&logs, &mut [&mut scorer], &settings, &mut budget));
            let result = result.expect("the logs are triaged");
            let asked = asked(&result, logs.len());
            println!(
                "L2D_TRIAGE_WORDS width={width} sparse={sparse} batch_rows={batch_rows:?}: \
                 peak={} kept={} asked={asked} ({:.2} of asked)",
                heap.peak,
                heap.kept,
                heap.peak as f64 / asked as f64,
            );
            assert!(
                heap.peak <= asked,
                "width {width}, batches of {batch_rows:?}: triage took {} bytes of heap at its \
                 peak, above the {asked} it asked for",
                heap.peak
            );
            match &reference {
                Some(first) => assert!(
                    result.frame().equals_missing(first.frame()),
                    "width {width}, batches of {batch_rows:?} give another frame"
                ),
                None => {
                    // The evidence is the scorer's, row for row.
                    let why = result.frame().column("why").unwrap().str().unwrap().clone();
                    assert_eq!(why.null_count(), 0);
                    for (found, text) in why.iter().zip(&texts) {
                        assert_eq!(found, Some(scorer.why(text).as_str()));
                    }
                    if sparse {
                        let seldom = result
                            .frame()
                            .column("seldom")
                            .unwrap()
                            .str()
                            .unwrap()
                            .clone();
                        for (found, text) in seldom.iter().zip(&texts) {
                            let wanted = fnv(text).is_multiple_of(3).then(|| scorer.why(text));
                            assert_eq!(found, wanted.as_deref());
                        }
                    }
                    reference = Some(result);
                }
            }
        }
    }
}

/// The reasons of the abstained list are the longest words triage writes itself
/// (`scorer_abstained`, 16 bytes, is kept outside the 16 bytes a row of its column):
/// a run in which every log is abstained on stays within what was asked.
#[test]
fn a_run_in_which_every_log_is_abstained_on_stays_within_what_triage_asked() {
    let _one = ONE_AT_A_TIME
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    let logs = synthetic_logs(20_000, "abstained");
    let mut scorer = Wordy {
        width: 13,
        sparse: false,
        abstains: true,
    };
    for batch_rows in [None, Some(7)] {
        let settings = settings(None, 0.05, None);
        let mut budget = budget_of(batch_rows);
        let (result, heap) =
            measure(|| triage_with(&logs, &mut [&mut scorer], &settings, &mut budget));
        let result = result.expect("the logs are triaged");
        let asked = asked(&result, logs.len());
        println!(
            "L2D_TRIAGE_ABSTAINED batch_rows={batch_rows:?}: peak={} asked={asked} ({:.2} of \
             asked)",
            heap.peak,
            heap.peak as f64 / asked as f64
        );
        assert_eq!(result.counts().scorer_abstained, 20_000);
        assert!(heap.peak <= asked, "{} above {asked}", heap.peak);
    }
}
