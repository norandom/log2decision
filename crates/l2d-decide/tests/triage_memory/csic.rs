//! Section HTTP CSIC 2010 (on request), with its banner (whose title and rule share a
//! line, as before the split): triage of the CSIC logs measured, with `repository`,
//! which only it uses.

use super::*;

// ---------------------------------------------------------------------------------------
// HTTP CSIC 2010 (on request)// ---------------------------------------------------------------------------------------

fn repository() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("..").join("..")
}

/// Triage of all 25,608 distinct CSIC logs with the baseline scorer, without and with
/// a calibration: time, heap against what was asked, the lists, and the lists of the
/// calibration that were used.
///
/// The scorer is fitted on half of the labelled logs and calibrated on a quarter
/// (split by a hash of the text, so every endpoint is in every part); all logs are
/// then triaged, the fitting and calibration logs among them. This measures triage; it
/// is not an evaluation (that is task 1.12).
#[test]
#[ignore = "CSIC measurement; run in release mode on request"]
fn csic_triage_measured() {
    let _one = ONE_AT_A_TIME
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    let path = match Csic2010Adapter::locate(&ProjectPaths::new(repository()), None) {
        Ok(path) => path,
        Err(error @ L2dError::Missing { .. }) => {
            eprintln!("SKIPPED csic_triage_measured: {error}");
            return;
        }
        Err(other) => panic!("locating the dataset failed: {other:?}"),
    };
    let (logs, _) = Csic2010Adapter::new()
        .read(&path)
        .expect("the dataset is readable");
    let part = |wanted: &[u64]| -> LogsFrame {
        let records: Vec<LogRecord> = logs
            .records()
            .filter(|record| wanted.contains(&(fnv(&record.text) >> 20 & 3)))
            .collect();
        LogsFrame::from_records(&records).unwrap()
    };
    let (fitting, calibration) = (part(&[0, 1]), part(&[2]));
    let host = || MemoryBudget::observe(&MemorySettings::default()).expect("free memory");

    let started = Instant::now();
    let mut scorer = BaselineScorer::fit_with(&fitting, &[], &BaselineSettings::default(), &host())
        .expect("the fitting part fits");
    let fit_seconds = started.elapsed().as_secs_f64();
    let calibrator = ConformalCalibrator::fit_scorer(
        &mut scorer,
        &calibration,
        &CalibrationSettings::default(),
        &host(),
    )
    .expect("the calibration part calibrates");
    let own_lists = calibrator.strata().len() - 2;
    println!(
        "L2D_TRIAGE_CSIC logs={} fitting={} calibration={} (good {} bad {}, {own_lists} lists \
         of groups, keeps {} bytes) fit={fit_seconds:.1}s cost={:?}",
        logs.len(),
        fitting.len(),
        calibration.len(),
        calibrator.good(),
        calibrator.bad(),
        calibrator.held_bytes(),
        scorer.cost(&logs),
    );

    let mut references: [Option<TriageResult>; 2] = [None, None];
    for (name, with_calibration, review_budget, batch_rows) in [
        ("no calibration, no budget", false, None, None),
        ("no calibration, budget 500", false, Some(500), None),
        (
            "no calibration, budget 500, batches of 1,024",
            false,
            Some(500),
            Some(1_024),
        ),
        ("calibration 0.05, no budget", true, None, None),
        ("calibration 0.05, budget 500", true, Some(500), None),
        (
            "calibration 0.05, budget 500, batches of 1,024",
            true,
            Some(500),
            Some(1_024),
        ),
    ] {
        let settings = settings(with_calibration.then_some(&calibrator), 0.05, review_budget);
        let mut budget = MemoryBudget::observe(&MemorySettings {
            max_batch_rows: batch_rows,
            ..MemorySettings::default()
        })
        .expect("free memory");
        let started = Instant::now();
        let (result, heap) =
            measure(|| triage_with(&logs, &mut [&mut scorer], &settings, &mut budget));
        let seconds = started.elapsed().as_secs_f64();
        let result = result.expect("the logs are triaged");
        let asked = asked(&result, logs.len());
        let counts = *result.counts();
        println!(
            "L2D_TRIAGE_CSIC {name}: {seconds:.3}s heap_peak={:.2} MiB kept={:.2} MiB asked={:.2} \
             MiB ({:.2} of asked) held={:.2} MiB batches={}..{} rows",
            heap.peak as f64 / MIB,
            heap.kept as f64 / MIB,
            asked as f64 / MIB,
            heap.peak as f64 / asked as f64,
            result.held_bytes() as f64 / MIB,
            result.plan().min_rows_used,
            result.plan().max_rows_used,
        );
        println!(
            "L2D_TRIAGE_CSIC {name}: review={} scored_down_by_calibration={} \
             scored_down_by_budget={} uncertain={} unlike_calibration={} scorer_abstained={}",
            counts.review,
            counts.scored_down_by_calibration,
            counts.scored_down_by_budget,
            counts.uncertain,
            counts.unlike_calibration,
            counts.scorer_abstained,
        );
        if let Some(used) = result.calibration() {
            println!(
                "L2D_TRIAGE_CSIC {name}: good p-values on a group's list {} and on the pooled \
                 list {}; bad p-values on a group's list {} and on the pooled list {}; sets \
                 good {} bad {} both {} neither {}",
                used.good.group,
                used.good.pooled,
                used.bad.group,
                used.bad.pooled,
                used.set_good,
                used.set_bad,
                used.set_both,
                used.set_neither,
            );
            assert_eq!(used.good.group + used.good.pooled, counts.logs);
            assert_eq!(used.bad.group + used.bad.pooled, counts.logs);
        }
        assert_eq!(counts.logs, 25_608);
        assert_eq!(
            counts.review + counts.scored_down() + counts.abstained(),
            counts.logs,
            "every log is in exactly one list"
        );
        assert_eq!(
            result.review().unwrap().height()
                + result.scored_down().unwrap().height()
                + result.abstained().unwrap().height(),
            logs.len()
        );
        assert!(
            heap.peak <= asked,
            "{name}: triage took {} bytes of heap at its peak, above the {asked} it asked for",
            heap.peak
        );
        // Batches of 1,024 rows give the frame of the run before them.
        let reference = &mut references[usize::from(with_calibration)];
        if batch_rows.is_some() {
            let whole = reference.as_ref().expect("the unbatched run came first");
            assert!(result.frame().equals_missing(whole.frame()), "{name}");
        } else if review_budget.is_some() {
            *reference = Some(result);
        }
    }
}
