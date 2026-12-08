//! Section HTTP CSIC 2010 (on request), with its banner: the achieved error rate on
//! held-out endpoints, with the helpers only it uses. The section's first helpers
//! (`csic`, `mode_name`, `Outcome`) are in `main.rs`.

use super::*;

// ---------------------------------------------------------------------------------------
// HTTP CSIC 2010 (on request)
// ---------------------------------------------------------------------------------------

/// The decisions of `calibrator` on `logs` (with their ratios) at `error_rate`.
fn judge(
    calibrator: &ConformalCalibrator,
    logs: &[(&LogRecord, f32)],
    error_rate: f32,
) -> (Outcome, Vec<LabelSet>) {
    let mut outcome = Outcome::default();
    let mut sets = Vec::with_capacity(logs.len());
    for (record, ratio) in logs {
        let decision = calibrator
            .predict(*ratio, record.group.as_deref(), error_rate)
            .expect("the error rate is supported");
        let own =
            decision.good_stratum != Stratum::Pooled || decision.bad_stratum != Stratum::Pooled;
        outcome.add(record.label, decision.set, own);
        sets.push(decision.set);
    }
    (outcome, sets)
}

/// `records` with the ratio the scorer gives each.
fn with_ratio<'a>(scorer: &BaselineScorer, records: &[&'a LogRecord]) -> Vec<(&'a LogRecord, f32)> {
    records
        .iter()
        .map(|record| (*record, scorer.ratio(&record.text)))
        .collect()
}

fn mean_ratio(logs: &[(&LogRecord, f32)], label: Label) -> f64 {
    let ratios: Vec<f64> = logs
        .iter()
        .filter(|(record, _)| record.label == label)
        .map(|(_, ratio)| f64::from(*ratio))
        .collect();
    ratios.iter().sum::<f64>() / ratios.len().max(1) as f64
}

/// Where a log goes in one arrangement of the evaluation.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Part {
    Fitting,
    Calibration,
    /// Logs of endpoints the scorer and the calibration have seen other logs of.
    SeenEndpoints,
    /// Logs of the held-out endpoints.
    HeldOutEndpoints,
}

/// Achieved error rate on held-out CSIC endpoints, for two ways of taking the
/// calibration logs and two routing modes of the baseline scorer.
///
/// Three of the eight path groups that hold both labels are held out as test endpoints
/// (the same three as the sanity run of the baseline scorer). Of the other logs:
///
/// - **same endpoints**: every log goes, by a hash of its text, to the fitting part
///   (one half), the calibration part (one quarter) or a test part of seen endpoints
///   (one quarter). The calibration logs are exchangeable with the seen-endpoint test
///   logs, not with the held-out endpoints.
/// - **other endpoints**: two more of the mixed path groups, and every fourth of the
///   single-label groups, are kept from the scorer and used for calibration, so the
///   calibration ratios are ratios on endpoints the scorer has not seen.
#[test]
#[ignore = "CSIC evaluation; run in release mode on request"]
fn csic_achieved_error_rate_on_held_out_endpoints() {
    let _one = ONE_AT_A_TIME
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    let Some((logs, summary)) = csic("csic_achieved_error_rate_on_held_out_endpoints") else {
        return;
    };
    let records: Vec<LogRecord> = logs
        .to_records()
        .into_iter()
        .filter(|record| record.label != Label::Unknown)
        .collect();
    let group_of = |record: &LogRecord| -> String {
        record.group.clone().expect("every CSIC log has a group")
    };

    // Per path group: (good texts, bad texts).
    let mut groups: BTreeMap<String, (u64, u64)> = BTreeMap::new();
    for record in &records {
        let counts = groups.entry(group_of(record)).or_default();
        match record.label {
            Label::Good => counts.0 += 1,
            _ => counts.1 += 1,
        }
    }
    let mixed: Vec<&String> = groups
        .iter()
        .filter(|(_, (good, bad))| *good > 0 && *bad > 0)
        .map(|(group, _)| group)
        .collect();
    assert_eq!(mixed.len(), 8, "path groups with both labels");
    let single: Vec<&String> = groups
        .iter()
        .filter(|(_, (good, bad))| *good == 0 || *bad == 0)
        .map(|(group, _)| group)
        .collect();
    // Every third of the eight mixed groups, in name order, is held out for testing.
    let held: Vec<&String> = mixed.iter().copied().skip(1).step_by(3).collect();
    // For "other endpoints": the first and the fourth mixed group calibrate.
    let calibration_groups: Vec<&String> = [mixed[0], mixed[3]]
        .into_iter()
        .chain(single.iter().copied().skip(2).step_by(4))
        .collect();
    for group in &mixed {
        let (good, bad) = groups[*group];
        println!(
            "L2D_CONFORMAL_CSIC_GROUP {group} good={good} bad={bad} held_out={} \
             calibrates_in_other_endpoints={}",
            held.contains(group),
            calibration_groups.contains(group)
        );
    }

    type Arrangement<'a> = (&'a str, Box<dyn Fn(&LogRecord) -> Part + 'a>);
    let arrangements: [Arrangement<'_>; 2] = [
        (
            "same-endpoints",
            Box::new(|record: &LogRecord| {
                if held.contains(&&group_of(record)) {
                    return Part::HeldOutEndpoints;
                }
                match fnv(&record.text) >> 20 & 3 {
                    0 | 1 => Part::Fitting,
                    2 => Part::Calibration,
                    _ => Part::SeenEndpoints,
                }
            }),
        ),
        (
            "other-endpoints",
            Box::new(|record: &LogRecord| {
                let group = group_of(record);
                if held.contains(&&group) {
                    Part::HeldOutEndpoints
                } else if calibration_groups.contains(&&group) {
                    Part::Calibration
                } else {
                    Part::Fitting
                }
            }),
        ),
    ];

    for (arrangement, part_of) in &arrangements {
        let part = |wanted: Part| -> Vec<&LogRecord> {
            records
                .iter()
                .filter(|record| part_of(record) == wanted)
                .collect()
        };
        let fitting_records = part(Part::Fitting);
        let calibration_records = part(Part::Calibration);
        let seen_records = part(Part::SeenEndpoints);
        let held_records = part(Part::HeldOutEndpoints);
        assert_eq!(
            fitting_records.len()
                + calibration_records.len()
                + seen_records.len()
                + held_records.len(),
            records.len(),
            "every labelled log is in exactly one part"
        );
        // The logs frame holds distinct texts, so the parts share no text.
        let fitting: Vec<LogRecord> = fitting_records.iter().map(|r| (*r).clone()).collect();
        let fitting = LogsFrame::from_records(&fitting).expect("the fitting part is a logs frame");

        for routing in [RoutingMode::Keep, RoutingMode::Strip] {
            let settings = BaselineSettings {
                routing,
                ..BaselineSettings::default()
            };
            let started = Instant::now();
            let scorer = BaselineScorer::fit_with(
                &fitting,
                std::slice::from_ref(&summary),
                &settings,
                &budget(),
            )
            .expect("the fit succeeds");
            let fit_seconds = started.elapsed().as_secs_f64();
            let tag = format!("{arrangement} {}", mode_name(routing));

            // The whole file is a fitting input of this scorer, so calibration through
            // the scorer refuses any part of it; the parts are kept disjoint here.
            let calibration_logs: Vec<LogRecord> =
                calibration_records.iter().map(|r| (*r).clone()).collect();
            let calibration_logs = LogsFrame::from_records(&calibration_logs).unwrap();
            assert_eq!(
                ConformalCalibrator::fit_baseline(
                    &scorer,
                    &calibration_logs,
                    std::slice::from_ref(&summary),
                    &CalibrationSettings::default(),
                    &budget(),
                )
                .unwrap_err(),
                CalibrationError::SameInputAsFitting {
                    content_sha256: summary.content_sha256.clone()
                }
            );

            let calibration = with_ratio(&scorer, &calibration_records);
            let seen = with_ratio(&scorer, &seen_records);
            let held_out = with_ratio(&scorer, &held_records);
            let points: Vec<CalibrationPoint> = calibration
                .iter()
                .map(|(record, ratio)| CalibrationPoint {
                    ratio: *ratio,
                    label: record.label,
                    group: record.group.clone(),
                })
                .collect();
            let points = points_frame(&points).unwrap();
            let started = Instant::now();
            let (calibrator, heap) = measured_calibration(&points, scorer.revision());
            let calibrate_seconds = started.elapsed().as_secs_f64();
            let again = measured_calibration(&points, scorer.revision()).0;
            assert_eq!(again, calibrator, "a second calibration is identical");

            let own_lists = calibrator
                .strata()
                .iter()
                .filter(|count| count.stratum != Stratum::Pooled)
                .count();
            println!(
                "L2D_CONFORMAL_CSIC {tag} fitted_rows={} fit_seconds={fit_seconds:.1} \
                 gradient_converged={} calibration: good={} bad={} group_lists={own_lists} \
                 smallest_supported={:.5} seconds={calibrate_seconds:.3} heap_peak={:.2} MiB \
                 estimate={:.2} MiB",
                scorer.fit_report().rows,
                scorer.gradient_converged(),
                calibrator.good(),
                calibrator.bad(),
                calibrator.smallest_supported(),
                heap as f64 / MIB,
                estimate_of(&points) as f64 / MIB,
            );
            for (name, logs) in [
                ("calibration", &calibration),
                ("seen-endpoints", &seen),
                ("held-out-endpoints", &held_out),
            ] {
                if logs.is_empty() {
                    continue;
                }
                println!(
                    "L2D_CONFORMAL_CSIC {tag} mean ratio on {name}: good {:.3} bad {:.3}",
                    mean_ratio(logs, Label::Good),
                    mean_ratio(logs, Label::Bad)
                );
            }

            for error_rate in [0.05_f32, 0.1, 0.2] {
                let started = Instant::now();
                let (outcome, sets) = judge(&calibrator, &held_out, error_rate);
                let seconds = started.elapsed().as_secs_f64();
                assert_eq!(outcome.logs[0] + outcome.logs[1], held_out.len() as u64);
                assert_eq!(outcome.sets.iter().sum::<u64>(), held_out.len() as u64);
                assert_eq!(
                    outcome.own_list, 0,
                    "held-out endpoints have no list of their own"
                );
                assert_eq!(
                    judge(&calibrator, &held_out, error_rate).1,
                    sets,
                    "repeatable"
                );
                println!(
                    "L2D_CONFORMAL_CSIC {tag} e={error_rate} HELD-OUT ENDPOINTS {} \
                     ({seconds:.2} s)",
                    outcome.line()
                );
                if error_rate == 0.05 {
                    for group in &held {
                        let of_group: Vec<(&LogRecord, f32)> = held_out
                            .iter()
                            .filter(|(record, _)| record.group.as_ref() == Some(*group))
                            .copied()
                            .collect();
                        println!(
                            "L2D_CONFORMAL_CSIC {tag} e={error_rate}   {group}: {}",
                            judge(&calibrator, &of_group, error_rate).0.line()
                        );
                    }
                }
                if !seen.is_empty() {
                    let (outcome, _) = judge(&calibrator, &seen, error_rate);
                    println!(
                        "L2D_CONFORMAL_CSIC {tag} e={error_rate} seen endpoints     {}",
                        outcome.line()
                    );
                    // These logs are exchangeable with the calibration logs, list by
                    // list, so here the chosen rate must be reached. With more than
                    // 2,000 logs per label one standard deviation is below 0.01.
                    for label in [Label::Good, Label::Bad] {
                        assert!(
                            outcome.error(label) <= f64::from(error_rate) + 0.03,
                            "{tag} e={error_rate}: {label:?} logs of seen endpoints miss at {:.4}",
                            outcome.error(label)
                        );
                    }
                }
            }

            // The calibration saves and loads back identically, below a scratch root.
            let scratch = std::env::temp_dir().join(format!(
                "l2d-decide-conformal-csic-{}-{arrangement}-{}",
                std::process::id(),
                mode_name(routing)
            ));
            let _ = std::fs::remove_dir_all(&scratch);
            let dir = calibrator
                .save(&ProjectPaths::new(&scratch), "csic")
                .expect("the calibration saves");
            let loaded = ConformalCalibrator::load(&dir).expect("the calibration loads");
            assert_eq!(loaded, calibrator);
            assert_eq!(
                judge(&loaded, &held_out, 0.05).1,
                judge(&calibrator, &held_out, 0.05).1
            );
            let _ = std::fs::remove_dir_all(&scratch);
        }
    }
}
