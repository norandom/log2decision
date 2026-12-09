//! Section Memory (12.5), with its banner: a fit above the memory limit is refused with
//! estimate and limit, a fit without a budget gives the same model, the estimate is
//! exact in its entries for a small set, and a sample that underestimates is corrected
//! before the matrix grows; with `misleading_frame`, used by the last test only.

use super::*;

// ---------------------------------------------------------------------------------------
// Memory (12.5)
// ---------------------------------------------------------------------------------------

#[test]
fn a_fit_above_the_memory_limit_is_refused_with_estimate_and_limit() {
    let (logs, _) = fixture();
    let settings = BaselineSettings::default();
    let estimate = fitted().fit_report().estimated_bytes;
    // The feature matrix, and above all 48 vectors of 65,537 doubles.
    assert!(estimate > 48 * 65_537 * 8, "{estimate}");
    assert!(estimate < 64 * 1024 * 1024, "{estimate}");

    // One byte less than the estimate is left of the limit: refused.
    let limit = PROCESS_BASELINE_BYTES + estimate - 1;
    let error = BaselineScorer::fit_with(logs, &[], &settings, &budget_with_limit(Some(limit)))
        .unwrap_err();
    assert!(
        matches!(error, FitError::Memory(L2dError::Refused { .. })),
        "{error:?}"
    );
    let reason = refusal(error);
    assert!(reason.contains("fitting the baseline scorer"), "{reason}");
    assert!(
        reason.contains(&format!("({estimate} bytes)")),
        "estimate missing: {reason}"
    );
    assert!(
        reason.contains(&format!("({limit} bytes)")),
        "limit missing: {reason}"
    );
    assert!(reason.contains("nothing was loaded"), "{reason}");

    // Exactly the estimate is left: accepted, with the same model.
    let limit = PROCESS_BASELINE_BYTES + estimate;
    let scorer =
        BaselineScorer::fit_with(logs, &[], &settings, &budget_with_limit(Some(limit))).unwrap();
    assert_eq!(scorer.revision(), fitted().revision());
    assert_eq!(scorer.fit_report().estimated_bytes, estimate);
}

#[test]
fn the_fit_without_a_budget_observes_the_host_and_gives_the_same_model() {
    let (logs, summary) = fixture();
    let scorer = BaselineScorer::fit(logs, std::slice::from_ref(summary), &small())
        .expect("the host has room for a fixture fit");
    assert_eq!(&scorer, fitted_small());
}

#[test]
fn the_memory_estimate_is_exact_in_its_entries_for_a_small_set() {
    // Up to ESTIMATE_SAMPLE_ROWS labelled rows the sample is every row.
    let report = fitted().fit_report();
    assert!((report.rows as usize) <= ESTIMATE_SAMPLE_ROWS);
    let (logs, _) = fixture();
    let longest = logs
        .records()
        .filter(|r| r.label != Label::Unknown)
        .map(|r| r.text.len() as u64)
        .max()
        .unwrap();
    let expected = report.stored_entries * 12
        + (report.rows + 1) * 8
        + report.rows
        + 48 * 65_537 * 8
        + 6 * report.rows * 8
        + longest * 3 * 40
        + report.rows * 16;
    assert_eq!(report.estimated_bytes, expected);
}

/// A frame whose sampled rows say little about the others: with twice as many labelled
/// rows as the sample, the sample is every second row, and those are the sparse ones.
fn misleading_frame() -> LogsFrame {
    let rows = 2 * ESTIMATE_SAMPLE_ROWS;
    let mut state: u32 = 7;
    let mut records = Vec::with_capacity(rows);
    for index in 0..rows {
        let label = if index % 4 < 2 {
            Label::Good
        } else {
            Label::Bad
        };
        let text = if index % 2 == 0 {
            // One byte repeated: three entries, whatever the length.
            format!("{index:05}{}", "a".repeat(400))
        } else {
            let mut text = format!("{index:05}");
            for _ in 0..60 {
                state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                let byte = 0x21 + ((state >> 16) % 90) as u8;
                text.push(char::from(byte));
            }
            if label == Label::Bad {
                text.push_str("' OR '1'='1");
            }
            text
        };
        records.push(record(text, label));
    }
    LogsFrame::from_records(&records).unwrap()
}

#[test]
fn a_sample_that_underestimates_is_corrected_before_the_matrix_grows() {
    let logs = misleading_frame();
    let settings = BaselineSettings {
        buckets: 1_024,
        max_iter: 20,
        ..BaselineSettings::default()
    };
    let scorer = fit(&logs, &settings);
    let report = scorer.fit_report();
    assert_eq!(report.rows as usize, 2 * ESTIMATE_SAMPLE_ROWS);

    // What the sample alone would have given: far fewer entries than the rows have.
    let hasher = CharHasher::new(settings.hashing()).unwrap();
    let texts = texts_of(&logs);
    let sampled: u64 = texts
        .iter()
        .step_by(2)
        .map(|t| hasher.row(t).len() as u64)
        .sum();
    let sampled_bytes: u64 = texts.iter().step_by(2).map(|t| t.len() as u64).sum();
    let all_bytes: u64 = texts.iter().map(|t| t.len() as u64).sum();
    let first_guess =
        (sampled as f64 / sampled_bytes as f64 * all_bytes as f64 * 1.25).ceil() as u64;
    assert!(
        first_guess * 4 < report.stored_entries,
        "{first_guess} vs {}",
        report.stored_entries
    );

    // The reported estimate covers the real entries and the entries moved while growing.
    let fixed = (report.rows + 1) * 8 + report.rows + 48 * 1_025 * 8 + 6 * report.rows * 8;
    assert!(
        report.estimated_bytes >= report.stored_entries * 12 + first_guess * 12 + fixed,
        "{report:?}"
    );

    // The second check is a real check: a limit that admits the first estimate but not
    // the corrected one refuses the fit.
    let limit = PROCESS_BASELINE_BYTES + report.estimated_bytes - 1;
    let error = BaselineScorer::fit_with(&logs, &[], &settings, &budget_with_limit(Some(limit)))
        .unwrap_err();
    let reason = refusal(error);
    assert!(
        reason.contains(&format!("({} bytes)", report.estimated_bytes)),
        "{reason}"
    );
}
