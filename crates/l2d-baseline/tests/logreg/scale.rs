//! The ignored scale test using synthetic texts at the size of one CSIC training fold.
//! It reports the fit's time, estimated memory and training accuracy.

use super::*;

// ---------------------------------------------------------------------------------------
// Scale: the size of one training fold of the CSIC baseline (task 1.12).
// ---------------------------------------------------------------------------------------

const SCALE_ROWS: usize = 20_000;

/// Synthetic request texts of about 300 distinct n-grams each. A bad text carries one of
/// a few attack fragments; one good text in fifty carries one too.
fn scale_texts() -> (Vec<String>, Vec<bool>) {
    const FRAGMENTS: [&str; 6] = [
        "' OR '1'='1",
        "<script>alert(1)</script>",
        "../../../etc/passwd",
        "; DROP TABLE users--",
        "%00%27%22",
        " UNION SELECT ",
    ];
    let mut sequence = Sequence(31);
    let mut texts = Vec::with_capacity(SCALE_ROWS);
    let mut labels = Vec::with_capacity(SCALE_ROWS);
    for row in 0..SCALE_ROWS {
        let bad = sequence.next_u32() % 5 < 2;
        let mut text = String::with_capacity(160);
        for _ in 0..110 {
            let byte = 0x20 + (sequence.next_u32() % 95) as u8;
            text.push(if byte == b'?' { '_' } else { char::from(byte) });
        }
        if bad || row % 50 == 7 {
            let fragment = FRAGMENTS[sequence.next_u32() as usize % FRAGMENTS.len()];
            let at = sequence.next_u32() as usize % text.len();
            text.insert_str(at, fragment);
        }
        texts.push(text);
        labels.push(bad);
    }
    (texts, labels)
}

/// Runs on request only, in release mode:
/// `cargo test --release -p l2d-baseline --test logreg -- --ignored --nocapture`
#[test]
#[ignore = "scale test; run in release mode on request"]
fn a_training_fold_of_csic_size_fits_in_reasonable_time_and_memory() {
    let hasher = CharHasher::default();
    let (texts, labels) = scale_texts();
    let rows: Vec<SparseRow> = texts.iter().map(|text| hasher.row(text)).collect();
    let stored: usize = rows.iter().map(SparseRow::len).sum();
    let per_row = stored as f64 / rows.len() as f64;
    assert_eq!(hasher.dimension(), 65_536);
    assert!(
        (250.0..400.0).contains(&per_row),
        "{per_row} entries per row"
    );

    let chosen = LogRegSettings::default();
    let started = Instant::now();
    let (model, report) =
        LogReg::fit_sparse(&rows, hasher.dimension(), &labels, &chosen).expect("the fit runs");
    let elapsed = started.elapsed();

    // What the fit holds besides the caller's rows: the row matrix (4 + 8 bytes per entry,
    // 8 per row) and the solver's vectors (parameters, gradients and a history of ten
    // pairs, here counted generously as forty vectors) plus two per-row vectors.
    let matrix_bytes = stored * 12 + rows.len() * 8;
    let solver_bytes = 40 * (model.dimension() + 1) * 8 + 2 * rows.len() * 8;
    let dense_bytes = rows.len() * model.dimension() * 8;
    println!(
        "L2D_LOGREG_SCALE rows={} dimension={} entries={stored} ({per_row:.1} per row) \
         fit_seconds={:.2} iterations={} termination={:?} objective={:.3} \
         gradient_norm={:.3e} fit_memory_megabytes={:.1} (dense matrix would be {:.1})",
        rows.len(),
        model.dimension(),
        elapsed.as_secs_f64(),
        report.iterations,
        report.termination,
        report.objective,
        report.gradient_norm,
        (matrix_bytes + solver_bytes) as f64 / 1e6,
        dense_bytes as f64 / 1e6,
    );

    assert!(model.weights().iter().all(|w| w.is_finite()) && model.bias().is_finite());
    assert!(report.iterations >= 1 && report.iterations <= u64::from(chosen.max_iter));
    let correct = rows
        .iter()
        .zip(&labels)
        .filter(|(row, label)| (model.probability_sparse(row).unwrap() > 0.5) == **label)
        .count();
    let accuracy = correct as f64 / rows.len() as f64;
    println!("L2D_LOGREG_SCALE training_accuracy={accuracy:.4}");
    assert!(accuracy > 0.9, "training accuracy {accuracy}");
    assert!(
        elapsed.as_secs() < 300,
        "the fit took {elapsed:?}; a fold of this size must stay usable"
    );
}
