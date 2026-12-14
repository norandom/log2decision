//! Classification of separable toy data through the different fit entry points.
//! The fixtures cover sparse rows, hashed texts and dense vectors.

use super::*;

// ---------------------------------------------------------------------------------------
// Separable toy data is classified without error.
// ---------------------------------------------------------------------------------------

#[test]
fn separable_sparse_rows_are_classified_without_error() {
    // Positive rows use the features 0 to 2, negative rows the features 3 to 5.
    let mut data: Vec<Entries> = Vec::new();
    let mut labels = Vec::new();
    for step in 0..12u32 {
        let positive = step % 2 == 0;
        let base = if positive { 0 } else { 3 };
        let a = base + step % 3;
        let b = base + (step + 1) % 3;
        let (low, high) = (a.min(b), a.max(b));
        data.push(vec![(low, 0.6), (high, 0.8)]);
        labels.push(positive);
    }
    let matrix = matrix(6, &data);
    let (model, report) =
        LogReg::fit_matrix(&matrix, &labels, &settings(0.01, 200, 1e-6)).expect("the fit runs");
    assert!(report.converged(), "{report:?}");
    assert_eq!(model.dimension(), 6);
    for (entries, label) in data.iter().zip(&labels) {
        let indices: Vec<u32> = entries.iter().map(|(index, _)| *index).collect();
        let values: Vec<f64> = entries.iter().map(|(_, value)| *value).collect();
        let probability = model.probability_entries(&indices, &values).unwrap();
        assert!((0.0..=1.0).contains(&probability));
        assert_eq!(probability > 0.5, *label, "row {entries:?}: {probability}");
    }
}

#[test]
fn separable_hashed_texts_are_classified_without_error() {
    let hasher = CharHasher::default();
    let good = [
        "GET /shop/list.jsp?page=1",
        "GET /shop/list.jsp?page=2",
        "GET /shop/item.jsp?id=17",
        "POST /shop/cart.jsp\nid=17&count=2",
        "GET /shop/item.jsp?id=204",
        "POST /shop/login.jsp\nuser=anna&pwd=secret",
    ];
    let bad = [
        "GET /shop/item.jsp?id=17' OR '1'='1",
        "GET /shop/list.jsp?page=<script>alert(1)</script>",
        "POST /shop/login.jsp\nuser=admin'--&pwd=x",
        "GET /shop/item.jsp?id=../../../../etc/passwd",
        "POST /shop/cart.jsp\nid=17;DROP TABLE users&count=2",
        "GET /shop/list.jsp?page=1 UNION SELECT pwd FROM users",
    ];
    let rows: Vec<SparseRow> = good.iter().chain(&bad).map(|t| hasher.row(t)).collect();
    let labels: Vec<bool> = (0..rows.len()).map(|i| i >= good.len()).collect();
    let (model, _) = LogReg::fit_sparse(
        &rows,
        hasher.dimension(),
        &labels,
        &settings(0.01, 200, 1e-6),
    )
    .expect("the fit runs");
    assert_eq!(model.dimension(), 65_536);
    for (row, label) in rows.iter().zip(&labels) {
        let probability = model.probability_sparse(row).unwrap();
        assert_eq!(probability > 0.5, *label);
    }
}

#[test]
fn separable_dense_rows_are_classified_without_error() {
    // Positive exactly when x0 + x1 > 3: needs the intercept.
    let mut rows: Vec<[f64; 2]> = Vec::new();
    let mut labels = Vec::new();
    for a in 0..6 {
        for b in 0..6 {
            if a + b == 3 {
                continue;
            }
            rows.push([f64::from(a), f64::from(b)]);
            labels.push(a + b > 3);
        }
    }
    let (model, report) =
        LogReg::fit_dense(&rows, &labels, &settings(0.001, 500, 1e-6)).expect("the fit runs");
    assert!(report.converged(), "{report:?}");
    assert!(model.bias() < 0.0, "the boundary is off the origin");
    for (row, label) in rows.iter().zip(&labels) {
        assert_eq!(model.probability_dense(row).unwrap() > 0.5, *label);
    }
}

#[test]
fn separable_dense_single_precision_vectors_are_classified_without_error() {
    // Two shifted clouds of 128-dimension vectors, as the separability measure passes them.
    let mut sequence = Sequence(77);
    let mut rows: Vec<Vec<f32>> = Vec::new();
    let mut labels = Vec::new();
    for row in 0..120 {
        let positive = row % 3 == 0;
        let shift = if positive { 0.75 } else { -0.75 };
        rows.push(
            (0..128)
                .map(|column| {
                    let centre = if column % 2 == 0 { shift } else { -shift };
                    (centre + 0.5 * sequence.next_signed()) as f32
                })
                .collect(),
        );
        labels.push(positive);
    }
    let (model, _) =
        LogReg::fit_dense(&rows, &labels, &LogRegSettings::default()).expect("the fit runs");
    assert_eq!(model.dimension(), 128);
    for (row, label) in rows.iter().zip(&labels) {
        assert_eq!(model.probability_dense(row).unwrap() > 0.5, *label);
    }
    // Slices of rows are accepted as well.
    let slices: Vec<&[f32]> = rows.iter().map(Vec::as_slice).collect();
    let (again, _) = LogReg::fit_dense(&slices, &labels, &LogRegSettings::default()).unwrap();
    assert_eq!(bits(&again), bits(&model));
}
