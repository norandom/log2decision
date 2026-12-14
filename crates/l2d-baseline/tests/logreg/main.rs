//! Deterministic L2-penalized logistic regression (task 1.6; requirements 2.1, 2.4, 2.7).
//!
//! The objective pinned by these tests, for weights `w`, bias `b`, rows `x_i` and signs
//! `s_i` (`+1` for a positive row, `-1` for a negative one):
//!
//! ```text
//! F(w, b) = sum_i ln(1 + exp(-s_i * (x_i . w + b))) + (l2 / 2) * ||w||^2
//! ```
//!
//! The loss is a sum over rows, not a mean, and the bias is not penalized.

use std::collections::BTreeSet;
use std::process::Command;
use std::time::Instant;

use l2d_baseline::hashing::{CharHasher, HashingSettings, RoutingMode, SparseRow};
use l2d_baseline::logreg::{
    FitReport, LogReg, LogRegError, LogRegSettings, SparseMatrix, Termination,
};

// `process_probe` keeps its root path for the `--exact` call in
// `processes::models_of_a_child_process`.
mod convergence;
mod determinism;
mod processes;
mod refusals;
mod scale;
mod scoring;
mod separable;

// ---------------------------------------------------------------------------------------
// Helpers.
// ---------------------------------------------------------------------------------------

/// A fixed linear congruential sequence: varied numbers without randomness.
struct Sequence(u64);

impl Sequence {
    fn next_u32(&mut self) -> u32 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (self.0 >> 33) as u32
    }

    /// A value in `[-1, 1)`.
    fn next_signed(&mut self) -> f64 {
        f64::from(self.next_u32() % 2_000_001) / 1_000_000.0 - 1.0
    }
}

fn sigmoid(z: f64) -> f64 {
    1.0 / (1.0 + (-z).exp())
}

fn settings(l2: f64, max_iter: u32, tolerance: f64) -> LogRegSettings {
    LogRegSettings {
        l2,
        max_iter,
        tolerance,
    }
}

fn bits(model: &LogReg) -> Vec<u64> {
    let mut bits: Vec<u64> = model.weights().iter().map(|w| w.to_bits()).collect();
    bits.push(model.bias().to_bits());
    bits
}

type Entries = Vec<(u32, f64)>;

/// A noisy two-class problem: `rows` sparse rows with `per_row` entries each. The labels
/// follow a fixed weight vector, with a tenth of them flipped, so the classes overlap and
/// the optimum is finite and not trivial.
fn noisy_problem(
    rows: usize,
    dimension: u32,
    per_row: usize,
    seed: u64,
) -> (Vec<Entries>, Vec<bool>) {
    let mut sequence = Sequence(seed);
    let truth: Vec<f64> = (0..dimension).map(|_| sequence.next_signed()).collect();
    let mut data = Vec::with_capacity(rows);
    let mut labels = Vec::with_capacity(rows);
    for row in 0..rows {
        let mut indices = BTreeSet::new();
        while indices.len() < per_row {
            indices.insert(sequence.next_u32() % dimension);
        }
        let entries: Entries = indices
            .into_iter()
            .map(|index| {
                let value = sequence.next_signed();
                (index, if value == 0.0 { 0.5 } else { value })
            })
            .collect();
        let margin: f64 = entries
            .iter()
            .map(|(index, value)| value * truth[*index as usize])
            .sum();
        let flipped = row % 10 == 3;
        labels.push((margin > 0.0) != flipped);
        data.push(entries);
    }
    assert!(labels.iter().any(|label| *label) && labels.iter().any(|label| !*label));
    (data, labels)
}

fn matrix(dimension: u32, data: &[Entries]) -> SparseMatrix {
    let mut matrix = SparseMatrix::new(dimension);
    for entries in data {
        let indices: Vec<u32> = entries.iter().map(|(index, _)| *index).collect();
        let values: Vec<f64> = entries.iter().map(|(_, value)| *value).collect();
        matrix.push_row(&indices, &values).expect("a valid row");
    }
    matrix
}

fn densified(dimension: u32, data: &[Entries]) -> Vec<Vec<f64>> {
    data.iter()
        .map(|entries| {
            let mut row = vec![0.0; dimension as usize];
            for (index, value) in entries {
                row[*index as usize] = *value;
            }
            row
        })
        .collect()
}

fn max_difference(a: &LogReg, b: &LogReg) -> f64 {
    assert_eq!(a.dimension(), b.dimension());
    a.weights()
        .iter()
        .zip(b.weights())
        .map(|(x, y)| (x - y).abs())
        .fold((a.bias() - b.bias()).abs(), f64::max)
}

// ---------------------------------------------------------------------------------------
// Bit-identical weights across processes.
// ---------------------------------------------------------------------------------------

const PROBE_VARIABLE: &str = "L2D_BASELINE_LOGREG_PROBE";
const PROBE_MARKER: &str = "L2D_LOGREG_MODEL ";

fn probe_texts() -> (Vec<String>, Vec<bool>) {
    let mut sequence = Sequence(21);
    let mut texts = Vec::new();
    let mut labels = Vec::new();
    for row in 0..160 {
        let bad = row % 4 == 1;
        let mut text = String::from("GET http://localhost:8080/shop/item.jsp?id=");
        for _ in 0..40 {
            text.push(char::from(b'a' + (sequence.next_u32() % 26) as u8));
        }
        if bad {
            text.push_str(["' OR '1'='1", "<script>", "../../etc"][row % 3]);
        }
        // Some good rows carry a fragment too, so the classes overlap.
        if row % 16 == 0 {
            text.push_str("<script>");
        }
        texts.push(text);
        labels.push(bad);
    }
    (texts, labels)
}

/// Fitted models as text: the bit patterns of every non-zero weight and of the bias.
fn probe_lines() -> Vec<String> {
    let (texts, labels) = probe_texts();
    let mut lines = Vec::new();
    for routing in [RoutingMode::Keep, RoutingMode::Isolate] {
        let hasher = CharHasher::new(HashingSettings {
            routing,
            ..HashingSettings::default()
        })
        .unwrap();
        let rows: Vec<SparseRow> = texts.iter().map(|text| hasher.row(text)).collect();
        let (model, report) = LogReg::fit_sparse(
            &rows,
            hasher.dimension(),
            &labels,
            &LogRegSettings::default(),
        )
        .unwrap();
        let weights: Vec<String> = model
            .weights()
            .iter()
            .enumerate()
            .filter(|(_, w)| **w != 0.0)
            .map(|(index, w)| format!("{index:x}:{:016x}", w.to_bits()))
            .collect();
        lines.push(format!(
            "{routing:?} iterations={} bias={:016x} objective={:016x} [{}]",
            report.iterations,
            model.bias().to_bits(),
            report.objective.to_bits(),
            weights.join(",")
        ));
    }
    let (data, labels) = noisy_problem(150, 128, 128, 22);
    let (model, report) =
        LogReg::fit_dense(&densified(128, &data), &labels, &settings(2.0, 50, 1e-6)).unwrap();
    let weights: Vec<String> = bits(&model).iter().map(|b| format!("{b:016x}")).collect();
    lines.push(format!(
        "dense iterations={} [{}]",
        report.iterations,
        weights.join(",")
    ));
    lines
}

/// Prints the probe models when started as a child of
/// `processes::weights_are_bit_identical_across_processes`; does nothing in a normal test run.
#[test]
fn process_probe() {
    if std::env::var_os(PROBE_VARIABLE).is_none() {
        return;
    }
    println!();
    for line in probe_lines() {
        println!("{PROBE_MARKER}{line}");
    }
}
