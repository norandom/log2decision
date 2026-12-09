//! Three of the four tests of section Determinism (2.4), whose banner is in `main.rs`
//! above `process_probe`, with `fits_of_a_child_process`, which only the last test
//! names: two fits give bit-equal weights, ratios and revision, the row order is part
//! of the input, and the fits are bit-identical across processes.

use super::*;

#[test]
fn a_second_fit_gives_bit_equal_weights_ratios_and_revision() {
    let (logs, summary) = fixture();
    let first = fitted_small();
    let second =
        BaselineScorer::fit_with(logs, std::slice::from_ref(summary), &small(), &budget()).unwrap();
    assert_eq!(weight_bits(first), weight_bits(&second));
    assert_eq!(first.revision(), second.revision());
    let texts = texts_of(logs);
    assert_eq!(ratio_bits(first, &texts), ratio_bits(&second, &texts));
    assert_eq!(*first, second);
}

#[test]
fn row_order_is_part_of_the_input() {
    let (logs, _) = fixture();
    let mut reversed = logs.to_records();
    reversed.reverse();
    let other = fit(&LogsFrame::from_records(&reversed).unwrap(), &small());
    // The same optimum up to rounding, but not the same bits.
    assert_ne!(other.revision(), fitted_small().revision());
    for text in texts_of(logs) {
        let difference = (other.ratio(&text) - fitted_small().ratio(&text)).abs();
        assert!(difference < 1e-3, "{difference} for {text:?}");
    }
}

fn fits_of_a_child_process() -> Vec<String> {
    let binary = std::env::current_exe().expect("the test binary has a path");
    let output = Command::new(binary)
        .args([
            "process_probe",
            "--exact",
            "--nocapture",
            "--test-threads=1",
        ])
        .env(PROBE_VARIABLE, "1")
        .output()
        .expect("the test binary starts a second time");
    assert!(output.status.success(), "child failed: {output:?}");
    String::from_utf8(output.stdout)
        .expect("probe output is text")
        .lines()
        .filter_map(|line| {
            line.find(PROBE_MARKER)
                .map(|at| line[at + PROBE_MARKER.len()..].trim_end().to_string())
        })
        .collect()
}

#[test]
fn fits_are_bit_identical_across_processes() {
    let own = probe_lines();
    assert_eq!(own.len(), 2);
    assert!(own.iter().all(|line| line.matches(',').count() > 300));
    for run in ["first", "second"] {
        let child = fits_of_a_child_process();
        assert_eq!(child.len(), own.len(), "{run} child process: line count");
        for (position, (theirs, ours)) in child.iter().zip(&own).enumerate() {
            assert!(
                theirs == ours,
                "{run} child process differs from this process in fit {position}"
            );
        }
    }
}
