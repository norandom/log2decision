//! Stable rows for long texts and across two child processes.
//! The Bit-identical rows across processes banner is in `main.rs` with the probe.

use super::*;

#[test]
fn a_long_text_gives_a_stable_unit_row() {
    let text = long_text();
    assert!(text.len() >= 200_000);
    for routing in [RoutingMode::Keep, RoutingMode::Strip, RoutingMode::Isolate] {
        let hasher = hasher(routing);
        let first = hasher.row(&text);
        let second = hasher.row(&text);
        assert!(first.len() > 1_000);
        assert_eq!(first.indices(), second.indices());
        assert_eq!(bits(&first), bits(&second));
        assert!((squared_norm(&first) - 1.0).abs() < 1e-12);
    }
}

fn rows_of_a_child_process() -> Vec<String> {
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
fn rows_are_bit_identical_across_processes() {
    let own = probe_lines();
    assert_eq!(own.len(), 3 * sample_texts().len());
    // The rows carry content: most lines hold at least one entry.
    assert!(own.iter().filter(|line| line.contains(':')).count() >= 30);
    for run in ["first", "second"] {
        let child = rows_of_a_child_process();
        assert_eq!(child.len(), own.len(), "{run} child process: line count");
        // Compared line by line so a failure names the row instead of printing all rows.
        for (position, (theirs, ours)) in child.iter().zip(&own).enumerate() {
            assert!(
                theirs == ours,
                "{run} child process differs from this process in line {position}"
            );
        }
    }
}
