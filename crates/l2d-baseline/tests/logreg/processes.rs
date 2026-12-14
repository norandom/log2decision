//! The comparison test of Bit-identical weights across processes.
//! The section banner and the probe it invokes are in `main.rs`.

use super::*;

fn models_of_a_child_process() -> Vec<String> {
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
fn weights_are_bit_identical_across_processes() {
    let own = probe_lines();
    assert_eq!(own.len(), 3);
    // The models carry content: many non-zero weights each.
    assert!(
        own.iter()
            .all(|line| line.matches(':').count() >= 100 || line.starts_with("dense"))
    );
    for run in ["first", "second"] {
        let child = models_of_a_child_process();
        assert_eq!(child.len(), own.len(), "{run} child process: line count");
        for (position, (theirs, ours)) in child.iter().zip(&own).enumerate() {
            assert!(
                theirs == ours,
                "{run} child process differs from this process in model {position}"
            );
        }
    }
}
