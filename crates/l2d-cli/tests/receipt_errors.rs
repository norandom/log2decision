//! A receipt that cannot be reopened ends `l2d mcp --replay` and `l2d tui --receipt`
//! alike: the service's fault code decides the error kind, and so the exit code, on
//! both paths (a malformed handle is invalid input, an unknown receipt is refused).

use std::path::{Path, PathBuf};
use std::process::Output;

use serde_json::Value;

/// A project directory of its own for each case, so that the cases run in parallel.
fn project(name: &str) -> PathBuf {
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR"))
        .join("receipt-errors")
        .join(name);
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("creating the project directory");
    dir
}

fn l2d(project: &Path, args: &[&str]) -> Output {
    std::process::Command::new(env!("CARGO_BIN_EXE_l2d"))
        .arg("--project")
        .arg(project)
        .args(["--memory-limit", "512MB", "--json"])
        .args(args)
        .output()
        .expect("running l2d")
}

/// The exit code and the error envelope `--json` writes as the last line of stdout.
fn failure(output: &Output) -> (Option<i32>, Value) {
    let stdout = String::from_utf8_lossy(&output.stdout);
    let last = stdout.lines().last().unwrap_or_default();
    let envelope: Value = serde_json::from_str(last).unwrap_or_else(|error| {
        panic!(
            "no error envelope ({error}): stdout {stdout:?}, stderr {:?}",
            String::from_utf8_lossy(&output.stderr)
        )
    });
    (output.status.code(), envelope)
}

#[test]
fn replay_and_workbench_end_alike_for_a_receipt_they_cannot_open() {
    let cases = [
        ("malformed", "not a receipt", "invalid_input", 2),
        (
            "unknown",
            "rcpt-0123456789abcdef0123456789abcdef",
            "refused",
            4,
        ),
    ];
    for (name, handle, kind, code) in cases {
        let dir = project(name);
        let replay = failure(&l2d(&dir, &["mcp", "--replay", handle]));
        let reopen = failure(&l2d(&dir, &["tui", "--receipt", handle]));
        for (command, (exit, envelope)) in [("mcp --replay", &replay), ("tui --receipt", &reopen)] {
            assert_eq!(*exit, Some(code), "{command} {handle:?}: {envelope}");
            assert_eq!(
                envelope["error"]["kind"], kind,
                "{command} {handle:?}: {envelope}"
            );
            assert_eq!(
                envelope["error"]["exit_code"], code,
                "{command} {handle:?}: {envelope}"
            );
        }
        let _ = std::fs::remove_dir_all(&dir);
    }
}
