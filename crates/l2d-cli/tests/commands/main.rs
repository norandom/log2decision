//! The wired commands of task 1.11, run as the built binary against the mini fixture in
//! a temporary project: `l2d ingest`, `l2d baseline fit`, `l2d baseline score`,
//! `l2d calibrate`, `l2d triage`.
//!
//! Requirements 1.1, 1.2, 1.6, 2.1, 2.2, 6.4 to 6.6, 10.3 to 10.7, 11.1, 11.5 to 11.7,
//! 11.9, 11.10, 12.2, 12.3, 12.6, 12.8.

#[path = "../support/mod.rs"]
mod support;

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::sync::atomic::{AtomicU32, Ordering};

use serde_json::Value;

mod analyst_errors;
mod baseline;
mod calibration;
mod ingest;
mod memory;
mod triage;
mod triage_errors;

const NOTE: &str = "The error rate holds only for logs that resemble the calibration logs";

// --- Helpers -------------------------------------------------------------------------------

fn fixture_path() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("..")
        .join("tests")
        .join("fixtures")
        .join("mini-labelled.csv")
}

/// A temporary project root with the fixture cut into three files, removed when dropped.
struct Project {
    root: PathBuf,
}

impl Project {
    fn new(name: &str) -> Self {
        static NEXT: AtomicU32 = AtomicU32::new(0);
        let root = std::env::temp_dir().join(format!(
            "l2d-cli-{}-{}-{name}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(root.join("in")).unwrap();
        let project = Self { root };
        // Data row i (from 1) goes to part i mod 3: 1 fit, 2 calibration, 0 triage.
        let fixture = std::fs::read_to_string(fixture_path()).unwrap();
        let mut lines = fixture.lines();
        let header = lines.next().unwrap();
        let mut parts = [
            vec![header.to_string()],
            vec![header.to_string()],
            vec![header.to_string()],
        ];
        for (index, line) in lines.enumerate() {
            // The group key becomes the method alone (GET, POST): two groups, large
            // enough for lists of their own in a third of the fixture. The malformed
            // row keeps its two fields.
            let line = match line.rsplit_once(',') {
                Some((head, group)) => {
                    format!("{head},{}", group.split(' ').next().unwrap_or(group))
                }
                None => line.to_string(),
            };
            parts[(index + 1) % 3].push(line);
        }
        let [triage, fit, calibration] = parts;
        project.write("fit.csv", &fit);
        project.write("calibration.csv", &calibration);
        project.write("triage.csv", &triage);
        project
    }

    fn write(&self, name: &str, lines: &[String]) -> PathBuf {
        let path = self.input(name);
        std::fs::write(&path, lines.join("\n") + "\n").unwrap();
        path
    }

    /// A file outside the project's data directory, given to the tool as a path.
    fn input(&self, name: &str) -> PathBuf {
        self.root.join("in").join(name)
    }

    fn arg(&self, name: &str) -> String {
        self.input(name).to_string_lossy().into_owned()
    }

    fn project(&self) -> PathBuf {
        self.root.join("project")
    }

    fn run(&self, args: &[&str]) -> Output {
        std::fs::create_dir_all(self.project()).unwrap();
        Command::new(env!("CARGO_BIN_EXE_l2d"))
            .arg("--project")
            .arg(self.project())
            .args(args)
            .output()
            .expect("the l2d binary runs")
    }

    /// Runs a command that must succeed with `--json` and returns its document.
    fn json(&self, args: &[&str]) -> Value {
        let mut all = vec!["--json"];
        all.extend_from_slice(args);
        let output = self.run(&all);
        assert_eq!(
            output.status.code(),
            Some(0),
            "l2d {}: {}",
            args.join(" "),
            stderr(&output)
        );
        assert_eq!(stderr(&output), "", "l2d {}", args.join(" "));
        let out = stdout(&output);
        assert!(out.ends_with('\n'));
        serde_json::from_str(&out)
            .unwrap_or_else(|error| panic!("l2d {}: {error}: {out}", args.join(" ")))
    }

    /// Runs a command that must succeed and returns its text output.
    fn text(&self, args: &[&str]) -> String {
        let output = self.run(args);
        assert_eq!(
            output.status.code(),
            Some(0),
            "l2d {}: {}",
            args.join(" "),
            stderr(&output)
        );
        assert_eq!(stderr(&output), "", "l2d {}", args.join(" "));
        stdout(&output)
    }

    /// Runs a command that must fail with `code` and returns its one line of
    /// diagnostics. Nothing may be printed on standard output.
    fn fails(&self, args: &[&str], code: i32) -> String {
        let output = self.run(args);
        assert_eq!(
            output.status.code(),
            Some(code),
            "l2d {}: {}{}",
            args.join(" "),
            stdout(&output),
            stderr(&output)
        );
        assert_eq!(stdout(&output), "", "l2d {}", args.join(" "));
        let err = stderr(&output);
        let lines: Vec<&str> = err.lines().collect();
        assert_eq!(lines.len(), 1, "one line states what failed: {err:?}");
        assert!(lines[0].starts_with("error: "), "{err}");
        lines[0].to_string()
    }

    /// Fits the baseline `base` on the fit part (keep mode, small feature space).
    fn fit(&self) -> Value {
        let fit = self.arg("fit.csv");
        self.json(&[
            "baseline",
            "fit",
            "--input",
            &fit,
            "--group-column",
            "group",
            "--name",
            "base",
            "--buckets",
            "1024",
        ])
    }

    /// Calibrates `base` on the calibration part as `cal`.
    fn calibrate(&self) -> Value {
        let calibration = self.arg("calibration.csv");
        self.json(&[
            "calibrate",
            "--input",
            &calibration,
            "--group-column",
            "group",
            "--baseline",
            "base",
            "--name",
            "cal",
            "--min-per-group",
            "10",
            "--error-rate",
            "0.1",
        ])
    }
}

impl Drop for Project {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.root);
    }
}

fn stdout(output: &Output) -> String {
    String::from_utf8(output.stdout.clone()).expect("stdout is UTF-8")
}

fn stderr(output: &Output) -> String {
    support::diagnostics(output)
}

fn rows<'a>(value: &'a Value, key: &str) -> &'a Vec<Value> {
    value[key]
        .as_array()
        .unwrap_or_else(|| panic!("`{key}` is a list in {value}"))
}

fn count(value: &Value) -> u64 {
    value
        .as_u64()
        .unwrap_or_else(|| panic!("a count, got {value}"))
}

/// Every file below `dir`, relative to it, with forward slashes.
fn files_below(dir: &Path) -> BTreeSet<String> {
    let mut found = BTreeSet::new();
    let mut pending = vec![dir.to_path_buf()];
    while let Some(next) = pending.pop() {
        for entry in std::fs::read_dir(&next).unwrap() {
            let path = entry.unwrap().path();
            if path.is_dir() {
                pending.push(path);
            } else {
                found.insert(
                    path.strip_prefix(dir)
                        .unwrap()
                        .to_string_lossy()
                        .replace('\\', "/"),
                );
            }
        }
    }
    found
}
