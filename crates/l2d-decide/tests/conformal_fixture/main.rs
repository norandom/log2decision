//! The conformal calibration against what task 1.13 produced (task 1.18).
//!
//! Task 1.13 computed its p-values with the crate `conformal-prediction` 2.0.1; task
//! 1.18 replaced the crate with own code. The files below
//! `tests/fixtures/conformal-1.13/` were written by the code of task 1.13, before the
//! crate was removed, and are kept as they were written:
//!
//! - `saved/crate-2.0.1-<rev12>/`: a calibration saved by that code (`calibration.json`
//!   and `scores.bin`) from the calibration points of [`points`].
//! - `revision.txt`: its revision.
//! - `decisions.tsv`: what that code decided for a fixed grid of ratios, groups and
//!   error rates against that calibration, and what it refused. Tab-separated; 32-bit
//!   floats are written as their bit patterns in hexadecimal:
//!   - `smallest <bits>`: the smallest supported error rate.
//!   - `rates <bits>,<bits>,..`: the error rates of the decision lines.
//!   - `d <ratio> <group or -> <p_good> <p_bad> <good list> | <bad list> | <sets>`:
//!     one ratio and group, with the label set at each of the rates, in their order.
//!   - `r <ratio> <group or -> <rate> <error, Debug> | <error, Display>`: a refusal.
//!
//! The tests take every input from these files, ask the present code, and compare
//! bit for bit and byte for byte.
//!
//! # Regenerating
//!
//! The fixtures say what the crate-based code did, so they are regenerated from that
//! code only: check out the commit of task 1.13 (the last one whose `Cargo.lock` names
//! `conformal-prediction`), copy this directory into it, and run
//!
//! ```text
//! $env:L2D_CONFORMAL_FIXTURE_OUT = "<an empty directory>"
//! cargo test -p l2d-decide --test conformal_fixture -- --ignored regenerate
//! ```
//!
//! then replace `tests/fixtures/conformal-1.13/` with what was written. Run on the
//! present code, the same command writes what the present code gives, which must be
//! identical to the committed files; that is a check, not a new reference. The files
//! are stored byte for byte (`tests/fixtures/.gitattributes`).

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU32, Ordering};
use std::time::Instant;

use l2d_core::{Label, MemoryBudget, MemorySettings, ProjectPaths};
use l2d_decide::ScorerKind;
use l2d_decide::conformal::{
    CalibrationPoint, CalibrationSettings, ConformalCalibrator, LabelSet, MANIFEST_FILE,
    SCORES_FILE, points_frame,
};

mod on_request;
mod recorded;

const GIB: u64 = 1024 * 1024 * 1024;
const SCORER_REVISION: &str = "0123456789abcdef0123456789abcdef01234567";
const NAME: &str = "crate-2.0.1";
const MIN_PER_GROUP: u32 = 20;
/// A group whose name needs escaping in JSON and is not ASCII.
const QUOTED: &str = "/\u{fc} \"q\"";
const REVISION_FILE: &str = "revision.txt";
const DECISIONS_FILE: &str = "decisions.tsv";
const OUT_VARIABLE: &str = "L2D_CONFORMAL_FIXTURE_OUT";

fn fixture_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests")
        .join("fixtures")
        .join("conformal-1.13")
}

fn read(path: &Path) -> Vec<u8> {
    std::fs::read(path).unwrap_or_else(|error| panic!("reading {}: {error}", path.display()))
}

fn read_text(path: &Path) -> String {
    String::from_utf8(read(path)).unwrap_or_else(|error| panic!("{}: {error}", path.display()))
}

fn fixture_revision() -> String {
    read_text(&fixture_dir().join(REVISION_FILE))
        .trim()
        .to_owned()
}

fn saved_dir_in(dir: &Path, revision: &str) -> PathBuf {
    dir.join("saved")
        .join(format!("{NAME}-{}", &revision[..12]))
}

/// A budget with a fixed free-memory reading, so the tests do not depend on the host.
fn budget() -> MemoryBudget {
    MemoryBudget::observe_with(&MemorySettings::default(), || Ok(8 * GIB))
        .expect("the budget is usable")
}

/// A project root in the system temporary directory, removed when dropped.
struct Scratch {
    root: PathBuf,
}

impl Scratch {
    fn new(name: &str) -> Self {
        static NEXT: AtomicU32 = AtomicU32::new(0);
        let root = std::env::temp_dir().join(format!(
            "l2d-decide-conformal-fixture-{}-{}-{name}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).expect("the scratch root can be created");
        Self { root }
    }

    fn paths(&self) -> ProjectPaths {
        ProjectPaths::new(&self.root)
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.root);
    }
}

/// The calibration points of the fixture. Only integers and single IEEE operations go
/// into a ratio, so every host builds the same values.
///
/// - Logs without a group, with many equal ratios, for the pooled lists.
/// - `/a`: enough logs of both labels for a list of its own for each.
/// - `/b`: exactly enough good logs for a list of its own, one bad log too few.
/// - [`QUOTED`]: bad logs only, with a list of its own.
/// - `/c`: too few logs of either label.
/// - The ends of the range for both labels: 0, negative zero, the smallest positive
///   ratio, the largest ratio below 1, and 1.
/// - Logs labelled unknown, which are not calibration logs.
fn points() -> Vec<CalibrationPoint> {
    let mut points = Vec::new();
    let mut add = |ratio: f32, label: Label, group: Option<&str>| {
        points.push(CalibrationPoint {
            ratio,
            label,
            group: group.map(str::to_owned),
        });
    };
    for index in 0..30_u32 {
        add((index * 7 % 13) as f32 / 20.0, Label::Good, None);
        add(1.0 - (index * 5 % 11) as f32 / 20.0, Label::Bad, None);
    }
    for index in 0..24_u32 {
        add((index * 3 % 8) as f32 / 40.0, Label::Good, Some("/a"));
    }
    for index in 0..22_u32 {
        add(0.6 + (index % 6) as f32 / 16.0, Label::Bad, Some("/a"));
    }
    for index in 0..20_u32 {
        add(
            0.3 + (index * 9 % 20) as f32 / 50.0,
            Label::Good,
            Some("/b"),
        );
    }
    for index in 0..19_u32 {
        add(0.45 + (index % 10) as f32 / 20.0, Label::Bad, Some("/b"));
    }
    for index in 0..20_u32 {
        add(
            0.5 + (index * 3 % 7) as f32 / 14.0,
            Label::Bad,
            Some(QUOTED),
        );
    }
    for ratio in [0.2, 0.55, 0.55] {
        add(ratio, Label::Good, Some("/c"));
    }
    for ratio in [0.5, 0.95] {
        add(ratio, Label::Bad, Some("/c"));
    }
    for ratio in [0.0, -0.0, f32::MIN_POSITIVE, 1.0 - f32::EPSILON, 1.0] {
        add(ratio, Label::Good, None);
        add(ratio, Label::Bad, None);
    }
    for ratio in [0.1, 0.9] {
        add(ratio, Label::Unknown, None);
        add(ratio, Label::Unknown, Some("/a"));
    }
    points
}

fn fit(points: &[CalibrationPoint]) -> ConformalCalibrator {
    ConformalCalibrator::fit_with(
        &points_frame(points).expect("the points make a frame"),
        ScorerKind::Baseline,
        SCORER_REVISION,
        &CalibrationSettings {
            min_per_group: MIN_PER_GROUP,
        },
        &budget(),
    )
    .expect("the calibration fits")
}

fn bits(value: f32) -> String {
    format!("{:08x}", value.to_bits())
}

fn from_bits(text: &str) -> f32 {
    f32::from_bits(u32::from_str_radix(text, 16).unwrap_or_else(|_| panic!("bits '{text}'")))
}

fn group_name(group: Option<&str>) -> &str {
    group.unwrap_or("-")
}

fn group_of(name: &str) -> Option<&str> {
    (name != "-").then_some(name)
}

/// The `rates` line.
fn rates_line(rates: &[f32]) -> String {
    let rates: Vec<String> = rates.iter().copied().map(bits).collect();
    format!("rates\t{}", rates.join(","))
}

/// The `d` line of a ratio and group: the p-values, the lists and the set at each rate.
fn decision_line(
    calibrator: &ConformalCalibrator,
    ratio: f32,
    group: Option<&str>,
    rates: &[f32],
) -> String {
    let decisions: Vec<_> = rates
        .iter()
        .map(|rate| {
            let decision = calibrator
                .predict(ratio, group, *rate)
                .unwrap_or_else(|error| panic!("ratio {ratio} at {rate}: {error}"));
            assert_eq!(decision.error_rate.to_bits(), rate.to_bits());
            decision
        })
        .collect();
    let first = &decisions[0];
    for decision in &decisions {
        assert_eq!(
            (decision.p_good.to_bits(), decision.p_bad.to_bits()),
            (first.p_good.to_bits(), first.p_bad.to_bits()),
            "the p-values of ratio {ratio} do not depend on the error rate"
        );
        assert_eq!(
            (&decision.good_stratum, &decision.bad_stratum),
            (&first.good_stratum, &first.bad_stratum)
        );
    }
    let sets: Vec<&str> = decisions
        .iter()
        .map(|decision| decision.set.as_str())
        .collect();
    format!(
        "d\t{}\t{}\t{}\t{}\t{} | {} | {}",
        bits(ratio),
        group_name(group),
        bits(first.p_good),
        bits(first.p_bad),
        first.good_stratum,
        first.bad_stratum,
        sets.join(",")
    )
}

/// The `r` line of a refused decision.
fn refusal_line(
    calibrator: &ConformalCalibrator,
    ratio: f32,
    group: Option<&str>,
    rate: f32,
) -> String {
    let outcome = match calibrator.predict(ratio, group, rate) {
        Ok(decision) => format!("decided {decision:?}"),
        Err(error) => format!("{error:?} | {error}"),
    };
    format!(
        "r\t{}\t{}\t{}\t{outcome}",
        bits(ratio),
        group_name(group),
        bits(rate)
    )
}

fn below(value: f32) -> f32 {
    f32::from_bits(value.to_bits() - 1)
}

fn above(value: f32) -> f32 {
    f32::from_bits(value.to_bits() + 1)
}
