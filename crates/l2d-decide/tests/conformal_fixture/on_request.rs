//! On request: the writer of the fixture files ("Regenerating" is in the file doc of
//! `main.rs`) with `decisions_table`, which only it uses, and the speed of a decision.

use super::*;

/// The whole of `decisions.tsv` as the given calibrator decides. Used by the generator;
/// the tests take their inputs from the committed file instead.
fn decisions_table(calibrator: &ConformalCalibrator) -> String {
    let smallest = calibrator.smallest_supported();
    let rates = [smallest, 0.05, 0.1, 0.25, 0.5, 0.9];
    let groups = [None, Some("/a"), Some("/b"), Some("/c"), Some(QUOTED)];
    let mut ratios: Vec<f32> = (0..=40_u32).map(|step| step as f32 / 40.0).collect();
    ratios.extend([
        -0.0,
        f32::MIN_POSITIVE,
        1e-30,
        1e-12,
        below(0.5),
        above(0.5),
        0.3 + 9.0 / 50.0,
        0.6 + 1.0 / 16.0,
        1.0 - f32::EPSILON,
    ]);

    let mut lines = vec![format!("smallest\t{}", bits(smallest)), rates_line(&rates)];
    for group in groups {
        for ratio in &ratios {
            lines.push(decision_line(calibrator, *ratio, group, &rates));
        }
    }
    // Error rates that are refused: too small for the lists, and not error rates.
    for rate in [
        below(smallest),
        0.04,
        0.01,
        f32::MIN_POSITIVE,
        0.0,
        -0.0,
        1.0,
        -0.5,
        f32::INFINITY,
        f32::NAN,
    ] {
        for group in [None, Some("/b")] {
            lines.push(refusal_line(calibrator, 0.5, group, rate));
        }
    }
    // Ratios that are refused.
    let unusable = [
        -0.1,
        -f32::MIN_POSITIVE,
        above(1.0),
        2.0,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::NAN,
    ];
    for ratio in unusable {
        for group in [None, Some("/a")] {
            lines.push(refusal_line(calibrator, ratio, group, 0.05));
        }
    }
    // Both at once: the error rate is checked first.
    lines.push(refusal_line(calibrator, 2.0, None, 0.01));
    lines.push(refusal_line(calibrator, f32::NAN, None, f32::NAN));
    lines.join("\n") + "\n"
}

/// Writes the fixture files as the code this is compiled with gives them, into the
/// directory named by `L2D_CONFORMAL_FIXTURE_OUT`. See "Regenerating" above.
#[test]
#[ignore = "writes fixture files; run on request with L2D_CONFORMAL_FIXTURE_OUT set"]
fn regenerate_the_fixture_files() {
    let out = std::env::var_os(OUT_VARIABLE)
        .map(PathBuf::from)
        .unwrap_or_else(|| panic!("set {OUT_VARIABLE} to the directory to write into"));
    let calibrator = fit(&points());
    let revision = calibrator.revision().to_owned();

    let scratch = Scratch::new("regenerate");
    let dir = calibrator.save(&scratch.paths(), NAME).expect("it saves");
    let target = saved_dir_in(&out, &revision);
    std::fs::create_dir_all(&target).expect("the output directory can be created");
    for file in [MANIFEST_FILE, SCORES_FILE] {
        std::fs::copy(dir.join(file), target.join(file)).expect("the file can be copied");
    }
    std::fs::write(out.join(REVISION_FILE), format!("{revision}\n")).unwrap();
    std::fs::write(out.join(DECISIONS_FILE), decisions_table(&calibrator)).unwrap();
    println!(
        "L2D_CONFORMAL_FIXTURE revision={revision} written to {}",
        out.display()
    );
}

/// The time of a decision against a large calibration, for the notes of task 1.18.
#[test]
#[ignore = "a measurement; run in release mode on request"]
fn decision_speed_measured() {
    for logs in [5_000_u32, 200_000] {
        let points: Vec<CalibrationPoint> = (0..logs)
            .map(|index| CalibrationPoint {
                ratio: (u64::from(index) * 7_919 % 100_003) as f32 / 100_003.0,
                label: if index % 2 == 0 {
                    Label::Good
                } else {
                    Label::Bad
                },
                group: None,
            })
            .collect();
        let calibrator = fit(&points);
        let decisions = 20_000_u32;
        let started = Instant::now();
        let mut good = 0_u32;
        for index in 0..decisions {
            let ratio = index as f32 / decisions as f32;
            let decision = calibrator.predict(ratio, None, 0.05).expect("supported");
            good += u32::from(decision.set == LabelSet::Good);
        }
        let seconds = started.elapsed().as_secs_f64();
        println!(
            "L2D_CONFORMAL_SPEED calibration_logs={logs} decisions={decisions} good={good} \
             seconds={seconds:.4} microseconds_per_decision={:.3}",
            1e6 * seconds / f64::from(decisions)
        );
    }
}
