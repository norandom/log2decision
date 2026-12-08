//! Section Achieved error rate on known distributions: the chosen error rate is
//! achieved per label, and group strata reach it in each group where the pooled list
//! does not.

use super::*;

// ---------------------------------------------------------------------------------------
// Achieved error rate on known distributions
// ---------------------------------------------------------------------------------------

/// Calibration and test ratios are drawn from the same two distributions. Split
/// conformal prediction then errs, per label, at a rate whose expectation is at most
/// the chosen rate and which varies with the calibration draw by about
/// `sqrt(e (1 - e) / n)`: 0.005 for `e = 0.05` and `n = 2,000`, 0.009 for `e = 0.2`.
/// 20,000 test logs per label add sqrt(e (1 - e) / 20,000), 0.002 to 0.003.
///
/// The tolerance is three standard deviations of the two together,
/// 3 sqrt(e (1 - e) (1/2,000 + 1/20,000)): 0.0153 at 0.05, 0.0211 at 0.1 and 0.0281 at
/// 0.2 (it was 0.03 at every rate until task 1.10, which is six standard deviations at
/// 0.05). The draws are fixed, so the outcome is too: measured 0.0460 and 0.0521 at
/// 0.05, 0.1029 and 0.1048 at 0.1, 0.2036 and 0.1981 at 0.2 (good, bad), at most 0.005
/// from the chosen rate.
#[test]
fn the_chosen_error_rate_is_achieved_per_label_on_known_distributions() {
    let mut draws = Draws(2010);
    let good = draws.ratios(2_000, 0.35, 0.15);
    let bad = draws.ratios(2_000, 0.65, 0.15);
    let calibrator = fitted(&ungrouped(&good, &bad), 100);
    let test_good = draws.ratios(20_000, 0.35, 0.15);
    let test_bad = draws.ratios(20_000, 0.65, 0.15);

    for error_rate in [0.05_f32, 0.1, 0.2] {
        let chosen = f64::from(error_rate);
        let tolerance = 3.0 * (chosen * (1.0 - chosen) * (1.0 / 2_000.0 + 1.0 / 20_000.0)).sqrt();
        if error_rate == 0.05 {
            assert!((0.015..0.016).contains(&tolerance), "{tolerance}");
        }
        for (label, ratios) in [(Label::Good, &test_good), (Label::Bad, &test_bad)] {
            let achieved = achieved_error(&calibrator, ratios, label, None, error_rate);
            println!("L2D_CONFORMAL_SYNTHETIC e={error_rate} {label:?} achieved={achieved:.4}");
            assert!(
                (achieved - chosen).abs() <= tolerance,
                "{label:?} at {error_rate}: achieved {achieved:.4}, tolerance {tolerance:.4}"
            );
        }
        // The sets are not trivially right: most logs get exactly one label.
        let single = test_good
            .iter()
            .chain(test_bad.iter())
            .filter(|ratio| {
                let set = calibrator.predict(**ratio, None, error_rate).unwrap().set;
                matches!(set, LabelSet::Good | LabelSet::Bad)
            })
            .count();
        assert!(
            single > 20_000,
            "only {single} of 40,000 sets name one label"
        );
    }
}

/// Two groups whose ratios sit in different places. Calibrated per group, each group
/// reaches the chosen rate for each label. Calibrated on the pooled lists alone, the
/// rate holds only on average: the good logs of the group with the higher ratios are
/// ruled out far more often than chosen.
#[test]
fn group_strata_reach_the_error_rate_in_each_group_where_the_pooled_list_does_not() {
    const E: f32 = 0.05;
    let mut draws = Draws(1632);
    // (group, centre of good, centre of bad)
    let groups = [("/low", 0.20, 0.60), ("/high", 0.50, 0.90)];
    let mut calibration: Vec<(f32, Label, Option<&str>)> = Vec::new();
    for (group, good, bad) in groups {
        for ratio in draws.ratios(1_500, good, 0.1) {
            calibration.push((ratio, Label::Good, Some(group)));
        }
        for ratio in draws.ratios(1_500, bad, 0.1) {
            calibration.push((ratio, Label::Bad, Some(group)));
        }
    }
    let per_group = fitted(&calibration, 100);
    let pooled_only = fitted(&calibration, u32::MAX);

    for (group, good, bad) in groups {
        let test_good = draws.ratios(10_000, good, 0.1);
        let test_bad = draws.ratios(10_000, bad, 0.1);
        let decision = per_group.predict(0.5, Some(group), E).unwrap();
        assert_eq!(decision.good_stratum, Stratum::Group(group.into()));
        assert_eq!(decision.bad_stratum, Stratum::Group(group.into()));
        let decision = pooled_only.predict(0.5, Some(group), E).unwrap();
        assert_eq!(
            (decision.good_stratum, decision.bad_stratum),
            (Stratum::Pooled, Stratum::Pooled)
        );

        for (label, ratios) in [(Label::Good, &test_good), (Label::Bad, &test_bad)] {
            let achieved = achieved_error(&per_group, ratios, label, Some(group), E);
            let pooled = achieved_error(&pooled_only, ratios, label, Some(group), E);
            println!(
                "L2D_CONFORMAL_GROUPS {group} {label:?} per_group={achieved:.4} pooled={pooled:.4}"
            );
            // n = 1,500 per list: one standard deviation is about 0.006.
            assert!(
                (achieved - 0.05).abs() <= 0.025,
                "{group} {label:?}: {achieved:.4}"
            );
        }
    }

    let high_good = draws.ratios(10_000, 0.50, 0.1);
    let low_good = draws.ratios(10_000, 0.20, 0.1);
    let missed_high = achieved_error(&pooled_only, &high_good, Label::Good, Some("/high"), E);
    let missed_low = achieved_error(&pooled_only, &low_good, Label::Good, Some("/low"), E);
    assert!(
        missed_high > 0.08,
        "pooled, good logs of /high: {missed_high:.4}"
    );
    assert!(
        missed_low < 0.02,
        "pooled, good logs of /low: {missed_low:.4}"
    );
}
