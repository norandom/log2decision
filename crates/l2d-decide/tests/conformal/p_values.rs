//! Section P-values and label sets: the documented formula, overlapping labels giving
//! both, a direct computation with ties, multiples of one over n plus one, and a higher
//! ratio never making good more plausible or bad less.

use super::*;

// ---------------------------------------------------------------------------------------
// P-values and label sets
// ---------------------------------------------------------------------------------------

#[test]
fn p_values_follow_the_documented_formula_on_a_set_small_enough_to_count_by_hand() {
    let rows = ungrouped(&[0.10, 0.20, 0.20, 0.30], &[0.70, 0.80, 0.80, 0.90]);
    let calibrator = fitted(&rows, 100);
    assert_eq!((calibrator.good(), calibrator.bad()), (4, 4));

    // Good: three of four calibration ratios are at least 0.20 (the tie counts).
    // Bad: no bad calibration log is as unlike bad as a log with ratio 0.20.
    let low = calibrator.predict(0.20, None, 0.25).unwrap();
    assert_eq!((low.p_good, low.p_bad), (0.8, 0.2));
    assert_eq!(low.set, LabelSet::Good);
    assert_eq!(low.error_rate, 0.25);
    assert_eq!(
        (&low.good_stratum, &low.bad_stratum),
        (&Stratum::Pooled, &Stratum::Pooled)
    );

    let high = calibrator.predict(0.80, None, 0.25).unwrap();
    assert_eq!((high.p_good, high.p_bad), (0.2, 0.8));
    assert_eq!(high.set, LabelSet::Bad);

    // Between the two clouds the log is unlike both.
    let between = calibrator.predict(0.50, None, 0.25).unwrap();
    assert_eq!((between.p_good, between.p_bad), (0.2, 0.2));
    assert_eq!(between.set, LabelSet::Neither);

    // A label stays in the set only when its p-value is greater than the error rate:
    // a p-value equal to it is ruled out.
    let equal = calibrator.predict(0.20, None, 0.2).unwrap();
    assert_eq!((equal.p_good, equal.p_bad), (0.8, 0.2));
    assert_eq!(equal.set, LabelSet::Good);

    // The lowest and the highest ratio: every calibration log of the fitting label is
    // at least as unlike it, so its p-value is 1.
    let lowest = calibrator.predict(0.0, None, 0.25).unwrap();
    assert_eq!((lowest.p_good, lowest.p_bad), (1.0, 0.2));
    let highest = calibrator.predict(1.0, None, 0.25).unwrap();
    assert_eq!((highest.p_good, highest.p_bad), (0.2, 1.0));
}

#[test]
fn overlapping_labels_give_the_set_both() {
    let rows = ungrouped(&[0.40, 0.50, 0.60, 0.70], &[0.30, 0.40, 0.50, 0.60]);
    let calibrator = fitted(&rows, 100);
    let middle = calibrator.predict(0.50, None, 0.25).unwrap();
    assert_eq!((middle.p_good, middle.p_bad), (0.8, 0.8));
    assert_eq!(middle.set, LabelSet::Both);
}

/// The p-values the calibrator returns, and the sets made from them, against a
/// direct count over the calibration ratios. The calibration set holds many equal
/// ratios, and every calibration ratio is itself asked for, so ties are exercised.
#[test]
fn p_values_and_sets_equal_a_direct_computation_ties_included() {
    let mut draws = Draws(11);
    // Ratios rounded to two decimals: about 500 logs on at most 101 values.
    let rounded = |ratio: f32| (ratio * 100.0).round() / 100.0;
    let good: Vec<f32> = draws
        .ratios(500, 0.35, 0.2)
        .into_iter()
        .map(rounded)
        .collect();
    let bad: Vec<f32> = draws
        .ratios(400, 0.65, 0.2)
        .into_iter()
        .map(rounded)
        .collect();
    let calibrator = fitted(&ungrouped(&good, &bad), 100);

    let mut asked: Vec<f32> = grid();
    asked.extend(good.iter().chain(bad.iter()).copied());
    let mut ties = 0;
    for error_rate in [0.01, 0.05, 0.1, 0.2, 0.5] {
        for ratio in &asked {
            let found = calibrator.predict(*ratio, None, error_rate).unwrap();
            let p_good = direct_p(&good, Label::Good, *ratio);
            let p_bad = direct_p(&bad, Label::Bad, *ratio);
            assert_eq!(
                (found.p_good.to_bits(), found.p_bad.to_bits()),
                (p_good.to_bits(), p_bad.to_bits()),
                "p-values of ratio {ratio}"
            );
            assert_eq!(
                found.set,
                direct_set(p_good, p_bad, error_rate),
                "set of ratio {ratio}"
            );
            ties += usize::from(good.contains(ratio) || bad.contains(ratio));
        }
    }
    assert!(ties > 4_000, "the test asked for {ties} tied ratios");
}

#[test]
fn every_p_value_is_a_multiple_of_one_over_n_plus_one_and_never_zero() {
    let (good, bad) = overlapping();
    let calibrator = fitted(&ungrouped(&good, &bad), 100);
    for decision in decisions(&calibrator, None, 0.05) {
        for p in [decision.p_good, decision.p_bad] {
            assert!((1.0 / 301.0..=1.0).contains(&p), "p-value {p}");
            let steps = f64::from(p) * 301.0;
            assert!(
                (steps - steps.round()).abs() < 1e-4,
                "p-value {p} is not k/301"
            );
        }
    }
}

#[test]
fn a_higher_ratio_never_makes_good_more_plausible_or_bad_less() {
    let (good, bad) = overlapping();
    let calibrator = fitted(&ungrouped(&good, &bad), 100);
    let found = decisions(&calibrator, None, 0.05);
    let found = &found[..201]; // the ascending part of the grid
    for pair in found.windows(2) {
        assert!(pair[1].p_good <= pair[0].p_good);
        assert!(pair[1].p_bad >= pair[0].p_bad);
    }
    assert_eq!(found[0].set, LabelSet::Good);
    assert_eq!(found[200].set, LabelSet::Bad);
}
