//! The count behind a p-value: the nonconformity of a ratio for a label, the check of a
//! ratio, the smallest error rate a list supports, the number of values at least a
//! candidate (by binary search), and the p-value; with their unit tests.

// Named by intra-doc links only.
#[cfg(doc)]
use super::ConformalCalibrator;

/// The nonconformity of a log with this ratio for the label good (`bad == false`) or
/// bad. Adding zero turns a negative zero into zero, so equal ratios give equal bits.
pub(super) fn nonconformity(ratio: f32, bad: bool) -> f64 {
    let ratio = f64::from(ratio) + 0.0;
    if bad { 1.0 - ratio } else { ratio }
}

pub(super) fn usable_ratio(ratio: f32) -> bool {
    (0.0..=1.0).contains(&ratio)
}

/// The smallest error rate a list of `logs` calibration logs supports, as the 32-bit
/// value error rates are compared in.
pub(super) fn smallest_rate(logs: u64) -> f32 {
    (1.0 / (logs as f64 + 1.0)) as f32
}

/// How many of `scores` are at least `candidate`; a score equal to the candidate
/// counts. `scores` is sorted ascending and holds no NaN, and `candidate` is not NaN
/// ([`ConformalCalibrator::assemble`] and [`usable_ratio`] see to both), so the values
/// below the candidate are a prefix of the list and its length is found by binary
/// search. The two zeros compare equal, as they do in a scan.
fn at_least(scores: &[f64], candidate: f64) -> usize {
    scores.len() - scores.partition_point(|score| *score < candidate)
}

/// The p-value of `candidate` on the sorted list `scores`:
/// `(count of scores >= candidate + 1) / (n + 1)`, in double precision.
///
/// The count and `n` are converted to `f64` before one is added to each, and the two
/// sums are divided: the operations, in the order, of the crate `conformal-prediction`
/// 2.0.1 that task 1.13 used, so the result has the same bits.
pub(super) fn p_value_of(scores: &[f64], candidate: f64) -> f64 {
    (at_least(scores, candidate) as f64 + 1.0) / (scores.len() as f64 + 1.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The p-value of the design, counted directly.
    fn direct(calibration: &[f64], candidate: f64) -> f64 {
        let at_least = calibration
            .iter()
            .filter(|score| **score >= candidate)
            .count();
        (at_least as f64 + 1.0) / (calibration.len() as f64 + 1.0)
    }

    fn sorted(mut scores: Vec<f64>) -> Vec<f64> {
        scores.sort_unstable_by(f64::total_cmp);
        scores
    }

    /// The p-value is `(count of calibration scores >= candidate + 1) / (n + 1)` with
    /// ties counted: the binary search on the sorted list against a direct count over
    /// the list as it came. (Until task 1.18 this test pinned the same of the crate
    /// `conformal-prediction` 2.0.1, on the same values.)
    #[test]
    fn the_p_value_is_the_documented_one_with_ties_counted() {
        // Many equal values: 200 scores on 21 distinct values.
        let calibration: Vec<f64> = (0..200)
            .map(|index| f64::from(index * 8 % 21) / 20.0)
            .collect();
        let list = sorted(calibration.clone());
        let candidates: Vec<f64> = (0..=80).map(|step| f64::from(step) / 80.0).collect();

        for asked in &candidates {
            assert_eq!(
                p_value_of(&list, *asked).to_bits(),
                direct(&calibration, *asked).to_bits(),
                "candidate {asked}"
            );
        }
        // A candidate equal to calibration scores counts them: 0.5 is one of the values.
        assert!(calibration.contains(&0.5));
        let ties = calibration.iter().filter(|score| **score == 0.5).count();
        let above = calibration.iter().filter(|score| **score > 0.5).count();
        assert!(ties > 0);
        assert_eq!(at_least(&list, 0.5), ties + above);
        assert_eq!(p_value_of(&list, 0.5), (ties + above + 1) as f64 / 201.0);

        // The set at a level: exactly the candidates with a greater p-value.
        for level in [0.05, 0.1, 0.25, 0.5] {
            let kept: Vec<f64> = candidates
                .iter()
                .copied()
                .filter(|candidate| p_value_of(&list, *candidate) > level)
                .collect();
            let expected: Vec<f64> = candidates
                .iter()
                .copied()
                .filter(|candidate| direct(&calibration, *candidate) > level)
                .collect();
            assert_eq!(kept, expected, "level {level}");
        }
    }

    /// The count at the edges: below, between, on and above the values, runs of equal
    /// values at both ends, one value, and both zeros.
    #[test]
    fn the_count_of_values_at_least_a_candidate_is_exact_at_the_edges() {
        let list = [0.0, 0.0, 0.25, 0.5, 0.5, 0.5, 1.0, 1.0];
        for (candidate, expected) in [
            (0.0, 8),
            (-0.0, 8),
            (f64::MIN_POSITIVE, 6),
            (0.25, 6),
            (0.3, 5),
            (0.5, 5),
            (0.5 + f64::EPSILON, 2),
            (1.0 - f64::EPSILON / 2.0, 2),
            (1.0, 2),
        ] {
            assert_eq!(
                at_least(&list, candidate),
                expected,
                "candidate {candidate}"
            );
            let counted = list.iter().filter(|score| **score >= candidate).count();
            assert_eq!(counted, expected, "candidate {candidate}");
        }
        assert_eq!(at_least(&[0.5], 0.5), 1);
        assert_eq!(at_least(&[0.5], 0.6), 0);
        assert_eq!(at_least(&[0.5], 0.4), 1);
        // A stored negative zero (a hand-made file) is a zero.
        assert_eq!(at_least(&[0.0, -0.0, 0.0], 0.0), 3);
        assert_eq!(at_least(&[-0.0, 0.0], f64::MIN_POSITIVE), 0);
        // The smallest and the largest p-value of a list.
        assert_eq!(p_value_of(&list, 1.0 + f64::EPSILON), 1.0 / 9.0);
        assert_eq!(p_value_of(&list, 0.0), 1.0);
    }

    #[test]
    fn the_same_p_values_come_out_on_repeat() {
        let calibration: Vec<f64> = (0..500)
            .map(|index| f64::from(index * 37 % 101) / 100.0)
            .collect();
        let candidates: Vec<f64> = (0..=100).map(|step| f64::from(step) / 100.0).collect();
        let run = || {
            let list = sorted(calibration.clone());
            let p_values = |list: &[f64]| -> Vec<u64> {
                candidates
                    .iter()
                    .map(|candidate| p_value_of(list, *candidate).to_bits())
                    .collect()
            };
            let first = p_values(&list);
            assert_eq!(first, p_values(&list));
            for (candidate, p_value) in candidates.iter().zip(&first) {
                assert_eq!(*p_value, direct(&calibration, *candidate).to_bits());
            }
            first
        };
        assert_eq!(run(), run());
    }

    #[test]
    fn nonconformity_is_the_ratio_for_good_and_one_less_the_ratio_for_bad() {
        assert_eq!(nonconformity(0.25, false), 0.25);
        assert_eq!(nonconformity(0.25, true), 0.75);
        assert_eq!(nonconformity(0.0, true), 1.0);
        assert_eq!(nonconformity(1.0, true), 0.0);
        // Negative zero is zero.
        assert_eq!(nonconformity(-0.0, false).to_bits(), 0.0_f64.to_bits());
        // A higher ratio never fits good better or bad worse.
        let ratios = [
            0.0_f32,
            f32::MIN_POSITIVE,
            1e-12,
            0.3,
            0.5,
            1.0 - f32::EPSILON,
            1.0,
        ];
        for pair in ratios.windows(2) {
            assert!(nonconformity(pair[0], false) < nonconformity(pair[1], false));
            assert!(nonconformity(pair[0], true) >= nonconformity(pair[1], true));
        }
    }

    #[test]
    fn the_smallest_rate_of_a_list_is_one_over_its_length_plus_one() {
        assert_eq!(smallest_rate(19), 0.05);
        assert_eq!(smallest_rate(99), 0.01);
        assert_eq!(smallest_rate(0), 1.0);
        assert!(smallest_rate(18) > 0.05);
    }
}
