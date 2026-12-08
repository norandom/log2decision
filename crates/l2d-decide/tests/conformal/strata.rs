//! Section Strata: when a group gets a list of its own, what the pooled list holds,
//! group names compared exactly, and logs labelled unknown; with `strata_rows`, which
//! only these tests use.

use super::*;

// ---------------------------------------------------------------------------------------
// Strata
// ---------------------------------------------------------------------------------------

/// 100 good logs in `/big`, 99 in `/small`, 5 without a group; 100 bad logs in `/small`
/// and 30 in `/big`.
fn strata_rows() -> Vec<Row<'static>> {
    let mut draws = Draws(5);
    let mut rows: Vec<Row<'static>> = Vec::new();
    let mut add = |count: usize, centre: f64, label: Label, group: Option<&'static str>| {
        for ratio in draws.ratios(count, centre, 0.05) {
            rows.push((ratio, label, group));
        }
    };
    add(100, 0.10, Label::Good, Some("/big"));
    add(99, 0.40, Label::Good, Some("/small"));
    add(5, 0.40, Label::Good, None);
    add(100, 0.90, Label::Bad, Some("/small"));
    add(30, 0.60, Label::Bad, Some("/big"));
    rows
}

#[test]
fn a_group_gets_its_own_list_for_a_label_from_the_configured_number_of_logs() {
    let calibrator = fitted(&strata_rows(), 100);
    assert_eq!((calibrator.good(), calibrator.bad()), (204, 130));

    // The lists, in their fixed order: per label the pooled list, then the groups.
    let strata: Vec<(Label, Stratum, u64)> = calibrator
        .strata()
        .into_iter()
        .map(|count| (count.label, count.stratum, count.logs))
        .collect();
    assert_eq!(
        strata,
        [
            (Label::Good, Stratum::Pooled, 204),
            (Label::Good, Stratum::Group("/big".into()), 100),
            (Label::Bad, Stratum::Pooled, 130),
            (Label::Bad, Stratum::Group("/small".into()), 100),
        ]
    );

    // Each decision names the list used for each label.
    let big = calibrator.predict(0.3, Some("/big"), 0.05).unwrap();
    assert_eq!(big.good_stratum, Stratum::Group("/big".into()));
    assert_eq!(big.bad_stratum, Stratum::Pooled);
    let small = calibrator.predict(0.3, Some("/small"), 0.05).unwrap();
    assert_eq!(small.good_stratum, Stratum::Pooled);
    assert_eq!(small.bad_stratum, Stratum::Group("/small".into()));
    for group in [None, Some("/never-seen"), Some("")] {
        let other = calibrator.predict(0.3, group, 0.05).unwrap();
        assert_eq!(
            (other.good_stratum, other.bad_stratum),
            (Stratum::Pooled, Stratum::Pooled)
        );
    }

    // The group's list and the pooled list give different answers: 0.3 is far above
    // every good log of /big, but ordinary among the good logs of all groups.
    assert_eq!(big.p_good, 1.0 / 101.0);
    assert!(small.p_good > 0.5, "pooled p-value {}", small.p_good);
    assert_eq!(big.set, LabelSet::Neither);
    assert_eq!(small.set, LabelSet::Good);
}

#[test]
fn the_pooled_list_of_a_label_holds_the_logs_of_every_group() {
    let rows = strata_rows();
    let calibrator = fitted(&rows, 100);
    let all_good: Vec<f32> = rows
        .iter()
        .filter(|row| row.1 == Label::Good)
        .map(|row| row.0)
        .collect();
    let big_good: Vec<f32> = rows
        .iter()
        .filter(|row| row.1 == Label::Good && row.2 == Some("/big"))
        .map(|row| row.0)
        .collect();
    for ratio in grid() {
        let pooled = calibrator.predict(ratio, None, 0.05).unwrap();
        assert_eq!(pooled.p_good, direct_p(&all_good, Label::Good, ratio));
        let own = calibrator.predict(ratio, Some("/big"), 0.05).unwrap();
        assert_eq!(own.p_good, direct_p(&big_good, Label::Good, ratio));
    }
}

#[test]
fn group_names_are_compared_exactly() {
    let calibrator = fitted(&strata_rows(), 100);
    for near in ["/BIG", "/big ", "/big/", "big"] {
        let decision = calibrator.predict(0.3, Some(near), 0.05).unwrap();
        assert_eq!(decision.good_stratum, Stratum::Pooled, "group '{near}'");
    }
}

#[test]
fn logs_labelled_unknown_are_not_calibration_logs() {
    let (good, bad) = overlapping();
    let mut rows = ungrouped(&good, &bad);
    let without = fitted(&rows, 100);
    rows.push((0.99, Label::Unknown, None));
    rows.insert(0, (0.01, Label::Unknown, Some("/g")));
    let with = fitted(&rows, 100);
    assert_eq!((with.good(), with.bad()), (300, 300));
    assert_eq!(with.revision(), without.revision());
}
