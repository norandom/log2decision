//! Section Defaults and names: the default settings, the fixed names of label sets,
//! strata and scorer kinds, the output note, and a calibrator shared between threads.

use super::*;

// ---------------------------------------------------------------------------------------
// Defaults and names
// ---------------------------------------------------------------------------------------

#[test]
fn the_defaults_are_five_percent_and_one_hundred_logs_per_group() {
    assert_eq!(DEFAULT_ERROR_RATE, 0.05);
    assert_eq!(DEFAULT_MIN_PER_GROUP, 100);
    assert_eq!(CalibrationSettings::default().min_per_group, 100);
}

#[test]
fn label_sets_strata_and_scorer_kinds_have_fixed_names() {
    assert_eq!(LabelSet::Good.as_str(), "good");
    assert_eq!(LabelSet::Bad.as_str(), "bad");
    assert_eq!(LabelSet::Both.as_str(), "both");
    assert_eq!(LabelSet::Neither.as_str(), "neither");
    assert!(LabelSet::Good.contains(Label::Good) && !LabelSet::Good.contains(Label::Bad));
    assert!(LabelSet::Bad.contains(Label::Bad) && !LabelSet::Bad.contains(Label::Good));
    assert!(LabelSet::Both.contains(Label::Good) && LabelSet::Both.contains(Label::Bad));
    assert!(!LabelSet::Neither.contains(Label::Good) && !LabelSet::Neither.contains(Label::Bad));
    assert!(!LabelSet::Both.contains(Label::Unknown));

    assert_eq!(ScorerKind::Baseline.as_str(), "baseline");
    assert_eq!(ScorerKind::Neighbour.as_str(), "neighbour");
    assert_eq!(
        ScorerKind::from_name("baseline"),
        Some(ScorerKind::Baseline)
    );
    assert_eq!(
        ScorerKind::from_name("neighbour"),
        Some(ScorerKind::Neighbour)
    );
    assert_eq!(ScorerKind::from_name("Baseline"), None);
    // The baseline scorer writes the same name into its scores frame.
    assert_eq!(
        ScorerKind::Baseline.as_str(),
        l2d_baseline::scorer::SCORER_KIND
    );

    assert_eq!(Stratum::Pooled.to_string(), "pooled");
    assert_eq!(Stratum::Group("/a".into()).to_string(), "group /a");
}

#[test]
fn the_output_note_says_what_the_error_rate_depends_on() {
    // Requirement 11.9: the commands print this next to calibrated decisions.
    assert!(EXCHANGEABILITY_NOTE.contains("resemble the calibration logs"));
}

#[test]
fn a_calibrator_can_be_shared_between_threads() {
    fn shareable<T: Send + Sync>() {}
    shareable::<ConformalCalibrator>();
}
