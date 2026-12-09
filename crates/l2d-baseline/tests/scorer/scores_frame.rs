//! Section Scores frame, with its banner: the scores frame has the documented columns
//! in row order, texts are scored in the given order, duplicates included, a text
//! without features scores the logistic function of the bias and is flagged, and fitted
//! rows without features are counted.

use super::*;

// ---------------------------------------------------------------------------------------
// Scores frame
// ---------------------------------------------------------------------------------------

#[test]
fn the_scores_frame_has_the_documented_columns_in_row_order() {
    let (logs, _) = fixture();
    let scorer = fitted_small();
    let scores = scorer.score(logs).unwrap();

    let schema: Vec<(String, DataType)> = scores
        .schema()
        .iter()
        .map(|(name, dtype)| (name.to_string(), dtype.clone()))
        .collect();
    assert_eq!(
        schema,
        [
            (SCORES_TEXT.to_string(), DataType::String),
            (SCORES_SCORER.to_string(), DataType::String),
            (SCORES_RATIO.to_string(), DataType::Float32),
            (SCORES_ABSTAINED.to_string(), DataType::Boolean),
            (SCORES_NO_FEATURES.to_string(), DataType::Boolean),
        ]
    );
    assert_eq!(
        [SCORES_TEXT, SCORES_SCORER, SCORES_RATIO, SCORES_ABSTAINED],
        ["text", "scorer", "ratio", "abstained"]
    );
    assert_eq!(scores.height(), logs.len());
    for column in scores.get_columns() {
        assert_eq!(column.null_count(), 0, "column {}", column.name());
    }

    // Same rows in the same order as the logs frame, unknown rows included.
    let texts = texts_of(logs);
    let scored: Vec<String> = scores
        .column(SCORES_TEXT)
        .unwrap()
        .str()
        .unwrap()
        .iter()
        .map(|text| text.unwrap().to_string())
        .collect();
    assert_eq!(scored, texts);
    let expected: Vec<f32> = texts.iter().map(|text| scorer.ratio(text)).collect();
    assert_eq!(ratios(&scores), expected);

    let scorers = scores.column(SCORES_SCORER).unwrap().str().unwrap();
    assert!(scorers.iter().all(|name| name == Some(SCORER_KIND)));
    assert_eq!(SCORER_KIND, "baseline");
    let abstained = scores.column(SCORES_ABSTAINED).unwrap().bool().unwrap();
    assert!(
        abstained.iter().all(|flag| flag == Some(false)),
        "the baseline never abstains"
    );
    let no_features = scores.column(SCORES_NO_FEATURES).unwrap().bool().unwrap();
    assert!(no_features.iter().all(|flag| flag == Some(false)));
}

#[test]
fn texts_are_scored_in_the_given_order_duplicates_included() {
    let scorer = fitted_small();
    let texts = ["b' OR '1'='1", "a", "b' OR '1'='1", ""];
    let scores = scorer.score_texts(&texts).unwrap();
    assert_eq!(scores.height(), 4);
    let found = ratios(&scores);
    for (text, ratio) in texts.iter().zip(&found) {
        assert_eq!(scorer.ratio(text).to_bits(), ratio.to_bits());
    }
    assert_eq!(found[0].to_bits(), found[2].to_bits());
    assert_eq!(scorer.score_texts(&[]).unwrap().height(), 0);
}

#[test]
fn a_text_without_features_scores_the_logistic_function_of_the_bias_and_is_flagged() {
    // CSIC-layout texts, so that strip leaves a payload to learn from.
    let logs = synthetic(40, 40, 0);
    let scorer = fit(
        &logs,
        &BaselineSettings {
            routing: RoutingMode::Strip,
            ..small()
        },
    );
    assert_eq!(scorer.fit_report().no_feature_rows, 0);
    let constant = sigmoid(scorer.bias()) as f32;

    // No `?` and no line feed: routing only, so strip leaves nothing to hash.
    let texts = [
        "GET http://localhost:8080/tienda1/index.jsp",
        "",
        "2026-11-11 12:00:01 sshd[411]: Failed password for root",
        "GET http://localhost:8080/tienda1/index.jsp?id=1' OR '1'='1",
    ];
    let scores = scorer.score_texts(&texts).unwrap();
    let flags: Vec<bool> = scores
        .column(SCORES_NO_FEATURES)
        .unwrap()
        .bool()
        .unwrap()
        .iter()
        .map(Option::unwrap)
        .collect();
    assert_eq!(flags, [true, true, true, false]);
    let found = ratios(&scores);
    for ratio in &found[..3] {
        assert_eq!(ratio.to_bits(), constant.to_bits());
    }
    assert_ne!(found[3].to_bits(), constant.to_bits());
    assert!(
        found[3] > constant,
        "the attack text scores above the constant"
    );
    assert!((0.0..=1.0).contains(&constant));
}

#[test]
fn fitted_rows_without_features_are_counted() {
    // Strip on the mini fixture: its POST rows have a space before the body, so they are
    // routing only. The fit still runs; the report says how many rows had no features.
    let (logs, _) = fixture();
    let scorer = fit(
        logs,
        &BaselineSettings {
            routing: RoutingMode::Strip,
            ..small()
        },
    );
    let hasher = CharHasher::new(scorer.settings().hashing()).unwrap();
    let expected = logs
        .records()
        .filter(|r| r.label != Label::Unknown && hasher.row(&r.text).is_empty())
        .count() as u64;
    assert!(expected > 0);
    assert_eq!(scorer.fit_report().no_feature_rows, expected);
}
