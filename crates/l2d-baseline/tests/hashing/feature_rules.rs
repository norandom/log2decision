//! The FNV-1a vectors, signed feature rows and default settings.
//! These tests also cover the reference rule, row invariants and settings bounds.

use super::*;

#[test]
fn fnv1a_64_matches_published_vectors() {
    assert_eq!(fnv1a_64(b""), 0xcbf2_9ce4_8422_2325);
    assert_eq!(fnv1a_64(b"a"), 0xaf63_dc4c_8601_ec8c);
    assert_eq!(fnv1a_64(b"foobar"), 0x8594_4171_f739_67e8);
}

#[test]
fn defaults_are_the_design_feature_rule() {
    let settings = HashingSettings::default();
    assert_eq!(settings.buckets, 65_536);
    assert_eq!(settings.ngram_max, 3);
    assert_eq!(settings.routing, RoutingMode::Keep);
    assert_eq!(DEFAULT_BUCKETS, 65_536);
    assert_eq!(DEFAULT_NGRAM_MAX, 3);
    assert_eq!(CharHasher::default().settings(), settings);
    assert_eq!(CharHasher::default().dimension(), 65_536);
    assert_eq!(CharHasher::default().routing_offset(), None);
}

#[test]
fn pinned_row_of_a_single_byte() {
    assert_row(&CharHasher::default().row("a"), &[60_556], &[1.0]);
}

#[test]
fn pinned_row_of_two_bytes() {
    // `ab` (+), `a` (+), `b` (+): three buckets with one n-gram each.
    let value = 1.0 / 3f64.sqrt();
    assert_row(
        &CharHasher::default().row("ab"),
        &[39_018, 60_556, 61_861],
        &[value, value, value],
    );
}

#[test]
fn pinned_row_with_repeated_and_negative_features() {
    // `aaa` once (-), `aa` twice (-), `a` three times (+): squares sum to 14.
    let norm = 14f64.sqrt();
    assert_row(
        &CharHasher::default().row("aaa"),
        &[19_874, 38_583, 60_556],
        &[-1.0 / norm, -2.0 / norm, 3.0 / norm],
    );
}

#[test]
fn pinned_row_of_three_distinct_bytes() {
    // Ascending: E (+), G (-), T (+), ET (+), GET (+), GE (-).
    let value = 1.0 / 6f64.sqrt();
    assert_row(
        &CharHasher::default().row("GET"),
        &[7_200, 8_070, 14_595, 22_812, 32_279, 63_577],
        &[value, -value, value, value, value, -value],
    );
}

#[test]
fn rows_match_the_reference_rule_in_every_mode() {
    for routing in [RoutingMode::Keep, RoutingMode::Strip, RoutingMode::Isolate] {
        for (buckets, ngram_max) in [(65_536, 3), (1_000, 3), (65_536, 1), (7, 5), (1 << 30, 2)] {
            let settings = HashingSettings {
                buckets,
                ngram_max,
                routing,
            };
            let hasher = CharHasher::new(settings).expect("valid settings");
            for text in sample_texts() {
                let (indices, values) = reference(&text, settings);
                let row = hasher.row(&text);
                assert_eq!(row.indices(), indices, "{settings:?}");
                let expected: Vec<u64> = values.iter().map(|value| value.to_bits()).collect();
                assert_eq!(bits(&row), expected, "{settings:?}");
            }
        }
    }
}

#[test]
fn rows_are_sorted_unique_nonzero_and_of_unit_norm() {
    let mut non_empty = 0;
    for routing in [RoutingMode::Keep, RoutingMode::Strip, RoutingMode::Isolate] {
        let hasher = hasher(routing);
        for text in sample_texts() {
            let row = hasher.row(&text);
            assert_eq!(row.indices().len(), row.values().len());
            assert_eq!(row.len(), row.indices().len());
            assert!(row.indices().windows(2).all(|pair| pair[0] < pair[1]));
            assert!(
                row.indices()
                    .iter()
                    .all(|index| *index < hasher.dimension())
            );
            assert!(
                row.values()
                    .iter()
                    .all(|value| value.is_finite() && *value != 0.0)
            );
            let pairs: Vec<(u32, f64)> = row.iter().collect();
            assert_eq!(pairs.len(), row.len());
            if row.is_empty() {
                continue;
            }
            non_empty += 1;
            assert!(
                (squared_norm(&row) - 1.0).abs() < 1e-12,
                "{routing:?} {}",
                squared_norm(&row)
            );
        }
    }
    assert!(non_empty >= 30, "only {non_empty} non-empty rows checked");
}

#[test]
fn an_empty_text_gives_an_empty_row() {
    for routing in [RoutingMode::Keep, RoutingMode::Strip, RoutingMode::Isolate] {
        let row = hasher(routing).row("");
        assert!(row.is_empty());
        assert_eq!(row, SparseRow::default());
    }
    assert!(!CharHasher::default().row("a").is_empty());
}

#[test]
fn features_that_cancel_are_dropped() {
    // One bucket: `G` is negative and `E` positive, so the unigrams of `GE` cancel.
    let unigrams = CharHasher::new(HashingSettings {
        buckets: 1,
        ngram_max: 1,
        routing: RoutingMode::Keep,
    })
    .expect("valid settings");
    assert!(unigrams.row("GE").is_empty());
    assert_row(&unigrams.row("GET"), &[0], &[1.0]);
    assert_row(&unigrams.row("G"), &[0], &[-1.0]);
}

#[test]
fn bucket_count_and_ngram_length_are_configurable() {
    let small = CharHasher::new(HashingSettings {
        buckets: 1_000,
        ..HashingSettings::default()
    })
    .expect("valid settings");
    // 0x8601ec8c mod 1000 = 36.
    assert_row(&small.row("a"), &[36], &[1.0]);
    assert_eq!(small.dimension(), 1_000);

    let unigrams = CharHasher::new(HashingSettings {
        ngram_max: 1,
        ..HashingSettings::default()
    })
    .expect("valid settings");
    let value = 1.0 / 2f64.sqrt();
    assert_row(&unigrams.row("ab"), &[60_556, 61_861], &[value, value]);
}

#[test]
fn unusable_settings_are_refused() {
    let with = |buckets, ngram_max| {
        CharHasher::new(HashingSettings {
            buckets,
            ngram_max,
            routing: RoutingMode::Isolate,
        })
    };
    assert_eq!(
        with(0, 3),
        Err(HashingError::BucketsOutOfRange { buckets: 0 })
    );
    assert_eq!(
        with(MAX_BUCKETS + 1, 3),
        Err(HashingError::BucketsOutOfRange {
            buckets: MAX_BUCKETS + 1
        })
    );
    assert_eq!(with(65_536, 0), Err(HashingError::NgramMaxZero));
    let largest = with(MAX_BUCKETS, 3).expect("the largest bucket count is valid");
    assert_eq!(largest.dimension(), 1 << 31);
    assert_eq!(largest.routing_offset(), Some(1 << 30));
    assert!(
        HashingError::BucketsOutOfRange { buckets: 0 }
            .to_string()
            .contains('0')
    );
}

#[test]
fn bytes_outside_ascii_and_control_bytes_are_hashed_as_bytes() {
    let row = CharHasher::default().row(ODD_TEXT);
    assert!(!row.is_empty());
    assert!((squared_norm(&row) - 1.0).abs() < 1e-12);
    // `é` is the two bytes C3 A9: two unigrams and one bigram, no feature for the char.
    let accent = CharHasher::default().row("é");
    assert_eq!(accent.len(), 3);
    // FNV-1a 64 of C3 A9 is 0x0ac21707b7181e01: bucket 7681.
    assert!(accent.indices().contains(&7_681));
    // Case and neighbouring bytes are distinct features.
    assert_ne!(
        CharHasher::default().row("select"),
        CharHasher::default().row("SELECT")
    );
}
