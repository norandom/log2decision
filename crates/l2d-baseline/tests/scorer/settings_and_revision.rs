//! Section Settings and revision, with its banner: every setting changes the revision,
//! the revision is the documented hash of settings, weights and bias, and a fit stopped
//! at the iteration cap is a scorer that says so.

use super::*;

// ---------------------------------------------------------------------------------------
// Settings and revision
// ---------------------------------------------------------------------------------------

#[test]
fn every_setting_changes_the_revision() {
    let logs = synthetic(30, 30, 0);
    let base = small();
    let variants = [
        (
            "buckets",
            BaselineSettings {
                buckets: 2_048,
                ..base
            },
        ),
        (
            "ngram_max",
            BaselineSettings {
                ngram_max: 2,
                ..base
            },
        ),
        (
            "routing strip",
            BaselineSettings {
                routing: RoutingMode::Strip,
                ..base
            },
        ),
        (
            "routing isolate",
            BaselineSettings {
                routing: RoutingMode::Isolate,
                ..base
            },
        ),
        ("l2", BaselineSettings { l2: 0.5, ..base }),
        (
            "max_iter",
            BaselineSettings {
                max_iter: base.max_iter + 1,
                ..base
            },
        ),
        (
            "tolerance",
            BaselineSettings {
                tolerance: base.tolerance * 2.0,
                ..base
            },
        ),
    ];
    let mut revisions = BTreeSet::new();
    let reference = fit(&logs, &base);
    assert_eq!(reference.revision().len(), 40);
    assert!(reference.revision().bytes().all(|b| b.is_ascii_hexdigit()));
    revisions.insert(reference.revision().to_string());
    for (name, settings) in variants {
        let scorer = fit(&logs, &settings);
        assert_eq!(scorer.settings(), &settings);
        assert!(
            revisions.insert(scorer.revision().to_string()),
            "changing {name} left the revision unchanged"
        );
    }
}

#[test]
fn the_revision_is_the_documented_hash_of_settings_weights_and_bias() {
    let scorer = fitted_small();
    let settings = scorer.settings();
    let mut bytes = Vec::new();
    bytes.extend_from_slice(b"l2d-baseline-scorer/1\n");
    bytes.extend_from_slice(&settings.buckets.to_le_bytes());
    bytes.push(settings.ngram_max);
    bytes.push(0); // keep
    bytes.extend_from_slice(&settings.l2.to_bits().to_le_bytes());
    bytes.extend_from_slice(&settings.max_iter.to_le_bytes());
    bytes.extend_from_slice(&settings.tolerance.to_bits().to_le_bytes());
    bytes.extend_from_slice(&(scorer.weights().len() as u64).to_le_bytes());
    for weight in scorer.weights() {
        bytes.extend_from_slice(&weight.to_bits().to_le_bytes());
    }
    bytes.extend_from_slice(&scorer.bias().to_bits().to_le_bytes());
    assert_eq!(REVISION_DOMAIN_BYTES, 22);
    assert_eq!(scorer.revision(), &content_sha256(&bytes)[..40]);
}

const REVISION_DOMAIN_BYTES: usize = b"l2d-baseline-scorer/1\n".len();

#[test]
fn a_fit_stopped_at_the_iteration_cap_is_a_scorer_that_says_so() {
    let (logs, _) = fixture();
    let settings = BaselineSettings {
        max_iter: 2,
        ..small()
    };
    let scorer = fit(logs, &settings);
    let report = scorer.fit_report();
    assert_eq!(report.termination, Termination::IterationCap);
    assert_eq!(report.iterations, 2);
    assert!(report.gradient_norm > settings.tolerance);
    assert!(!scorer.gradient_converged());

    // The visibility survives saving and loading.
    let scratch = Scratch::new("capped");
    let dir = scorer.save(&scratch.paths(), "capped").unwrap();
    let loaded = BaselineScorer::load(&dir).unwrap();
    assert_eq!(loaded.fit_report(), report);
    assert!(!loaded.gradient_converged());
}
