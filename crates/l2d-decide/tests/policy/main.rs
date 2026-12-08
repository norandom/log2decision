//! Task 2.20 exercises policy through a real SQLite store and fitted MarkSet scorer.
use l2d_baseline::markscore::{MarkFitSettings, fit_from_marks};
use l2d_baseline::redact::RedactionInput;
use l2d_baseline::{BaselineScorer, BaselineSettings};
use l2d_core::{
    EncoderIdentity, Label, LogRecord, LogsFrame, MarkQuery, MarkSet, MemoryBudget, MemorySettings,
    ProjectPaths,
};
use l2d_decide::close_enough::*;

use l2d_decide::exploration::{CharacterTrigram, ExplorationEncoder, Representation};
use l2d_store::{LogFlags, Store, VectorOrigin, rows_frame};

fn budget() -> MemoryBudget {
    MemoryBudget::observe_with(&MemorySettings::default(), || Ok(8 * 1024 * 1024 * 1024)).unwrap()
}
struct Fixture {
    paths: ProjectPaths,
    store: Store,
    bad: MarkSet,
    good: MarkSet,
    scorer: BaselineScorer,
    // Declared last so SQLite closes before the temporary directory is removed.
    _directory: tempfile::TempDir,
}
fn fixture() -> Fixture {
    let directory = tempfile::tempdir().unwrap();
    let paths = ProjectPaths::new(directory.path());
    let identity = EncoderIdentity {
        name: "fixture".into(),
        revision: "a".repeat(64),
        dimension: 2,
    };
    let mut store =
        Store::create(&paths, "history", VectorOrigin::without_release(&identity)).unwrap();
    let rows: Vec<_> = (0..16)
        .map(|i| LogRecord {
            text: format!(
                "GET /endpoint value={} item={i}",
                if i < 6 {
                    "BAD attack"
                } else if i < 12 {
                    "GOOD benign"
                } else {
                    "unreviewed"
                }
            ),
            label: Label::Unknown,
            group: if i == 4 {
                None
            } else if (6..12).contains(&i) {
                Some("endpoint0".into())
            } else {
                Some(format!("endpoint{}", i % 2))
            },
            first_position: i,
            occurrences: if i == 0 { 900 } else { 1 },
        })
        .collect();
    add(&mut store, "first", &rows);
    let mut b = budget();
    let bad = MarkSet::mark_store(
        "bad",
        Label::Bad,
        MarkQuery::Phrase {
            phrase: "BAD".into(),
        },
        &store,
        &mut b,
    )
    .unwrap();
    let good = MarkSet::mark_store(
        "good",
        Label::Good,
        MarkQuery::Phrase {
            phrase: "GOOD".into(),
        },
        &store,
        &mut b,
    )
    .unwrap();
    let scorer = fit(&store, &bad, Some(&good));
    Fixture {
        paths,
        store,
        bad,
        good,
        scorer,
        _directory: directory,
    }
}
fn add(store: &mut Store, source: &str, rows: &[LogRecord]) {
    let identity = store.identity().clone();
    let logs = LogsFrame::from_records(rows).unwrap();
    let vectors = vec![1.; rows.len() * 2];
    let frame = rows_frame(
        &logs,
        source,
        &vectors,
        2,
        &vec![LogFlags::default(); rows.len()],
    )
    .unwrap();
    store
        .add_with(
            &frame,
            VectorOrigin::without_release(&identity),
            &mut budget(),
        )
        .unwrap();
}
fn fit(store: &Store, marks: &MarkSet, other: Option<&MarkSet>) -> BaselineScorer {
    fit_from_marks(
        marks,
        other,
        RedactionInput::Store(store),
        &MarkFitSettings {
            baseline: BaselineSettings {
                buckets: 1024,
                ..Default::default()
            },
            group_key: None,
        },
        &mut budget(),
    )
    .unwrap()
    .scorer
}
fn settings() -> ReachSettings {
    ReachSettings {
        radius: 0.45,
        top_k: 30,
        minimum_labelled_support: 2,
        expected_profile: CharacterTrigram.profile().into(),
    }
}

use l2d_decide::policy::{Queue, Reason, TriagePolicy};
fn policy() -> TriagePolicy {
    TriagePolicy {
        version: "synthetic-v1".into(),
        selection_provenance: "synthetic fixtures; exploratory only".into(),
        low: 0.0,
        high: 0.01,
        corroboration: 2,
        reach: settings(),
        require_calibration: false,
        review_budget: 4,
        unknown_slots: 1,
        unsupported_slots: None,
        audit_slots: 1,
        audit_seed: 42,
    }
}

use l2d_decide::conformal::points_frame;
use l2d_decide::policy::{
    Allocation, CalibrationEvidence, PolicyInput, PolicyReport, triage_policy,
};
use l2d_decide::{CalibrationPoint, CalibrationSettings, ConformalCalibrator, ScorerKind};

mod memory;
mod reservations;
mod routing;
mod saved_reports;
mod unsupported_and_refused;

fn inputs() -> Vec<PolicyInput> {
    vec![
        PolicyInput {
            id: "a".into(),
            text: "GET /endpoint value=BAD attack item=0".into(),
            group: Some("endpoint0".into()),
        },
        PolicyInput {
            id: "b".into(),
            text: "GET /endpoint value=GOOD benign item=6".into(),
            group: Some("endpoint0".into()),
        },
        PolicyInput {
            id: "c".into(),
            text: "unrelated totally remote".into(),
            group: None,
        },
    ]
}
