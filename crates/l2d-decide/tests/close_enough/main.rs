//! Task 2.8: a real SQLite store, saved MarkSets and fitted character scorer.
use l2d_baseline::markscore::{MarkFitSettings, fit_from_marks};
use l2d_baseline::redact::RedactionInput;
use l2d_baseline::{BaselineScorer, BaselineSettings};
use l2d_core::{
    EncoderIdentity, Label, LogRecord, LogsFrame, MarkQuery, MarkSet, MemoryBudget, MemorySettings,
    ProjectPaths,
};
use l2d_decide::close_enough::*;
use l2d_decide::conformal::points_frame;
use l2d_decide::exploration::{CharacterTrigram, ExplorationEncoder, Representation};
use l2d_decide::{CalibrationPoint, CalibrationSettings, ConformalCalibrator, Scorer, ScorerKind};
use l2d_store::{LogFlags, Store, VectorOrigin, rows_frame};

// The one test on the real NPU (ignored) stays here at its path: a child would hold only it.
mod encoder_faults;
mod refusals;
mod support;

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

#[test]
#[ignore = "requires pinned 2.17 artifacts and reference NPU/runtime"]
fn actual_npu_grouping_and_mark_score_use_the_same_pinned_profile() {
    use l2d_encoder::hierarchy::{HierarchicalSession, PROFILE, SESSION_BYTES};
    use std::path::PathBuf;
    let f = fixture();
    let mut b = budget();
    let history = MarkHistory::from_store(&f.store, &f.bad, Some(&f.good), &mut b).unwrap();
    let package = PathBuf::from(std::env::var_os("L2D_HG_FIXTURE").expect("L2D_HG_FIXTURE"));
    let runtime = PathBuf::from(std::env::var_os("L2D_RUNTIME_DIR").expect("L2D_RUNTIME_DIR"));
    let work = PathBuf::from(std::env::var_os("L2D_NPU_WORK_DIR").expect("L2D_NPU_WORK_DIR"));
    let mut session =
        HierarchicalSession::open(&package, &runtime, &work.join("cache"), &b).unwrap();
    b.hold(b.held_bytes() + SESSION_BYTES);
    // Radius 2 is a wiring test setting, not an operational qualification threshold.
    let s = ReachSettings {
        radius: 2.,
        top_k: 30,
        minimum_labelled_support: 2,
        expected_profile: PROFILE.into(),
    };
    let groups = group_marks(&history, &s, &mut session, &mut b).unwrap();
    assert_eq!(groups.groups.len(), 1);
    assert_eq!(groups.groups[0].size, 6);
    let query = "GET /endpoint value=BAD attack item=new";
    let out = close_enough(
        &history,
        query,
        Some("endpoint0"),
        &f.scorer,
        None,
        &s,
        &mut session,
        &mut b,
    )
    .unwrap();
    assert_eq!(out.ratio, Some(f.scorer.ratio(query)));
    assert_eq!(out.bad.count, 6);
    assert_eq!(out.good.count, 6);
    let q = session.encode(query).unwrap().unwrap();
    for hit in &out.neighbours {
        let v = session.encode(&hit.text).unwrap().unwrap();
        assert_eq!(
            hit.distance,
            l2d_decide::exploration::cosine_distance(&q, &v).unwrap()
        );
    }
    let long = close_enough(
        &history,
        &"é".repeat(513),
        None,
        &f.scorer,
        None,
        &s,
        &mut session,
        &mut b,
    )
    .unwrap();
    assert!(long.ratio.is_none());
    println!(
        "actual NPU profile={PROFILE}; groups={}, labelled={}, counted_peak={}",
        groups.groups.len(),
        out.bad.count + out.good.count,
        b.usage().report().counted_peak_bytes
    );
}
