//! Triager task 1.1: one scope over a file, selected archive entries or a store, and
//! exact joins of existing selection, score and policy keys to its originals
//! (requirements 1.1, 1.2, 1.3 and 6.2).

use std::io::Write;
use std::path::{Path, PathBuf};

use l2d_core::selections::{Member, SearchQuery, SearchSettings, SelectionSet};
use l2d_core::{
    ArchivePosition, EncoderIdentity, InputAdapter, L2dError, Label, LabelledAdapter,
    LabelledFormat, LinesAdapter, LogRecord, LogsFrame, MarkedSource, MemoryBudget, MemorySettings,
    ProjectPaths, ZipInputSettings,
};
use l2d_decide::policy::PolicyReport;
use l2d_store::{LogFlags, Store, VectorOrigin, log_id, rows_frame};
use l2d_triager::scope::{
    IndexPlacement, JoinError, Locator, NativeKey, Original, OriginalId, Scope, ScopeSettings, Unit,
};
use serde_json::{Value, json};

mod changes;
mod joins;
mod limits;
mod scores;
mod store;

const GIB: u64 = 1024 * 1024 * 1024;

fn budget() -> MemoryBudget {
    budget_of(None)
}

fn budget_of(max_batch_rows: Option<u64>) -> MemoryBudget {
    let settings = MemorySettings {
        max_batch_rows,
        ..MemorySettings::default()
    };
    MemoryBudget::observe_with(&settings, || Ok(8 * GIB)).unwrap()
}

fn archive(dir: &Path, name: &str, entries: &[(&str, &[u8])]) -> PathBuf {
    let path = dir.join(name);
    let mut writer = zip::ZipWriter::new(std::fs::File::create(&path).unwrap());
    for (entry, content) in entries {
        writer
            .start_file(*entry, zip::write::SimpleFileOptions::default())
            .unwrap();
        writer.write_all(content).unwrap();
    }
    writer.finish().unwrap();
    path
}

fn file(dir: &Path, name: &str, content: &str) -> PathBuf {
    let path = dir.join(name);
    std::fs::write(&path, content).unwrap();
    path
}

fn settings(dir: &Path, name: &str) -> ScopeSettings {
    ScopeSettings::new(dir.join(name))
}

/// What a join handed out, as plain values to compare between runs.
type Joined = Vec<(u64, u64, String)>;

fn joined_selection(scope: &Scope, selection: &SelectionSet) -> Result<Joined, JoinError> {
    let mut rows = Joined::new();
    let report = scope.join_selection(selection, &mut budget(), |_, original| {
        rows.push((
            original.id.0,
            original.occurrences,
            original.native_id.to_hex(),
        ));
        Ok(())
    })?;
    assert_eq!(report.keys, rows.len() as u64);
    assert_eq!(report.originals, rows.len() as u64);
    assert_eq!(
        report.occurrences,
        rows.iter().map(|row| row.1).sum::<u64>()
    );
    Ok(rows)
}

fn joined_policy(scope: &Scope, report: &PolicyReport) -> Result<Joined, JoinError> {
    let mut rows = Joined::new();
    scope.join_policy(report, &mut budget(), |decision, original| {
        assert_eq!(decision.input.id, original.native_id.to_hex());
        rows.push((
            original.id.0,
            original.occurrences,
            original.native_id.to_hex(),
        ));
        Ok(())
    })?;
    Ok(rows)
}

/// A saved policy report over `source` with one decision per text, as the CLI writes
/// it: every ID is `log_id` of the source path and the original text.
fn policy_report(source: Option<Value>, decisions: &[(String, &str)]) -> PolicyReport {
    let decisions: Vec<Value> = decisions
        .iter()
        .map(|(id, text)| {
            json!({
                "input": {"id": id, "text": text, "group": null},
                "score": {"kind": "mark-set", "revision": "scorer-v1", "comparison_class_assumed": true,
                          "diagnostic_ratio": 0.75, "actionable_ratio": null},
                "vector": null, "queue": "Review", "reason": "Unsupported",
                "explanation": "incompatible exploration profile; actionable ratio withheld",
                "allocation": null
            })
        })
        .collect();
    let mut report = json!({
        "format": 1,
        "policy": {
            "version": "test-v1", "selection_provenance": "synthetic test", "low": 0.2, "high": 0.8,
            "corroboration": 1,
            "reach": {"radius": 0.2, "top_k": 2, "minimum_labelled_support": 1, "expected_profile": "expected"},
            "require_calibration": false, "review_budget": 4, "unknown_slots": 1, "audit_slots": 1, "audit_seed": 5
        },
        "eligibility": l2d_decide::policy::ELIGIBILITY,
        "allocation_rule": l2d_decide::policy::ALLOCATION,
        "scorer_revision": "scorer-v1", "evidence_revision": "history-v1", "actual_profile": "incompatible",
        "calibration": "Missing",
        "qualification": "Exploratory; qualification incomplete. Policy mechanics and local support do not establish deployment quality.",
        "decisions": decisions,
        "unknown": {"configured": 1, "selected": 0, "unused": 1},
        "general": {"configured": 2, "selected": 0, "unused": 2},
        "audit": {"configured": 1, "selected": 0, "unused": 1},
        "deferred": 0
    });
    if let Some(source) = source {
        report["query_source"] = source;
    }
    serde_json::from_value(report).unwrap()
}

/// The query source the CLI records for a policy over the scope's own source: the
/// path as the reader was given it, and the scope's bytes, filter and interpretation.
fn policy_source(scope: &Scope, path: &Path) -> Value {
    let MarkedSource::Input(input) = scope.source() else {
        panic!("a policy names a file or an archive");
    };
    json!({
        "path": path.to_string_lossy(),
        "content_sha256": input.content_sha256,
        "archive_entries": input.archive_entries,
        "interpretation": input.interpretation,
    })
}

fn open_archive(path: &Path, zip: &ZipInputSettings, settings: &ScopeSettings) -> Scope {
    Scope::open_archive(path, zip, settings, &mut budget())
        .unwrap()
        .0
}

fn search_archive(path: &Path, zip: &ZipInputSettings, query: SearchQuery) -> SelectionSet {
    SelectionSet::search_archive(
        "found",
        query,
        SearchSettings::default(),
        path,
        zip,
        &mut budget(),
    )
    .unwrap()
    .0
}

/// Three entries with texts repeated inside and across them.
fn mixed_archive(dir: &Path) -> PathBuf {
    let entry = |from: u64, rows: u64| -> Vec<u8> {
        (from..from + rows)
            .map(|index| {
                let n = index % 2_500;
                format!(
                    "{} request {n} from 203.0.113.{}\n",
                    if n % 7 == 0 { "denied" } else { "served" },
                    n % 250
                )
            })
            .collect::<String>()
            .into_bytes()
    };
    archive(
        dir,
        "mixed.zip",
        &[
            ("first.log", &entry(0, 3_000)),
            ("second.log", &entry(1_500, 3_000)),
            ("third.log", &entry(0, 4_000)),
        ],
    )
}

fn identity() -> EncoderIdentity {
    EncoderIdentity {
        name: "bytecnn".to_string(),
        revision: "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef".to_string(),
        dimension: 4,
    }
}

fn store(root: &Path, name: &str, rows: &[(&str, u32)]) -> Store {
    let records: Vec<LogRecord> = rows
        .iter()
        .enumerate()
        .map(|(index, (text, occurrences))| LogRecord {
            text: (*text).to_string(),
            label: Label::Unknown,
            group: None,
            first_position: index as u64 + 1,
            occurrences: *occurrences,
        })
        .collect();
    let logs = LogsFrame::from_records(&records).unwrap();
    let vectors: Vec<f32> = rows.iter().flat_map(|_| [1.0, 0.0, 0.0, 0.0]).collect();
    let flags = vec![LogFlags::default(); rows.len()];
    let frame = rows_frame(&logs, "synthetic", &vectors, 4, &flags).unwrap();
    let identity = identity();
    let origin = VectorOrigin::without_release(&identity);
    let paths = ProjectPaths::new(root);
    Store::create(&paths, name, origin)
        .unwrap()
        .add_with(&frame, origin, &mut budget())
        .unwrap();
    Store::open(&paths, name).unwrap()
}
