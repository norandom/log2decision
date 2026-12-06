//! Opens an immutable, local projection of evidence already retained by the analyst.

use std::fs::File;
use std::io::Read;
use std::path::Path;

use l2d_core::input::content_sha256;
use l2d_core::marks::InputInterpretation;
use l2d_core::{L2dError, MemoryBudget};
use l2d_decide::policy::{PolicyReport, Queue};
use serde::Deserialize;

use crate::flow::{CProducer, Dataset, Occurrence, Recommendation, Record};

const DEMO: &[u8] = include_bytes!("../fixtures/auth-demo.json");
const MAX_REPORT_BYTES: u64 = 16 * 1024 * 1024;
const MAX_RECORDS: usize = 25_000;

#[derive(Deserialize)]
#[serde(rename_all = "snake_case")]
enum DemoOpinion {
    Recommend,
    Pass,
    Abstain,
}

#[derive(Deserialize)]
struct DemoRow {
    id: String,
    text: String,
    score: f64,
    opinion: Option<DemoOpinion>,
    reason: Option<String>,
    events: Vec<(String, String)>,
}

/// The public synthetic sign-in fixture from the analyst walkthrough.
pub fn demo() -> Dataset {
    let rows: Vec<DemoRow> = serde_json::from_slice(DEMO).expect("compiled auth demo fixture");
    let records = rows
        .into_iter()
        .map(|row| Record {
            id: row.id,
            text: row.text,
            score: row.score,
            recommendation: match row.opinion {
                Some(DemoOpinion::Recommend) => Recommendation::In,
                Some(DemoOpinion::Pass) => Recommendation::Out,
                Some(DemoOpinion::Abstain) | None => Recommendation::Unknown,
            },
            reason: row
                .reason
                .unwrap_or_else(|| "Outside the fixture recommendation batch.".into()),
            occurrences: row
                .events
                .into_iter()
                .map(|(host, minute)| Occurrence {
                    host: Some(host),
                    time: Some(format!("2026-11-18T{minute}:00Z")),
                    count: 1,
                })
                .collect(),
        })
        .collect();
    Dataset {
        title: "Synthetic sign-in walkthrough".into(),
        provenance: "Public design fixture · fixture-score · fixture-review issued batch on A minus B · synthetic UTC occurrences".into(),
        source_revision: content_sha256(DEMO),
        c_producer: CProducer::Fixture,
        occurrences_known: true,
        records,
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PolicyMembership {
    NoRecommendations,
    /// Saved Investigate and Review routes are in C, including unsupported cases sent to Review.
    InvestigateOrReview,
}

pub fn load_report(path: &Path, budget: &MemoryBudget) -> Result<Dataset, L2dError> {
    load_report_with_membership(path, budget, PolicyMembership::NoRecommendations)
}

/// The JSON length is known before decoding. The expansion estimate follows the
/// saved policy loader's 32x charge for input, parsed support, and working memory.
pub fn load_report_with_membership(
    path: &Path,
    budget: &MemoryBudget,
    membership: PolicyMembership,
) -> Result<Dataset, L2dError> {
    let io_error = |e| L2dError::Runtime {
        detail: format!("reading policy report {}: {e}", path.display()),
    };
    let file = File::open(path).map_err(|e| match e.kind() {
        std::io::ErrorKind::NotFound => L2dError::Missing {
            item: "policy report".into(),
            expected_at: path.to_owned(),
        },
        _ => io_error(e),
    })?;
    let metadata = file.metadata().map_err(io_error)?;
    if !metadata.is_file() {
        return Err(L2dError::InvalidInput {
            detail: "Expected a saved policy report in a regular file.".into(),
        });
    }
    let len = metadata.len();
    if len > MAX_REPORT_BYTES {
        return Err(L2dError::Refused {
            reason: format!(
                "Report is {len} bytes. Open a smaller saved policy report (maximum {MAX_REPORT_BYTES} bytes)."
            ),
        });
    }
    let needed = (len + 1) * 32 + 1024 * 1024;
    budget.require_whole(needed, "opening a saved triager policy report")?;
    let mut bytes = Vec::with_capacity(len as usize + 1);
    file.take(len + 1)
        .read_to_end(&mut bytes)
        .map_err(io_error)?;
    if bytes.len() as u64 != len {
        return Err(L2dError::Refused {
            reason: "Policy report changed size while opening.".into(),
        });
    }
    project(&bytes, membership).map_err(|detail| L2dError::InvalidInput { detail })
}

fn project(bytes: &[u8], membership: PolicyMembership) -> Result<Dataset, String> {
    let report: PolicyReport = serde_json::from_slice(bytes)
        .map_err(|e| format!("Expected a saved l2d triage policy report: {e}"))?;
    if report.decisions.len() > MAX_RECORDS {
        return Err(format!(
            "Report has {} distinct originals. Open a smaller saved report (maximum {MAX_RECORDS} originals).",
            report.decisions.len()
        ));
    }
    let report = report.validate_saved().map_err(|e| e.to_string())?;
    if [
        &report.actual_profile,
        &report.evidence_revision,
        &report.scorer_revision,
    ]
    .iter()
    .any(|revision| revision.trim().is_empty())
    {
        return Err("Missing saved profile, scorer or evidence revision.".into());
    }
    let source = match &report.query_source {
        Some(source) => {
            if source.path.trim().is_empty() || !is_digest(&source.content_sha256) {
                return Err(
                    "Missing source path or invalid source SHA-256 in the policy report.".into(),
                );
            }
            let interpretation = match (&source.archive_entries, &source.interpretation) {
                (_, None) => "interpretation unrecorded".into(),
                (None, Some(InputInterpretation::FileRowsV1 { sha256 })) if is_digest(sha256) => {
                    format!("file rows {sha256}")
                }
                (Some(entries), Some(InputInterpretation::ArchiveLinesV1 { max_record_bytes }))
                    if *max_record_bytes > 0 =>
                {
                    format!(
                        "archive entry patterns {entries:?}, max record {max_record_bytes} bytes"
                    )
                }
                _ => return Err("Inconsistent source interpretation in the policy report.".into()),
            };
            for row in &report.decisions {
                if l2d_store::log_id(&source.path, &row.input.text) != row.input.id {
                    return Err(
                        "A policy original ID differs from its saved source path and text.".into(),
                    );
                }
            }
            format!(
                "{} · SHA-256 {} · {interpretation}",
                source.path, source.content_sha256
            )
        }
        None => "Report-local IDs; query source was not recorded".into(),
    };
    let (c_producer, producer) = match membership {
        PolicyMembership::NoRecommendations => (CProducer::Unavailable, "C unavailable"),
        PolicyMembership::InvestigateOrReview => (
            CProducer::PolicyInvestigateOrReview,
            "C = Venn Investigate or Review",
        ),
    };
    let provenance = format!(
        "{source}\nSaved policy {} · {}\nA uses the saved mark-set diagnostic ratio · scorer {}\nHistory {} · vector profile {}\nSaved qualification: {}\n{producer}. The TUI creates a new analyst work set. The original policy allocation is recorded in the report.",
        report.policy.version,
        report.policy.selection_provenance,
        report.scorer_revision,
        report.evidence_revision,
        report.actual_profile,
        report.qualification,
    );
    let records = report.decisions.into_iter().map(|row| {
        let recommendation = match membership {
            PolicyMembership::NoRecommendations => Recommendation::Unknown,
            PolicyMembership::InvestigateOrReview => match row.queue {
                Queue::Investigate | Queue::Review => Recommendation::In,
                Queue::LowPriority => Recommendation::Out,
            },
        };
        let actionable = row.score.actionable_ratio.map_or_else(|| "withheld".to_owned(), |n| n.to_string());
        let group = row.input.group.as_deref().unwrap_or("unrecorded");
        let comparison = if row.score.comparison_class_assumed { "assumed" } else { "explicit" };
        let reason = format!(
            "{producer}. Saved policy {:?} ({:?}). Actionable ratio {actionable}. Comparison class {comparison}. Endpoint group: {group}. {}",
            row.queue, row.reason, row.explanation,
        );
        Record {
            id: row.input.id,
            text: row.input.text,
            score: f64::from(row.score.diagnostic_ratio),
            recommendation,
            reason,
            occurrences: Vec::new(),
        }
    }).collect();
    Ok(Dataset {
        title: format!(
            "{} · A diagnostic mark-set · {producer}",
            report.policy.version
        ),
        provenance,
        source_revision: content_sha256(bytes),
        c_producer,
        occurrences_known: false,
        records,
    })
}

fn is_digest(value: &str) -> bool {
    value.len() == 64 && value.bytes().all(|byte| byte.is_ascii_hexdigit())
}

#[cfg(test)]
mod tests;
