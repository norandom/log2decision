//! The Venn policy: the routes, reasons and allocations a decision keeps as its value,
//! the read of a saved policy report within its charge, and the producer that joins its
//! decisions to a scope.

use std::fs::File;
use std::io::Read;
use std::time::Instant;

use l2d_core::L2dError;
use l2d_decide::policy::{
    Allocation, CalibrationEvidence, PolicyDecision, PolicyReport, Queue, Reason,
};
use serde_json::{Map, Value, json};

use super::super::ops::{Commit, Cost, Done, Listed, Worker, select_listed};
use super::super::state::{Population, Producer};
use super::super::wire::{self, Fault};
use super::{MAX_POLICY_BYTES, VennMembership};
use crate::scope::JoinError;

// --- The Venn policy -----------------------------------------------------------------------

pub(super) const QUEUES: [&str; 3] = ["investigate", "review", "low_priority"];
pub(super) const REASONS: [&str; 5] = [
    "unsupported",
    "disagreement",
    "high_corroborated",
    "low_corroborated",
    "uncertain",
];
const ALLOCATIONS: [&str; 5] = [
    "deferred",
    "unknown_conflict",
    "general",
    "low_priority_audit",
    "unsupported",
];

/// What a decision keeps beside its state, as one small whole number.
pub(super) fn venn_value(
    queue: usize,
    reason: usize,
    allocation: usize,
    actionable: bool,
    assumed: bool,
) -> f32 {
    (1 + queue
        + 3 * reason
        + 15 * allocation
        + 75 * usize::from(actionable)
        + 150 * usize::from(assumed)) as f32
}

/// The route, reason and allocation a Venn set keeps for a decided record.
pub(crate) fn venn_detail(value: f32) -> Option<Value> {
    if !(1.0..=300.0).contains(&value) || value.fract() != 0.0 {
        return None;
    }
    let code = value as usize - 1;
    let allocation = (code / 15) % 5;
    Some(json!({
        "route": QUEUES[code % 3],
        "reason": REASONS[(code / 3) % 5],
        "allocation": if allocation == 0 { Value::Null } else { json!(ALLOCATIONS[allocation]) },
        "deferred_by_policy": allocation == 0,
        "actionable_ratio": if (code / 75) % 2 == 1 { "present" } else { "withheld" },
        "comparison_class": if code / 150 == 1 { "assumed" } else { "explicit" },
        "kind": "suggested route; not a reviewed outcome",
    }))
}

/// The route, the reason and the allocation of a decision, as indices of [`QUEUES`],
/// [`REASONS`] and [`ALLOCATIONS`].
pub(super) fn decision_indices(decision: &PolicyDecision) -> (usize, usize, usize) {
    let queue = match decision.queue {
        Queue::Investigate => 0,
        Queue::Review => 1,
        Queue::LowPriority => 2,
    };
    let reason = match decision.reason {
        Reason::Unsupported => 0,
        Reason::Disagreement => 1,
        Reason::HighCorroborated => 2,
        Reason::LowCorroborated => 3,
        Reason::Uncertain => 4,
    };
    let allocation = match decision.allocation {
        None => 0,
        Some(Allocation::UnknownConflict) => 1,
        Some(Allocation::General) => 2,
        Some(Allocation::LowPriorityAudit) => 3,
        Some(Allocation::Unsupported) => 4,
    };
    (queue, reason, allocation)
}

/// What reading a saved policy report of `len` bytes is charged: the charge of the
/// project's saved policy loader, for the file, its parsed evidence, the working
/// memory of its validation and the states its decisions become.
pub(super) fn policy_charge(len: u64) -> u64 {
    (len + 1) * 32 + 1024 * 1024
}

/// Reads the report in `file`, of `len` bytes, parses it and validates it as the
/// project's loader does. Returns it with the SHA-256 of the file. The caller holds
/// [`policy_charge`].
///
/// Why a file is no report is told by position and kind only: a policy report holds
/// text of the logs it decided, and the host's file is not the client's to read. The
/// detail goes to the host's diagnostics.
pub(super) fn read_policy(
    name: &str,
    file: File,
    len: u64,
) -> Result<(PolicyReport, String), Fault> {
    let mut bytes = Vec::with_capacity(len as usize + 1);
    file.take(len + 1)
        .read_to_end(&mut bytes)
        .map_err(|error| policy_unread(name, "reading", &error))?;
    if bytes.len() as u64 != len {
        return Err(Fault::refused(format!(
            "the policy report `{name}` changed size while it was read; nothing was committed"
        )));
    }
    let content_sha256 = l2d_core::input::content_sha256(&bytes);
    let report: PolicyReport = serde_json::from_slice(&bytes).map_err(|error| {
        eprintln!("triager: the policy `{name}` does not parse: {error}");
        Fault::refused(format!(
            "the file registered as the policy `{name}` is no saved `l2d triage` policy \
             report: it does not parse at line {} column {} ({:?}); nothing was committed",
            error.line(),
            error.column(),
            error.classify()
        ))
    })?;
    drop(bytes);
    let report = report.validate_saved().map_err(|error| {
        eprintln!("triager: the policy `{name}` does not validate: {error}");
        Fault::refused(format!(
            "the file registered as the policy `{name}` does not pass the validation of a \
             saved `l2d triage` policy report (its format, routes, identities, revisions and \
             allocations are recomputed and compared); the host's diagnostics state which \
             check. Nothing was committed"
        ))
    })?;
    Ok((report, content_sha256))
}

/// Why the decisions of a report were not joined to a snapshot, without the paths
/// of the host: the report's and the snapshot's source paths are not shown.
fn join_fault(error: JoinError) -> Fault {
    match error {
        JoinError::PolicyPath { .. } => Fault::refused(
            "the policy report derived its IDs from another source path than the snapshot \
             was opened at; this needs a new producer receipt or a replay with the original \
             path. Nothing was joined",
        ),
        JoinError::Path { .. } => Fault::refused(
            "the policy report was made on another source location than the snapshot; \
             nothing was joined",
        ),
        other => Fault::from(L2dError::from(other)),
    }
}

/// Why the file registered as the policy `name` could not be read. The path is the
/// host's and is not shown.
fn policy_unread(name: &str, doing: &str, error: &std::io::Error) -> L2dError {
    L2dError::Refused {
        reason: format!(
            "{doing} the file the host registered as the policy `{name}` failed ({:?}); \
             nothing was committed",
            error.kind()
        ),
    }
}

pub(super) fn venn(
    worker: &mut Worker<'_>,
    scope: &Population,
    name: &str,
    path: &std::path::Path,
    membership: VennMembership,
    started: Instant,
) -> Result<Done, Fault> {
    let base = worker.base;
    worker.budget.hold(base);
    let file = File::open(path).map_err(|error| policy_unread(name, "opening", &error))?;
    let len = file
        .metadata()
        .map_err(|error| policy_unread(name, "reading the size of", &error))?
        .len();
    if len > MAX_POLICY_BYTES {
        return Err(Fault::refused(format!(
            "the policy report `{name}` has {len} bytes, and a report of at most \
             {MAX_POLICY_BYTES} bytes is read; nothing was committed"
        )));
    }
    let needed = policy_charge(len);
    worker
        .budget
        .require_whole(needed, "reading a saved Venn policy report")?;
    worker.budget.hold(base.saturating_add(needed));
    let (report, content_sha256) = read_policy(name, file, len)?;
    let snapshot = scope.snapshot().clone();
    let mut listing: Vec<(u64, u8, f32)> = Vec::with_capacity(report.decisions.len());
    let (mut routes, mut reasons, mut allocations) = ([0u64; 3], [0u64; 5], [0u64; 5]);
    let mut scorer_kind = Value::Null;
    snapshot
        .scope
        .join_policy(&report, worker.budget, |decision, original| {
            let (queue, reason, allocation) = decision_indices(decision);
            routes[queue] += 1;
            reasons[reason] += 1;
            allocations[allocation] += 1;
            if scorer_kind.is_null() {
                scorer_kind = serde_json::to_value(decision.score.kind).unwrap_or_default();
            }
            let is_in = match membership {
                VennMembership::InvestigateOrReview => queue < 2,
                VennMembership::Investigate => queue == 0,
            };
            listing.push((
                original.id.0,
                u8::from(is_in),
                venn_value(
                    queue,
                    reason,
                    allocation,
                    decision.score.actionable_ratio.is_some(),
                    decision.score.comparison_class_assumed,
                ),
            ));
            Ok(())
        })
        .map_err(join_fault)?;
    let calibration = match &report.calibration {
        CalibrationEvidence::Missing => json!({"state": "missing"}),
        CalibrationEvidence::Invalid { revision, .. } => {
            json!({"state": "invalid", "revision": wire::display(revision, 80).0})
        }
        CalibrationEvidence::Compatible {
            revision,
            error_rate,
        } => json!({"state": "compatible", "revision": wire::display(revision, 80).0,
                    "error_rate": error_rate}),
    };
    let short = |text: &str| wire::display(text, 160).0;
    let scorer_revision = report.scorer_revision.clone();
    let depends_on = json!([
        {"kind": "scorer", "scorer_kind": scorer_kind, "revision": short(&scorer_revision)},
        {"kind": "history", "revision": short(&report.evidence_revision)},
        {"kind": "vector_profile", "revision": short(&report.actual_profile)},
    ]);
    let described = json!({
        "kind": "recommend",
        "version": 1,
        "method": "venn",
        "policy": name,
        "content_sha256": content_sha256,
        "bytes": len,
        "membership": membership.name(),
        "predicate": match membership {
            VennMembership::InvestigateOrReview => "route is investigate or review",
            VennMembership::Investigate => "route is investigate",
        },
        "policy_version": short(&report.policy.version),
        "selection_provenance": short(&report.policy.selection_provenance),
        "eligibility": short(&report.eligibility),
        "allocation_rule": short(&report.allocation_rule),
        "calibration": calibration,
        "qualification": short(&report.qualification),
        "depends_on": depends_on,
        "decisions": report.decisions.len(),
    });
    drop(report);
    let count = |names: &[&str], counts: &[u64]| -> Value {
        Value::Object(
            names
                .iter()
                .zip(counts)
                .map(|(name, count)| ((*name).to_string(), json!(count)))
                .collect(),
        )
    };
    let mut extra = Map::new();
    extra.insert(
        "policy".into(),
        json!({
            "decisions": listing.len(),
            "routes": count(&QUEUES, &routes),
            "reasons": count(&REASONS, &reasons),
            "allocations": count(&ALLOCATIONS, &allocations),
            "kind": "suggested routes; no analyst mark is created",
        }),
    );
    let mut cost = Cost::new(started);
    cost.set("policy_bytes_read", len);
    let listed = Listed {
        scope,
        producer: Producer::Venn {
            described,
            scorer_revision,
        },
        with_values: true,
        reason: "outside_producer_coverage",
        extra,
        held: needed,
        cost,
    };
    let (result, set) = select_listed(worker, listed, &mut |put| {
        listing
            .iter()
            .try_for_each(|(position, code, value)| put(*position, *code, *value))
    })?;
    Ok(Done {
        result,
        commit: set.map(Commit::Set),
    })
}
