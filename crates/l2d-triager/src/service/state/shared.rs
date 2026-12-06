//! What the caller threads and the worker share: the configuration, the registry,
//! the jobs, the work counters and the disclosure allowance.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Condvar, Mutex, RwLock};

use l2d_core::memory::MemoryUsage;
use serde_json::{Value, json};

use super::super::HostConfig;
use super::super::wire::{Fault, VERSION};
use super::{Job, JobState, Jobs, Registry, Snapshot};

/// Counters over the life of the server: what a replay must leave unchanged.
#[derive(Default)]
pub(crate) struct Activity {
    pub archive_scans: AtomicU64,
    /// The unpacked bytes of the entries whose inflation a read of a source started.
    pub bytes_unpacked: AtomicU64,
    pub rows_scored: AtomicU64,
    pub scorer_loads: AtomicU64,
    pub membership_reads: AtomicU64,
    /// Originals given to an encoder for a neighbour search.
    pub rows_encoded: AtomicU64,
    /// Judgments a model client submitted and the service accepted.
    pub genai_rows_submitted: AtomicU64,
    /// Records issued to a model client in batches.
    pub genai_rows_issued: AtomicU64,
    pub jobs_started: AtomicU64,
    pub evidence_bytes: AtomicU64,
    /// Receipts written, and receipts reopened.
    pub receipts_saved: AtomicU64,
    pub receipts_opened: AtomicU64,
    /// Tool calls answered, and the bytes of their MCP tool results.
    pub calls: AtomicU64,
    pub bytes_returned: AtomicU64,
    /// Calls refused as not served by this revision.
    pub unsupported: AtomicU64,
    /// Committed tables moved from memory to disk to make room for a job, and the
    /// memory their memory forms took (task 3.4).
    pub tables_moved: AtomicU64,
    pub bytes_moved: AtomicU64,
}

/// How many counters of [`Activity::work`] there are.
pub(crate) const WORK_COUNTERS: usize = 9;

impl Activity {
    /// The counters a job moves when it does work, by the names the overview gives
    /// them: what a refused attempt of a job states it moved (task 3.4).
    pub fn work(&self) -> [(&'static str, &AtomicU64); WORK_COUNTERS] {
        [
            ("archive_scans", &self.archive_scans),
            ("bytes_unpacked", &self.bytes_unpacked),
            ("rows_scored", &self.rows_scored),
            ("scorer_loads", &self.scorer_loads),
            ("membership_reads", &self.membership_reads),
            ("rows_encoded", &self.rows_encoded),
            ("genai_rows_issued", &self.genai_rows_issued),
            ("genai_rows_submitted", &self.genai_rows_submitted),
            ("evidence_bytes_disclosed", &self.evidence_bytes),
        ]
    }
}

/// Whether `bytes` of text of a source may be shown under `profile`: always to the
/// local analyst or a local model; to a hosted development client only of a source
/// the host declared a public fixture, and within what is `left` of the allowance.
pub(crate) fn disclosable(
    profile: crate::service::DisclosureProfile,
    public_fixture: bool,
    left: u64,
    bytes: u64,
) -> Result<(), Fault> {
    match profile {
        crate::service::DisclosureProfile::PrivateLocal => Ok(()),
        crate::service::DisclosureProfile::PublicDevelopment if !public_fixture => Err(Fault::new(
            "disclosure_refused",
            "the host runs the public-development profile and this source is not declared \
             a public fixture; nothing of its text is shown or issued",
        )),
        crate::service::DisclosureProfile::PublicDevelopment if bytes > left => Err(Fault::new(
            "disclosure_refused",
            format!(
                "this would show {bytes} bytes of evidence and the allowance of this session \
                 has {left} left; counts, handles and memberships stay available"
            ),
        )),
        crate::service::DisclosureProfile::PublicDevelopment => Ok(()),
    }
}

/// What the adapter threads and the worker share.
pub(crate) struct Shared {
    pub config: HostConfig,
    pub registry: RwLock<Registry>,
    pub jobs: Mutex<Jobs>,
    /// Signalled when a job is queued, changes state or the server ends.
    pub changed: Condvar,
    pub activity: Activity,
    /// Under the public-development profile: the evidence bytes still to disclose.
    pub allowance: Mutex<u64>,
    pub usage: MemoryUsage,
    /// What the service holds in the budget between jobs.
    pub held: AtomicU64,
}

impl Shared {
    pub fn activity(&self) -> Value {
        let mut counters = json!({
            "jobs_started": self.activity.jobs_started.load(Ordering::Relaxed),
            "receipts_saved": self.activity.receipts_saved.load(Ordering::Relaxed),
            "receipts_opened": self.activity.receipts_opened.load(Ordering::Relaxed),
            "tables_moved_to_disk": self.activity.tables_moved.load(Ordering::Relaxed),
            "bytes_moved_to_disk": self.activity.bytes_moved.load(Ordering::Relaxed),
        });
        for (name, counter) in self.activity.work() {
            counters[name] = json!(counter.load(Ordering::Relaxed));
        }
        counters
    }

    /// What the session was answered so far: tool calls, the bytes of their MCP tool
    /// results, and the calls refused as not served by this revision.
    pub fn session(&self) -> Value {
        json!({
            "calls": self.activity.calls.load(Ordering::Relaxed),
            "bytes_returned": self.activity.bytes_returned.load(Ordering::Relaxed),
            "unsupported_refusals": self.activity.unsupported.load(Ordering::Relaxed),
        })
    }

    /// The evidence bytes this session may still disclose; `None` without a limit.
    pub fn remaining_evidence(&self) -> Option<u64> {
        match self.config.profile {
            crate::service::DisclosureProfile::PrivateLocal => None,
            crate::service::DisclosureProfile::PublicDevelopment => Some(
                *self
                    .allowance
                    .lock()
                    .unwrap_or_else(|held| held.into_inner()),
            ),
        }
    }

    /// The disclosure block of a result about `snapshot`.
    pub fn disclosure(&self, snapshot: &Snapshot) -> Value {
        json!({
            "profile": self.config.profile.name(),
            "source_class": if snapshot.public { "public_fixture" } else { "private" },
            "excerpts": true,
            "remaining_evidence_bytes": self.remaining_evidence(),
        })
    }

    /// Admits showing `bytes` of text of `snapshot`'s source to this session, and
    /// counts them against its allowance: templates, proposed queries and the excerpts
    /// of an issued batch, as the excerpt of one record is counted.
    pub fn disclose(&self, snapshot: &Snapshot, bytes: u64) -> Result<(), Fault> {
        let mut left = self
            .allowance
            .lock()
            .unwrap_or_else(|held| held.into_inner());
        disclosable(self.config.profile, snapshot.public, *left, bytes)?;
        if self.config.profile == crate::service::DisclosureProfile::PublicDevelopment {
            *left -= bytes;
        }
        self.activity
            .evidence_bytes
            .fetch_add(bytes, Ordering::Relaxed);
        Ok(())
    }

    /// The disclosure block of a result that shows `bytes` of evidence, as it will
    /// read once they are counted: a result is built and found to fit before the
    /// allowance is spent on it.
    pub fn disclosure_after(&self, snapshot: &Snapshot, bytes: u64) -> Value {
        let mut disclosure = self.disclosure(snapshot);
        if let Some(left) = self.remaining_evidence() {
            disclosure["remaining_evidence_bytes"] = json!(left.saturating_sub(bytes));
        }
        disclosure
    }

    /// `text` with the paths of the host taken out: the work directory, and every
    /// source, policy and membership file the host registered, in the spelling the
    /// host gave and in their resolved one. An error of a drill-down or a
    /// recommendation job goes through this before a client sees it.
    pub fn scrub(&self, text: String) -> String {
        let config = &self.config;
        let mut hidden: Vec<(String, &str)> = Vec::new();
        let mut hide = |path: &std::path::Path, what: &'static str| {
            let given = path.to_string_lossy().into_owned();
            if let Ok(resolved) = std::fs::canonicalize(path) {
                let resolved = resolved.to_string_lossy().into_owned();
                if let Some(plain) = resolved.strip_prefix(r"\\?\") {
                    hidden.push((plain.to_string(), what));
                }
                hidden.push((resolved, what));
            }
            hidden.push((given, what));
        };
        hide(&config.work_root, "<work directory>");
        if let Some(receipts) = &config.receipts {
            hide(receipts, "<receipt directory>");
        }
        for source in &config.sources {
            hide(&source.path, "<source>");
        }
        for policy in &config.policies {
            hide(&policy.path, "<policy file>");
        }
        for membership in &config.memberships {
            hide(&membership.path, "<membership file>");
        }
        // The longest first, so that a path inside another is not left in halves.
        hidden.sort_by_key(|(path, _)| std::cmp::Reverse(path.len()));
        let mut text = text;
        for (path, what) in hidden {
            if path.len() >= 3 && text.contains(&path) {
                text = text.replace(&path, what);
            }
        }
        text
    }

    /// The status of a job as `triager_job` returns it.
    pub fn job_status(&self, id: &str, job: &Job) -> String {
        let report = self.usage.report();
        let mut status = json!({
            "v": VERSION,
            "job": id,
            "status": job.status(),
            "tool": job.tool,
            "phase": job.phase,
            "progress": {
                "batches": job.progress.batches.load(Ordering::Relaxed),
                "rows": job.progress.rows.load(Ordering::Relaxed),
                "spilled": job.progress.spilled.load(Ordering::Relaxed),
            },
            "admitted": {
                "memory_limit_bytes": report.memory_limit_bytes,
                "counted_peak_bytes": report.counted_peak_bytes,
            },
        })
        .to_string();
        // The committed result is spliced in as it was returned, not parsed again.
        match &job.outcome {
            Some(Ok(result)) if job.state == JobState::Completed => {
                status.pop();
                status.push_str(",\"result\":");
                status.push_str(result);
                status.push('}');
            }
            Some(Err(fault)) => {
                let payload: Value = serde_json::from_str(&fault.payload()).unwrap_or_default();
                status.pop();
                status.push_str(",\"error\":");
                status.push_str(&payload["error"].to_string());
                status.push('}');
            }
            _ => {}
        }
        status
    }
}
