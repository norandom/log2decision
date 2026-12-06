//! The table of jobs with their tasks, states and idempotency keys.

use std::collections::{HashMap, VecDeque};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use super::super::wire::Fault;

/// What a job does, with every handle resolved before it was scheduled.
pub(crate) enum Task {
    Open(crate::service::ops::OpenTask),
    Select(crate::service::ops::SelectTask),
    Compose(crate::service::ops::ComposeTask),
    Evidence(crate::service::inspect::EvidenceTask),
    Refine(crate::service::refine::RefineTask),
    Recommend(crate::service::recommend::RecommendTask),
    Allocate(crate::service::allocate::AllocateTask),
    Save(crate::service::receipt::SaveTask),
    Reopen(crate::service::receipt::ReopenTask),
    /// An occurrence projection: with an open of its source, or a re-scan. The new
    /// tasks are boxed so that a job's record, which keeps its task, stays the size it was.
    Project(Box<crate::service::project::ProjectTask>),
    /// The fields or the histogram of a population.
    Facets(Box<crate::service::facets::FacetTask>),
    /// A drill into a field value or a time bucket.
    Drill(Box<crate::service::facets::DrillTask>),
}

impl Task {
    /// Whether the task reads a source or runs one of the project's heavy operations
    /// and so takes the host lease. Composing a view, allocating, saving or reopening a
    /// receipt, taking or collecting the submissions of a run and the field and time
    /// views read committed state or a receipt only.
    pub fn reads_source(&self) -> bool {
        match self {
            Task::Compose(_)
            | Task::Allocate(_)
            | Task::Save(_)
            | Task::Reopen(_)
            | Task::Facets(_)
            | Task::Drill(_) => false,
            Task::Recommend(task) => task.reads_source(),
            _ => true,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum JobState {
    Waiting,
    Running,
    Cancelled,
    Completed,
    Interrupted,
    Failed,
}

impl JobState {
    pub fn ended(self) -> bool {
        !matches!(self, JobState::Waiting | JobState::Running)
    }
}

/// What a running job shows of itself.
#[derive(Default)]
pub(crate) struct Progress {
    pub batches: AtomicU64,
    pub rows: AtomicU64,
    pub spilled: AtomicBool,
}

pub(crate) struct Job {
    pub tool: &'static str,
    pub state: JobState,
    pub phase: &'static str,
    pub cancel: Arc<AtomicBool>,
    pub progress: Arc<Progress>,
    /// The committed result, or why there is none.
    pub outcome: Option<Result<String, Fault>>,
    pub task: Option<Task>,
    /// When the job was queued: what it waited is part of its cost.
    pub queued: std::time::Instant,
    key: Option<String>,
}

impl Job {
    /// The state a client sees: a cancellation that was asked for and not yet taken
    /// is its own state.
    pub fn status(&self) -> &'static str {
        match self.state {
            JobState::Waiting | JobState::Running if self.cancel.load(Ordering::Relaxed) => {
                "cancel_requested"
            }
            JobState::Waiting => "waiting",
            JobState::Running => "running",
            JobState::Cancelled => "cancelled",
            JobState::Completed => "completed",
            JobState::Interrupted => "interrupted",
            JobState::Failed => "failed",
        }
    }
}

/// The most jobs kept, ended ones included, and the most that wait for the worker.
pub(crate) const MAX_JOBS: usize = 64;
pub(crate) const MAX_QUEUED: usize = 8;
/// The most bytes of an idempotency key.
pub(crate) const MAX_KEY_BYTES: usize = 128;

#[derive(Default)]
pub(crate) struct Jobs {
    jobs: HashMap<String, Job>,
    /// Every kept job, oldest first.
    order: VecDeque<String>,
    /// The jobs the worker has not taken yet.
    pub queue: VecDeque<String>,
    /// Key to the digest of its payload and its job.
    keys: HashMap<String, (String, String)>,
    next: u64,
    pub shutdown: bool,
}

/// What a job-starting call finds under its idempotency key.
pub(crate) enum Keyed {
    /// No job, or one that ended without a committed result: the call starts one.
    Free,
    /// The job of the same payload.
    Job(String),
}

impl Jobs {
    pub fn get(&self, id: &str) -> Option<&Job> {
        self.jobs.get(id)
    }

    pub fn get_mut(&mut self, id: &str) -> Option<&mut Job> {
        self.jobs.get_mut(id)
    }

    /// Looks `key` up for a payload with `digest`. The same key with another payload
    /// conflicts.
    pub fn keyed(&self, key: &str, digest: &str) -> Result<Keyed, Fault> {
        let Some((known, id)) = self.keys.get(key) else {
            return Ok(Keyed::Free);
        };
        if known != digest {
            return Err(Fault::new(
                "idempotency_conflict",
                "this idempotency key was used with another payload; a key names one \
                 request, so nothing was started",
            ));
        }
        match self.jobs.get(id) {
            Some(job)
                if matches!(
                    job.state,
                    JobState::Waiting | JobState::Running | JobState::Completed
                ) =>
            {
                Ok(Keyed::Job(id.clone()))
            }
            _ => Ok(Keyed::Free),
        }
    }

    /// Adds a job for the worker. The oldest ended job makes room when the table is
    /// full; with nothing ended, or too many waiting, the call is refused.
    pub fn add(
        &mut self,
        project: &str,
        tool: &'static str,
        task: Task,
        key: Option<(String, String)>,
    ) -> Result<String, Fault> {
        if self.shutdown {
            return Err(Fault::refused("the server is ending; nothing was started"));
        }
        if self.queue.len() >= MAX_QUEUED {
            return Err(Fault::new(
                "too_many_jobs",
                format!(
                    "{MAX_QUEUED} jobs wait for the one that is running; poll or cancel one \
                     with `triager_job` before starting another"
                ),
            ));
        }
        if self.order.len() >= MAX_JOBS {
            let ended = self
                .order
                .iter()
                .position(|id| self.jobs.get(id).is_none_or(|job| job.state.ended()));
            let Some(at) = ended else {
                return Err(Fault::new(
                    "too_many_jobs",
                    format!("{MAX_JOBS} jobs are kept and none of them has ended"),
                ));
            };
            if let Some(id) = self.order.remove(at)
                && let Some(job) = self.jobs.remove(&id)
                && let Some(key) = job.key
                && self.keys.get(&key).is_some_and(|(_, of)| *of == id)
            {
                self.keys.remove(&key);
            }
        }
        self.next += 1;
        let id = crate::service::wire::handle("job", project, &[&self.next.to_string()]);
        if let Some((key, digest)) = &key {
            self.keys.insert(key.clone(), (digest.clone(), id.clone()));
        }
        self.jobs.insert(
            id.clone(),
            Job {
                tool,
                state: JobState::Waiting,
                phase: "queued",
                cancel: Arc::new(AtomicBool::new(false)),
                progress: Arc::new(Progress::default()),
                outcome: None,
                task: Some(task),
                queued: std::time::Instant::now(),
                key: key.map(|(key, _)| key),
            },
        );
        self.order.push_back(id.clone());
        self.queue.push_back(id.clone());
        Ok(id)
    }

    /// Asks every job that has not ended to stop, and lets the tasks not yet taken go.
    pub fn stop_all(&mut self) {
        self.shutdown = true;
        self.queue.clear();
        for job in self.jobs.values_mut() {
            job.cancel.store(true, Ordering::Relaxed);
            job.task = None;
        }
    }
}
