//! Starting and stopping the service, and its worker thread that runs one job after
//! the other.

use std::sync::atomic::Ordering;
use std::sync::{Arc, Condvar, Mutex, RwLock};

use l2d_core::resource::{ResourceGuard, set_busy_choice};
use l2d_core::{L2dError, MemoryBudget};

use super::ops::Worker;
use super::state::{Activity, JobState, Jobs, Registry, Shared, Task};
use super::wire::{CANCELLED, Fault};
use super::{ADAPTER_FIXED_BYTES, HostConfig, ScorerSource, Service, lock};
use super::{allocate, facets, inspect, ops, project, receipt, recommend, refine, relocate};

impl Service {
    /// Starts the service with its worker. `budget` is the one budget of the process;
    /// the adapter's share is held in it from here on.
    ///
    /// [`L2dError::Refused`] when that share does not fit or the work directory holds
    /// something; [`L2dError::InvalidInput`] for a configuration that cannot be used.
    pub fn start(
        config: HostConfig,
        mut budget: MemoryBudget,
        scorers: Box<dyn ScorerSource>,
    ) -> Result<Self, L2dError> {
        let invalid = |detail: String| L2dError::InvalidInput { detail };
        if config.project.is_empty() {
            return Err(invalid("the project identity is empty".into()));
        }
        let names = config
            .sources
            .iter()
            .map(|source| ("source", &source.name))
            .chain(
                config
                    .memberships
                    .iter()
                    .map(|membership| ("membership", &membership.name)),
            )
            .chain(
                config
                    .policies
                    .iter()
                    .map(|policy| ("policy", &policy.name)),
            );
        let mut seen: Vec<(&str, &String)> = Vec::new();
        for (kind, name) in names {
            let usable = (1..=64).contains(&name.len())
                && name
                    .bytes()
                    .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'.' | b'_' | b'-'));
            if !usable {
                return Err(invalid(format!(
                    "a {kind} name is 1 to 64 letters, digits, '.', '_' or '-'"
                )));
            }
            if seen.contains(&(kind, name)) {
                return Err(invalid(format!(
                    "the {kind} name '{name}' is registered twice"
                )));
            }
            seen.push((kind, name));
        }
        drop(seen);
        if let Some(receipts) = &config.receipts
            && (receipts.starts_with(&config.work_root) || config.work_root.starts_with(receipts))
        {
            return Err(invalid(
                "the receipt directory and the work directory are separate: the work \
                 directory is emptied with the service, and receipts outlive it"
                    .into(),
            ));
        }
        budget.require_whole(
            ADAPTER_FIXED_BYTES,
            "serving triager requests, their responses and the table of jobs",
        )?;
        budget.hold(budget.held_bytes().saturating_add(ADAPTER_FIXED_BYTES));
        let made_root = !config.work_root.exists();
        let failed = |error: std::io::Error| L2dError::Runtime {
            detail: format!(
                "preparing the work directory {} failed: {error}",
                config.work_root.display()
            ),
        };
        std::fs::create_dir_all(&config.work_root).map_err(failed)?;
        if std::fs::read_dir(&config.work_root)
            .map_err(failed)?
            .next()
            .is_some()
        {
            return Err(L2dError::Refused {
                reason: format!(
                    "the work directory {} is not empty; name an empty or absent one",
                    config.work_root.display()
                ),
            });
        }
        let shared = Arc::new(Shared {
            allowance: Mutex::new(config.evidence_allowance_bytes),
            usage: budget.usage(),
            held: std::sync::atomic::AtomicU64::new(budget.held_bytes()),
            config,
            registry: RwLock::new(Registry::default()),
            jobs: Mutex::new(Jobs::default()),
            changed: Condvar::new(),
            activity: Activity::default(),
        });
        let for_worker = shared.clone();
        let worker = std::thread::Builder::new()
            .name("triager-worker".into())
            .spawn(move || work(&for_worker, budget, scorers.as_ref()))
            .map_err(|error| L2dError::Runtime {
                detail: format!("starting the triager worker failed: {error}"),
            })?;
        Ok(Self {
            shared,
            worker: Some(worker),
            made_root,
        })
    }
}

impl Drop for Service {
    fn drop(&mut self) {
        lock(&self.shared.jobs).stop_all();
        self.shared.changed.notify_all();
        if let Some(worker) = self.worker.take() {
            let _ = worker.join();
        }
        // The artifacts go with the service, and with them their work directories.
        self.shared
            .registry
            .write()
            .unwrap_or_else(|held| held.into_inner())
            .clear();
        if self.made_root {
            let _ = std::fs::remove_dir(&self.shared.config.work_root);
        }
    }
}

/// The worker: takes one job after the other, admits it, runs it and commits what it
/// made.
fn work(shared: &Shared, mut budget: MemoryBudget, scorers: &dyn ScorerSource) {
    set_busy_choice(shared.config.busy);
    let mut dirs = 0u64;
    loop {
        // The next job that was not cancelled while it waited.
        let (id, task, cancel, progress, queued) = {
            let mut jobs = lock(&shared.jobs);
            loop {
                if jobs.shutdown {
                    return;
                }
                if let Some(id) = jobs.queue.pop_front() {
                    let Some(job) = jobs.get_mut(&id) else {
                        continue;
                    };
                    let task = job.task.take();
                    if job.cancel.load(Ordering::Relaxed) || task.is_none() {
                        job.state = JobState::Cancelled;
                        job.phase = "cancelled before it started";
                        job.outcome = Some(Err(Fault::new(
                            CANCELLED,
                            "the job was cancelled before it started",
                        )));
                        shared.changed.notify_all();
                        continue;
                    }
                    job.phase = "waiting for the host";
                    let taken = (
                        id.clone(),
                        task.expect("checked above"),
                        job.cancel.clone(),
                        job.progress.clone(),
                        job.queued,
                    );
                    break taken;
                }
                jobs = shared
                    .changed
                    .wait(jobs)
                    .unwrap_or_else(|held| held.into_inner());
            }
        };
        let mut base = shared.held.load(Ordering::Relaxed);
        budget.hold(base);
        // One heavy operation at a time across processes: the host lease, waited for
        // or refused with its holder, as the host configured.
        let guard = if task.reads_source() {
            match ResourceGuard::tracked("triager job", shared.config.busy, budget.usage()) {
                Ok(guard) => Some(guard),
                Err(error) => {
                    end(shared, &id, JobState::Failed, Err(Fault::from(error)));
                    continue;
                }
            }
        } else {
            None
        };
        if let Some(job) = lock(&shared.jobs).get_mut(&id) {
            job.state = JobState::Running;
            job.phase = match &task {
                Task::Open(_) => "reading the source",
                Task::Select(_) => "reading the source for a selection",
                Task::Compose(_) => "composing a view",
                Task::Evidence(_) => "reading one record",
                Task::Refine(_) => "refining patterns or neighbours",
                Task::Recommend(_) => "making a recommendation",
                Task::Allocate(_) => "allocating a review budget",
                Task::Save(_) => "saving a receipt",
                Task::Reopen(_) => "reopening a receipt",
                Task::Project(_) => "projecting the occurrences of the source",
                Task::Facets(_) => "counting fields or times of occurrences",
                Task::Drill(_) => "drilling into a field value or a time bucket",
            };
        }
        shared.changed.notify_all();
        shared.activity.jobs_started.fetch_add(1, Ordering::Relaxed);
        let queue_ms = queued.elapsed().as_millis() as u64;
        let mut moved: Option<relocate::Moved> = None;
        let ran = loop {
            let counted = relocate::Attempt::counted(shared);
            let ran = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                let mut worker = Worker {
                    shared,
                    budget: &mut budget,
                    scorers,
                    cancel: &cancel,
                    progress: &progress,
                    base,
                    dirs: &mut dirs,
                    queue_ms,
                    moved,
                };
                match &task {
                    Task::Open(task) => ops::open(&mut worker, task),
                    Task::Select(task) => ops::select(&mut worker, task),
                    Task::Compose(task) => ops::compose(&mut worker, task),
                    Task::Refine(task) => refine::run(&mut worker, task),
                    Task::Recommend(task) => recommend::run(&mut worker, task),
                    Task::Allocate(task) => allocate::allocate(&mut worker, task),
                    Task::Save(task) => receipt::save(&mut worker, task),
                    Task::Reopen(task) => receipt::reopen(&mut worker, task),
                    Task::Project(task) => project::run(&mut worker, task),
                    Task::Facets(task) => facets::run(&mut worker, task),
                    Task::Drill(task) => facets::drill(&mut worker, task),
                    Task::Evidence(task) => {
                        inspect::evidence_with_excerpt(&mut worker, task).map(|result| ops::Done {
                            result,
                            commit: None,
                        })
                    }
                }
            }));
            // A job refused for memory runs once more after the committed tables in
            // memory were moved to disk (task 3.4): nothing of it was committed, and
            // what it spent it spends after its last request to the budget.
            let refused = match ran {
                Ok(Err(fault)) if relocate::short_of_memory(&fault) => fault,
                ran => break ran,
            };
            if let Some(moved) = moved {
                break Ok(Err(relocate::refused_after(refused, moved)));
            }
            if let Some(job) = lock(&shared.jobs).get_mut(&id) {
                job.phase = "moving committed tables from memory to disk";
            }
            match relocate::make_room(shared, &mut budget, &mut dirs) {
                Ok(relocate::Room::Made(made)) => {
                    moved = Some(relocate::Moved {
                        refused: relocate::Attempt::since(shared, counted),
                        ..made
                    });
                    base = shared.held.load(Ordering::Relaxed);
                    budget.hold(base);
                    if let Some(job) = lock(&shared.jobs).get_mut(&id) {
                        job.phase = "running again after committed tables were moved to disk";
                    }
                }
                Ok(relocate::Room::Nothing) => break Ok(Err(refused)),
                Err(moving) => break Ok(Err(relocate::not_moved(refused, moving))),
            }
        };
        // A drill-down or a recommendation works with files of the host: its errors
        // are shown without the host's paths.
        let scrubbed = matches!(
            task,
            Task::Refine(_)
                | Task::Recommend(_)
                | Task::Allocate(_)
                | Task::Save(_)
                | Task::Reopen(_)
                | Task::Project(_)
                | Task::Facets(_)
                | Task::Drill(_)
        );
        let ran = match ran {
            Ok(Err(mut fault)) if scrubbed => {
                fault.message = shared.scrub(fault.message);
                Ok(Err(fault))
            }
            ran => ran,
        };
        // The task holds handles of the artifacts it worked on; it is let go before
        // the job is reported as ended.
        drop(task);
        let (state, outcome) = match ran {
            Ok(Ok(done)) => {
                if let Some(commit) = done.commit {
                    // Committed as a whole: the artifact is registered, and what it
                    // keeps is held from here on.
                    let held = base.saturating_add(commit.held());
                    let mut registry = shared
                        .registry
                        .write()
                        .unwrap_or_else(|held| held.into_inner());
                    commit.register(&mut registry);
                    shared.held.store(held, Ordering::Relaxed);
                }
                (JobState::Completed, Ok(done.result))
            }
            Ok(Err(fault)) if fault.code == CANCELLED => (JobState::Cancelled, Err(fault)),
            Ok(Err(fault)) => (JobState::Failed, Err(fault)),
            Err(_) => (
                JobState::Interrupted,
                Err(Fault::new(
                    "interrupted",
                    "the job ended abnormally; nothing of it was committed, and what was \
                     committed before stays usable",
                )),
            ),
        };
        budget.hold(shared.held.load(Ordering::Relaxed));
        if let Some(guard) = guard
            && let Err(error) = guard.finish()
        {
            eprintln!("triager: recording the resources of a job failed: {error}");
        }
        end(shared, &id, state, outcome);
    }
}

fn end(shared: &Shared, id: &str, state: JobState, outcome: Result<String, Fault>) {
    if let Some(job) = lock(&shared.jobs).get_mut(id) {
        job.state = state;
        job.phase = "ended";
        // A kept fault is bounded: the table's share does not depend on a message.
        job.outcome = Some(outcome.map_err(Fault::bounded));
    }
    shared.changed.notify_all();
}
