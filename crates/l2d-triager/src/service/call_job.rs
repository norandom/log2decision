//! The request of `triager_job`, and how a call starts a job and waits for it.

use std::sync::MutexGuard;
use std::sync::atomic::Ordering;
use std::time::Instant;

use serde_json::json;

use super::state::{Jobs, Keyed, Task};
use super::wire;
use super::wire::{Fault, VERSION};
use super::{Args, Reply, Service, lock};

impl Service {
    pub(super) fn job(&self, args: &Args<'_>) -> Result<Reply, Fault> {
        args.only(&["v", "job", "action"])?;
        let cancel = match args.required_text("action")? {
            "status" => false,
            "cancel" => true,
            _ => return Err(Fault::invalid("`action` is `status` or `cancel`")),
        };
        let id = args.required_text("job")?;
        let jobs = lock(&self.shared.jobs);
        let job = jobs.get(id).ok_or_else(|| {
            Fault::new(
                "unknown_handle",
                format!(
                    "`{}` names no job of this project and server",
                    wire::clip(id, 80).0
                ),
            )
        })?;
        if cancel && !job.state.ended() {
            job.cancel.store(true, Ordering::Relaxed);
            self.shared.changed.notify_all();
        }
        Ok(Reply::ok(self.shared.job_status(id, job)))
    }

    // --- Jobs ------------------------------------------------------------------------

    /// Queues `task`, or finds the job of the same idempotency key and payload, and
    /// waits for it as long as the host configured.
    pub(super) fn start_job(
        &self,
        tool: &'static str,
        task: Task,
        key: Option<(String, String)>,
    ) -> Result<Reply, Fault> {
        self.start_job_when(tool, task, key, || Ok(()))
    }

    /// [`Service::start_job`] with `admit` asked once it is known that the call is no
    /// replay, before the job is queued.
    pub(super) fn start_job_when(
        &self,
        tool: &'static str,
        task: Task,
        key: Option<(String, String)>,
        admit: impl FnOnce() -> Result<(), Fault>,
    ) -> Result<Reply, Fault> {
        let mut jobs = lock(&self.shared.jobs);
        if let Some((key, digest)) = &key
            && let Keyed::Job(id) = jobs.keyed(key, digest)?
        {
            return Ok(self.await_job(jobs, &id));
        }
        admit()?;
        let id = jobs.add(&self.shared.config.project, tool, task, key)?;
        self.shared.changed.notify_all();
        Ok(self.await_job(jobs, &id))
    }

    fn await_job(&self, mut jobs: MutexGuard<'_, Jobs>, id: &str) -> Reply {
        let deadline = self
            .shared
            .config
            .inline_wait
            .map(|wait| Instant::now() + wait);
        loop {
            let Some(job) = jobs.get(id) else {
                return Reply::fault(&Fault::runtime("a job left the table while it was awaited"));
            };
            if job.state.ended() {
                return match &job.outcome {
                    Some(Ok(result)) => Reply::ok(result.clone()),
                    Some(Err(fault)) => Reply::fault(fault),
                    None => Reply::fault(&Fault::runtime("a job ended without an outcome")),
                };
            }
            match deadline {
                None => {
                    jobs = self
                        .shared
                        .changed
                        .wait(jobs)
                        .unwrap_or_else(|held| held.into_inner());
                }
                Some(deadline) => {
                    let now = Instant::now();
                    if now >= deadline {
                        return Reply::ok(
                            json!({"v": VERSION, "status": "running", "job": id}).to_string(),
                        );
                    }
                    jobs = self
                        .shared
                        .changed
                        .wait_timeout(jobs, deadline - now)
                        .unwrap_or_else(|held| held.into_inner())
                        .0;
                }
            }
        }
    }
}
