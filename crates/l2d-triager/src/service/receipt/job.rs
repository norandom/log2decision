//! The context every phase of one receipt job shares.

use std::time::Instant;

use super::super::HostConfig;
use super::super::ops::Worker;
use super::super::state::Shared;

/// One receipt job as its phases share it: the worker it runs on, its task and when it
/// started. Every phase borrows it whole, as one argument.
pub(super) struct Job<'job, 'w, T> {
    /// The worker the job runs on: its budget, its cancel flag and its work directory.
    pub(super) worker: &'job mut Worker<'w>,
    /// What the job was asked to do: a [`super::SaveTask`] or a [`super::ReopenTask`].
    pub(super) task: &'job T,
    /// When the job started, for the elapsed time its cost states.
    pub(super) started: Instant,
}

impl<'job, 'w, T> Job<'job, 'w, T> {
    /// Starts the clock of the job of `task` on `worker`.
    pub(super) fn start(worker: &'job mut Worker<'w>, task: &'job T) -> Self {
        Self {
            started: Instant::now(),
            worker,
            task,
        }
    }

    /// The service the job runs in: its configuration, its registry and its counters.
    pub(super) fn shared(&self) -> &'w Shared {
        self.worker.shared
    }

    /// What the host configured: the project, the sources, the receipt directory.
    pub(super) fn config(&self) -> &'w HostConfig {
        &self.worker.shared.config
    }
}
