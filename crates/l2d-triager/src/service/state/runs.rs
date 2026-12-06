//! Refinements and recommendation runs with their batches and submissions.

use std::path::PathBuf;
use std::sync::{Arc, Mutex};

use super::super::membership::State;
use super::Set;

/// One immutable revision of the pattern catalogue of a filter selection: the
/// project's `PatternRefinement`, kept as the file its own `save` writes and loaded
/// under the budget by every action on it. A split or a merge makes another one.
pub(crate) struct Refinement {
    pub handle: String,
    /// The selection whose members it groups.
    pub set: Arc<Set>,
    /// The refinement it was split or merged from.
    pub parent: Option<String>,
    /// The revision the project's refinement states of itself.
    pub revision: String,
    /// `refinement.json` in a directory of its own, removed with the refinement.
    pub path: PathBuf,
    pub disk_bytes: u64,
    pub result: String,
    pub held: u64,
}

impl Drop for Refinement {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.path);
        if let Some(dir) = self.path.parent() {
            let _ = std::fs::remove_dir(dir);
        }
    }
}

/// The outcome of one judgment, as the code its record has in a collected set.
pub(crate) const OUTCOMES: [(&str, u8); 3] = [
    ("recommend", State::In as u8),
    ("pass", State::Out as u8),
    ("abstain", crate::service::membership::ABSTAINED),
];

/// One judgment of a submission: an issued record, its outcome and the reason given.
pub(crate) struct Judgment {
    pub position: u64,
    pub code: u8,
    pub reason: String,
}

/// An accepted submission for one issued batch.
pub(crate) struct Submission {
    pub batch: usize,
    /// The digest of the payload: the same payload again is a retry, not another
    /// submission.
    pub digest: String,
    /// By position ascending.
    pub judgments: Vec<Judgment>,
    /// The batches the run had issued when the submission was taken: a retry
    /// collects over the same ones.
    pub batches_then: usize,
}

/// An issued batch: the records a model client may judge, and nothing else.
pub(crate) struct Batch {
    pub handle: String,
    /// The issued records, by position ascending.
    pub positions: Vec<u64>,
    /// The digest of the projected evidence the batch was issued with.
    pub input_sha256: String,
    /// One more than the submissions accepted for the batch.
    pub revision: u64,
}

/// What a run has issued and collected so far. It only grows.
#[derive(Default)]
pub(crate) struct RunState {
    pub batches: Vec<Batch>,
    pub submissions: Vec<Submission>,
    /// The model and the prompt revision the first submission reported; every later
    /// one must report the same.
    pub model: Option<(String, String)>,
    /// The row after the last record issued: the next batch goes on from there.
    pub next_row: u64,
    pub excerpt_bytes: u64,
}

/// The most batches of one run, and the most submissions accepted for one batch.
pub(crate) const MAX_BATCHES: usize = 64;
pub(crate) const MAX_BATCH_SUBMISSIONS: u64 = 8;

/// A recommendation run over one candidate scope: issued batches and the submissions
/// collected for them (interface.md, "For GenAI recommendations").
pub(crate) struct Run {
    pub handle: String,
    pub name: String,
    /// The candidate scope: no record outside it is issued, and no submission
    /// outside it fills coverage.
    pub scope: Arc<Set>,
    /// Whether batches carry excerpts.
    pub excerpts: bool,
    pub state: Mutex<RunState>,
}

impl Run {
    pub fn state(&self) -> std::sync::MutexGuard<'_, RunState> {
        self.state.lock().unwrap_or_else(|held| held.into_inner())
    }
}
