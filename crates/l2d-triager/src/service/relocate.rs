//! Room for a job when memory runs short (triager task 3.4, requirements 1.2, 6.2 and
//! 6.3): the committed tables a set or a projection keeps in memory are moved to the
//! work directory, and the job that was refused for memory runs once more.
//!
//! A new table is placed in memory whenever the budget admits it, so tables committed
//! earlier can take what a later job needs, although the same job completes when they
//! are on disk (`--tables-on-disk`). When a job is refused for memory, the worker moves
//! every committed table of at least [`MIN_MOVE_BYTES`] that is still in memory: the
//! membership and scores of sets, and the occurrence tables of projections, superseded
//! ones included. Each table is moved with [`Table::move_to_disk`]: its bytes, and with
//! them the handle, revision, membership and order of what owns it, do not change, and
//! readers keep reading throughout. The move asks the budget for its own share before
//! it allocates anything, then the disk for all of the tables; a disk without room
//! moves nothing and the job's refusal states both figures. The memory form of a table
//! is released from what the service holds only once the disk form is published and no
//! read uses the memory form.
//!
//! Every refusal for memory that is not one for disk ([`short_of_memory`]) moves the
//! tables, also when the job then needs more than their move freed: what a job will
//! need cannot be read from its first refusal, since a job that falls back to a cheaper
//! path reports the refusal of the first. Such a job has still caused the move, and the
//! tables stay on disk, as tables are not moved back.
//!
//! The job that ran again states what was moved before it (`cost.moved_to_disk`), with
//! every work counter its refused attempt moved (`refused_attempt`, the counters of
//! [`super::state::Activity::work`]: `archive_scans`, `bytes_unpacked`, `rows_scored`,
//! `scorer_loads`, `membership_reads`, `rows_encoded`, `genai_rows_issued`,
//! `genai_rows_submitted`, `evidence_bytes_disclosed`). The server counts that attempt
//! too: a scorer loaded before the refusal is a load, and a read refused after it had
//! started is a read. The overview counts the moves of the server
//! (`activity.tables_moved_to_disk`, `activity.bytes_moved_to_disk`). Tables are not
//! moved back.

use std::sync::Arc;
use std::sync::atomic::Ordering;

use l2d_core::MemoryBudget;
use l2d_core::memory::exact;
use serde_json::{Map, Value, json};

use super::ops::registry;
use super::state::{Registry, Shared, WORK_COUNTERS};
use super::tables::{SetDir, Table, require_disk};
use super::wire::Fault;

/// The least a table must take in memory to be moved: a smaller one frees little more
/// than a move holds while it runs.
pub(crate) const MIN_MOVE_BYTES: u64 = 64 * 1024;
/// What a move holds while it runs: the directory and the file it makes, their paths,
/// the handle of the file and the text of a refusal for disk.
pub(crate) const MOVE_FIXED_BYTES: u64 = 16 * 1024;
/// What the disk form of a moved table keeps in memory: its path, its file and its
/// share of the directory. It stays held; the rest of the memory form is released.
pub(crate) const DISK_FORM_BYTES: u64 = 2 * 1024;

/// What a move to disk moved: tables, and the memory their memory forms took; and what
/// the refused attempt of the job it was made for counted.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct Moved {
    pub tables: u64,
    pub bytes: u64,
    pub refused: Attempt,
}

/// The work counters of the server ([`super::state::Activity::work`]) at one time, or
/// what they moved by between two.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct Attempt([u64; WORK_COUNTERS]);

impl Attempt {
    /// The server's work counters now.
    pub fn counted(shared: &Shared) -> Self {
        Self(
            shared
                .activity
                .work()
                .map(|(_, counter)| counter.load(Ordering::Relaxed)),
        )
    }

    /// What the work counters moved by since `before`.
    pub fn since(shared: &Shared, before: Self) -> Self {
        let mut moved = Self::counted(shared).0;
        for (now, then) in moved.iter_mut().zip(before.0) {
            *now = now.saturating_sub(then);
        }
        Self(moved)
    }

    /// Each counter by the name the overview gives it.
    pub fn describe(&self, shared: &Shared) -> Value {
        let mut counters = Map::new();
        for ((name, _), value) in shared.activity.work().into_iter().zip(self.0) {
            counters.insert(name.into(), json!(value));
        }
        Value::Object(counters)
    }
}

impl Moved {
    pub fn describe(&self, shared: &Shared) -> Value {
        json!({"tables": self.tables, "bytes": self.bytes,
               "refused_attempt": self.refused.describe(shared)})
    }
}

/// Whether `fault` is a refusal that more memory could lift: one the budget gave with
/// its figures, which name the memory limit, and not one for disk. A refusal for disk can
/// name the memory limit too (the reader's, when its deduplication goes on on disk), and
/// every one of them, of the reader, the scope's index and the tables, states what it
/// needs "of disk space": moving tables onto a disk that is short would not help.
pub(crate) fn short_of_memory(fault: &Fault) -> bool {
    fault.code == "refused"
        && fault.message.contains("memory limit")
        && !fault.message.contains("of disk space")
}

/// What [`make_room`] did.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Room {
    /// The tables were moved.
    Made(Moved),
    /// No committed table is in memory to move.
    Nothing,
}

/// Calls `each` with the tables worth moving of every committed artifact that has
/// any, and the names their files take.
fn tables_of<'r>(
    registry: &'r Registry,
    mut each: impl FnMut(&[(&'r Table, &'static str)]) -> Result<(), Fault>,
) -> Result<(), Fault> {
    let worth = |table: &(&Table, &'static str)| table.0.held_bytes() >= MIN_MOVE_BYTES;
    for set in registry.sets() {
        let states = Some((set.states.table(), "states.bin")).filter(worth);
        // A table shared with the set it was derived from is that set's to move.
        let scores = set
            .scores
            .as_ref()
            .filter(|_| set.owns_scores)
            .map(|scores| (scores.table(), "scores.bin"))
            .filter(worth);
        match (states, scores) {
            (Some(states), Some(scores)) => each(&[states, scores])?,
            (Some(one), None) | (None, Some(one)) => each(&[one])?,
            (None, None) => {}
        }
    }
    for projection in registry.projections() {
        if let Some(table) = Some((&projection.table, "occurrences.bin")).filter(worth) {
            each(&[table])?;
        }
    }
    Ok(())
}

/// Moves every committed table worth moving from memory to disk and releases what
/// their memory forms took from what the service holds; `budget` holds that figure
/// when this returns. Nothing moves when the disk has no room for all of them. A move
/// that fails part of the way states what had moved, which stays on disk.
pub(crate) fn make_room(
    shared: &Shared,
    budget: &mut MemoryBudget,
    dirs: &mut u64,
) -> Result<Room, Fault> {
    let registry = registry(shared);
    let (mut count, mut bytes) = (0u64, 0u64);
    tables_of(&registry, |tables| {
        for (table, _) in tables {
            count += 1;
            bytes = bytes.saturating_add(table.byte_len());
        }
        Ok(())
    })?;
    if count == 0 {
        return Ok(Room::Nothing);
    }
    // The move's own share first: what follows allocates.
    let mut held = shared.held.load(Ordering::Relaxed);
    budget.hold(held);
    budget.require_whole(
        MOVE_FIXED_BYTES,
        "moving a committed table from memory to disk,",
    )?;
    budget.hold(held.saturating_add(MOVE_FIXED_BYTES));
    let mut moved = Moved::default();
    let made = (|| -> Result<(), Fault> {
        let config = &shared.config;
        std::fs::create_dir_all(&config.work_root).map_err(|error| {
            Fault::runtime(format!(
                "creating {} failed: {error}",
                config.work_root.display()
            ))
        })?;
        require_disk(
            &config.work_root,
            bytes,
            config.free_disk_bytes,
            &format!("moving {count} committed tables from memory to disk to make room"),
        )?;
        tables_of(&registry, |tables| {
            *dirs += 1;
            let dir: Arc<SetDir> =
                SetDir::create(config.work_root.join(format!("moved-{}", *dirs)))?;
            for (table, name) in tables {
                let freed = table.move_to_disk(&dir, name)?;
                if freed == 0 {
                    continue;
                }
                // The memory form is gone: what it took is released, less what the
                // disk form keeps.
                held = held.saturating_sub(freed.saturating_sub(DISK_FORM_BYTES));
                shared.held.store(held, Ordering::Relaxed);
                budget.hold(held.saturating_add(MOVE_FIXED_BYTES));
                moved.tables += 1;
                moved.bytes = moved.bytes.saturating_add(freed);
                shared.activity.tables_moved.fetch_add(1, Ordering::Relaxed);
                shared
                    .activity
                    .bytes_moved
                    .fetch_add(freed, Ordering::Relaxed);
            }
            Ok(())
        })
    })();
    budget.hold(held);
    match made {
        Ok(()) => Ok(Room::Made(moved)),
        Err(fault) if moved.tables > 0 => Err(Fault {
            message: format!(
                "{} (after {} committed tables of {} had been moved to disk, which stay there)",
                fault.message,
                moved.tables,
                exact(moved.bytes)
            ),
            ..fault
        }),
        Err(fault) => Err(fault),
    }
}

/// The refusal of a job that was refused for memory and whose committed tables could
/// not be moved: both reasons, with their figures.
pub(crate) fn not_moved(refused: Fault, moving: Fault) -> Fault {
    Fault::refused(format!(
        "{}; making room failed as well: {}",
        refused.message, moving.message
    ))
}

/// The refusal of a job that was refused for memory once more after committed tables
/// were moved to disk for it.
pub(crate) fn refused_after(refused: Fault, moved: Moved) -> Fault {
    Fault {
        message: format!(
            "{}; before this attempt {} committed tables ({}) were moved from memory to disk \
             to make room",
            refused.message,
            moved.tables,
            exact(moved.bytes)
        ),
        ..refused
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_refusal_for_disk_is_no_refusal_for_memory() {
        // Every refusal for disk of the reader, the index and the tables states "of
        // disk space"; the reader's names the memory limit in its progress as well.
        for message in [
            "the run is estimated to need 101.7 MiB (106622304 bytes) of disk space in the \
             work directory <work directory>\\job-12 (101.7 MiB (106622304 bytes) for \
             deduplication on disk), but 28.6 MiB (30000000 bytes) is free there; the \
             deduplication set of 5019 distinct texts no longer fits the memory limit, and \
             the read was to go on on disk; stopped after 5019 records of 1 entries",
            "the scope's locator index needs 12.0 KiB (12288 bytes) of disk space in the work \
             directory D:\\work\\open-1 for its next 1,024 originals, but 4.0 KiB (4096 bytes) \
             is free there; 2048 originals were indexed, and nothing is kept",
            "moving 5 committed tables from memory to disk to make room needs 33.1 MiB \
             (34750000 bytes) of disk space in the work directory D:\\work, but 28.6 MiB \
             (30000000 bytes) is free there; nothing was committed",
        ] {
            assert!(!short_of_memory(&Fault::refused(message)), "{message}");
        }
        for message in [
            "a test, needs the whole dataset in memory at once: estimated 2.6 MiB (2737312 \
             bytes), but 1.5 MiB (1572840 bytes) is left of the memory limit of 96.0 MiB \
             (100664886 bytes)",
            "reading the archive needs 37.7 MiB (39524245 bytes) before its next record: the \
             buffers of deduplication on disk and of its occurrence counts 3.4 MiB (3538944 \
             bytes); but the memory limit of 65.6 MiB (68816981 bytes) leaves 33.6 MiB \
             (35262549 bytes) beside the 32.0 MiB (33554432 bytes) kept for the tool itself",
        ] {
            assert!(short_of_memory(&Fault::refused(message)), "{message}");
        }
        assert!(!short_of_memory(&Fault::new(
            super::super::wire::CANCELLED,
            "the memory limit was not the reason"
        )));
    }
    #[test]
    fn a_refused_attempt_states_every_work_counter_by_its_overview_name() {
        let activity = super::super::state::Activity::default();
        let names: Vec<&str> = activity.work().iter().map(|(name, _)| *name).collect();
        for name in [
            "archive_scans",
            "bytes_unpacked",
            "rows_scored",
            "scorer_loads",
            "membership_reads",
            "rows_encoded",
            "genai_rows_issued",
            "genai_rows_submitted",
            "evidence_bytes_disclosed",
        ] {
            assert!(names.contains(&name), "{name} is no work counter");
        }
    }
}
