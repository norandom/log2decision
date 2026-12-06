//! Triager task 1.2, requirements 1.2 and 6.2 measured: the service's operations stay
//! within the memory limit and within what the budget admitted, with everything they
//! return and retain still alive.
//!
//! As `scope_memory.rs`, this test binary counts every heap allocation of the process
//! (a counting global allocator around the system allocator), the service's worker and
//! the archive's reader threads included. A ladder of memory limits is tried at two
//! batch sizes, with deduplication in memory and on disk. Whether an operation
//! completes or is refused, the heap may not have grown by more than the limit leaves
//! beside the share kept for the process, nor by more than the peak the budget counted
//! as admitted; what stays allocated while the service lives is at most what it reports
//! as held. Every completed run gives the same handles, revisions and rows. A request
//! line far beyond the request limit is answered without being kept.

#[path = "../support/mod.rs"]
mod support;

use std::alloc::{GlobalAlloc, Layout, System};
use std::io::Read;
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};

use l2d_core::resource::{BusyChoice, ResourceGuard};
use l2d_triager::mcp::{self, MAX_REQUEST_BYTES, MAX_REQUEST_VALUES};
use l2d_triager::scope::IndexPlacement;
use l2d_triager::service::{ADAPTER_FIXED_BYTES, TablePlacement};
use serde_json::{Value, json};
use support::{BASELINE, HostOptions, MIB, Orig, oracle, start, write_archive};

mod job_table;
mod long_request;
mod operations;
mod selection;
use operations::run;

struct Counting;

static CURRENT: AtomicUsize = AtomicUsize::new(0);
static PEAK: AtomicUsize = AtomicUsize::new(0);

fn grew(bytes: usize) {
    let now = CURRENT.fetch_add(bytes, Ordering::Relaxed) + bytes;
    PEAK.fetch_max(now, Ordering::Relaxed);
}

// SAFETY: every call is forwarded unchanged to the system allocator; the counters are
// only bookkeeping beside it.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        // SAFETY: forwarded unchanged; the caller upholds the contract of `GlobalAlloc::alloc`.
        let pointer = unsafe { System.alloc(layout) };
        if !pointer.is_null() {
            grew(layout.size());
        }
        pointer
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        // SAFETY: forwarded unchanged; the caller upholds the contract of `alloc_zeroed`.
        let pointer = unsafe { System.alloc_zeroed(layout) };
        if !pointer.is_null() {
            grew(layout.size());
        }
        pointer
    }

    unsafe fn dealloc(&self, pointer: *mut u8, layout: Layout) {
        // SAFETY: every block of this allocator came from `System` with the layout given here.
        unsafe { System.dealloc(pointer, layout) };
        CURRENT.fetch_sub(layout.size(), Ordering::Relaxed);
    }

    unsafe fn realloc(&self, pointer: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        // SAFETY: `pointer` came from `System` with `layout`; the caller keeps `new_size` valid.
        let moved = unsafe { System.realloc(pointer, layout, new_size) };
        if !moved.is_null() {
            if new_size >= layout.size() {
                grew(new_size - layout.size());
            } else {
                CURRENT.fetch_sub(layout.size() - new_size, Ordering::Relaxed);
            }
        }
        moved
    }
}

#[global_allocator]
static ALLOCATOR: Counting = Counting;

/// The measurements share the process's counters, so they run one after the other.
static ONE_AT_A_TIME: Mutex<()> = Mutex::new(());

const ORIGINALS: usize = 90_000;
/// What the job table of one measured run may keep of the adapter's share beside the
/// results, which the artifacts hold a second time for it: the records of at most
/// 27 jobs. One membership table of a run takes 22,500 bytes, more than this: a
/// single table that is in memory and not held does not hide in it (the open test
/// gap of task 1.2, whose tables took 15,000 bytes each).
const JOB_TABLE_BYTES: u64 = 16 * 1024;
const _: () = assert!(ORIGINALS as u64 / 4 > JOB_TABLE_BYTES);
/// The steps of a run that nothing refuses.
const STEPS: usize = 27;

fn entries() -> Vec<(String, Vec<String>)> {
    (0..3)
        .map(|entry| {
            let mut lines: Vec<String> = (0..ORIGINALS / 3)
                .map(|line| {
                    format!(
                        "host-{entry} {} request {line} from 10.{entry}.{}.{} took {} ms",
                        if line % 4 == 0 { "login" } else { "fetch" },
                        line % 250,
                        line % 199,
                        line * 7 % 1000
                    )
                })
                .collect();
            // Repeats, so that occurrences and originals differ.
            for line in 0..2_000 {
                lines.push(lines[line * 3].clone());
            }
            (format!("logs/host-{entry}.log"), lines)
        })
        .collect()
}

/// What a completed run gave: per step its handle or revision, or `refused`.
type Outcome = Vec<(String, String)>;

fn refused(value: &Value) -> bool {
    value["status"] == "error" && value["error"]["code"] == "refused"
}

/// How one run of the operations is set up.
#[derive(Clone, Copy)]
struct Setup<'a> {
    usable: u64,
    batch_rows: Option<u64>,
    dedup_set_texts: Option<u64>,
    /// Where the sets keep their membership and scores, and the snapshot its relation.
    tables: TablePlacement,
    first: &'a Orig,
    /// The lines of the membership file `fixture`.
    fixture: &'a str,
    measured: bool,
}

/// Runs every operation once on a small archive, outside any measurement: what the
/// process allocates once and keeps (thread pools, the tables of the regex and frame
/// libraries) belongs to the share kept for the process itself, not to a run.
fn warm_up() {
    let dir = tempfile::tempdir().unwrap();
    let entries = support::auth_entries();
    write_archive(&dir.path().join("private.zip"), &entries);
    write_archive(&dir.path().join("public.zip"), &entries);
    let universe = oracle(&entries, ".log");
    let fixture = fixture(&universe);
    for (batch_rows, dedup_set_texts, tables) in [
        (None, None, TablePlacement::MemoryWhenAdmitted),
        (Some(64), Some(20), TablePlacement::MemoryWhenAdmitted),
        (Some(64), Some(20), TablePlacement::Disk),
    ] {
        let outcome = run(
            dir.path(),
            &Setup {
                usable: 128 * MIB,
                batch_rows,
                dedup_set_texts,
                tables,
                first: &universe[0],
                fixture: &fixture,
                measured: false,
            },
        );
        assert!(outcome.iter().all(|(_, result)| result != "refused"));
    }
}

/// A membership file over `universe`: every fourth original is assessed, in the
/// reverse order of the record IDs, a third of them in, out and abstained each.
fn fixture(universe: &[Orig]) -> String {
    let mut lines = String::new();
    for (index, original) in universe.iter().enumerate().rev().step_by(4) {
        let state = ["in", "out", "abstain"][index % 3];
        lines.push_str(&support::membership_line(&original.id(), state));
    }
    lines
}
