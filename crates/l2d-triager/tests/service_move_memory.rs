//! Triager task 3.4, requirement 6.2 measured: moving committed tables from memory to
//! disk for a job that is short of memory stays within what the budget admitted, and
//! the memory it releases is freed.
//!
//! As `service_projection_memory.rs`, this test binary counts every heap allocation of
//! the process. The setup of `support/moves.rs` places four occurrence projections and
//! the scores of a selection in memory under a limit that leaves 1.5 MiB beside them;
//! the re-scan that follows is refused for memory, the tables (about 33 MiB) are moved
//! and the re-scan runs again. From just before that job on, the heap may not grow by
//! more than the peak the budget counted as admitted: a move that copied a table
//! through a buffer of its own, or kept the memory form beside the file, would. Once
//! it has ended, what stays allocated is at most what the service holds, so a memory
//! form kept after its share was released fails as well.

mod support;

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicUsize, Ordering};

use l2d_triager::service::ADAPTER_FIXED_BYTES;
use support::moves::{ROOM, fixture, held_by_setup, moved_tables, serve, trigger};
use support::{BASELINE, HostOptions, MIB};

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

/// What the job table keeps of one job beside its result.
const JOB_RECORD_BYTES: u64 = 512;
/// What a live service keeps beyond its artifacts whatever it ran, as measured by
/// `service_projection_memory.rs`, with what this test keeps of the setup's handles.
const SERVICE_RESIDUAL_BYTES: u64 = 16 * 1024;
/// The calls of the setup and the re-scan that keep a job record.
const JOBS: u64 = 12;

#[test]
fn a_move_stays_within_what_was_admitted_and_frees_what_it_releases() {
    let dir = fixture();
    let generous = HostOptions {
        usable: 512 * MIB,
        ..HostOptions::default()
    };
    let held = held_by_setup(dir.path(), &generous);
    let usable = held + ROOM;
    let options = HostOptions { usable, ..generous };
    let before = CURRENT.load(Ordering::Relaxed);
    let (service, made) = serve(dir.path(), &options, None);
    let usage = service.usage();
    let held_before = service.held_bytes();

    // From here on: the re-scan, refused for memory, the move, and the re-scan again.
    let start = CURRENT.load(Ordering::Relaxed);
    PEAK.store(start, Ordering::Relaxed);
    let triggered = trigger(&service, &made);
    let growth = PEAK.load(Ordering::Relaxed).saturating_sub(before) as u64;
    let in_job = PEAK.load(Ordering::Relaxed).saturating_sub(start) as u64;
    assert_eq!(triggered["status"], "ready", "{triggered}");
    let moved = triggered["cost"]["moved_to_disk"]["bytes"]
        .as_u64()
        .unwrap();
    let tables = triggered["cost"]["moved_to_disk"]["tables"]
        .as_u64()
        .unwrap();
    drop(triggered);
    let admitted = usage.report().counted_peak_bytes.saturating_sub(BASELINE);
    let retained = CURRENT.load(Ordering::Relaxed).saturating_sub(before) as u64;
    let held_after = service.held_bytes();
    let artifacts = held_after - ADAPTER_FIXED_BYTES;
    eprintln!(
        "move usable {usable} bytes: {tables} tables of {moved} bytes moved; heap {growth} \
         bytes above the start at its peak ({in_job} in the job), admitted {admitted}; held \
         {held_before} before and {held_after} after; retained {retained}, {} beyond the \
         artifacts",
        retained as i64 - artifacts as i64
    );
    assert_eq!(tables, 5);
    assert!(moved > 30 * MIB, "{moved}");
    assert_eq!(moved_tables(&service, &made), 5);
    assert!(
        growth <= usable,
        "the heap grew by {growth} bytes under a limit that leaves {usable} bytes"
    );
    assert!(
        growth <= admitted,
        "the heap grew by {growth} bytes, and the budget admitted a peak of {admitted} bytes"
    );
    // While a table moves, the budget holds 16 KiB more than before (the move's share),
    // and the re-scan that runs after the move allocates far less than the 33 MiB the
    // move freed: from the job's start the heap grows by what the move holds at most,
    // not by a table. A copy of the largest table would add 10 MB.
    assert!(
        in_job <= MIB,
        "the heap grew by {in_job} bytes in the job that moved the tables"
    );
    assert!(
        retained <= artifacts + SERVICE_RESIDUAL_BYTES + JOB_RECORD_BYTES * JOBS,
        "the live service keeps {retained} bytes; its artifacts hold {artifacts}"
    );
    drop(made);
    drop(service);
    assert!(
        std::fs::read_dir(dir.path().join("work")).map_or(true, |mut left| left.next().is_none()),
        "the work directory is emptied with the service"
    );
}
