//! Triager task 2.2, requirement 6.2 measured: an allocation, a saved receipt and a
//! receipt reopened in another server stay within the memory limit and within what
//! the budget admitted, and what they keep is held.
//!
//! As `service_drill_memory.rs`, this test binary counts every heap allocation of the
//! process. A first server allocates a budget of 6,000 slots and saves a candidate of
//! about 70,000 originals and the final work set; a second server reopens the
//! candidate, composes a sibling, allocates again and saves. Every reply is kept
//! alive; the heap may not grow by more than the limit leaves nor by more than the
//! peak the budget admitted, and what stays allocated while a server lives is at
//! most what it reports as held. The reopened relation (about 3 MiB), the tables of
//! the reopened sets, the slots of each final set (about 220 KiB) and the model
//! judgments of a whole issued run (6,400 records with reasons of 200 bytes, about
//! 2.5 MiB) are each far larger than the tolerance of the last comparison, so that one
//! of them kept and not held fails it.

#[path = "../support/mod.rs"]
mod support;

use std::alloc::{GlobalAlloc, Layout, System};
use std::path::Path;
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};

use l2d_triager::service::{ADAPTER_FIXED_BYTES, Service};
use serde_json::{Value, json};
use support::{BASELINE, HostOptions, MIB, Orig, membership_line, oracle, write_archive};

mod servers;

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

static ONE_AT_A_TIME: Mutex<()> = Mutex::new(());

const ORIGINALS: usize = 100_000;
/// What the job table keeps of one job beside its result: its record, its handle and
/// its counters; part of the adapter's share.
const JOB_RECORD_BYTES: u64 = 512;
/// What the job table takes when its first job is added (its maps and its queue) and
/// the bounded message a refused job keeps: part of the adapter's share. A run that
/// only refuses has no artifact whose estimate covers it. Every share this test guards
/// (relation, tables, slots, judgments) is more than ten times larger.
const JOB_TABLE_BYTES: u64 = 8 * 1024;

fn entries() -> Vec<(String, Vec<String>)> {
    (0..2)
        .map(|entry| {
            let lines = (0..ORIGINALS / 2)
                .map(|line| {
                    format!(
                        "host-{entry} {} user=u{:03} event={line} from 10.{entry}.{}.{}",
                        ["login failed", "login ok", "fetch page", "session opened"][line % 4],
                        line % 400,
                        line % 250,
                        line % 199,
                    )
                })
                .collect();
            (format!("logs/host-{entry}.log"), lines)
        })
        .collect()
}

fn membership(universe: &[Orig]) -> String {
    universe
        .iter()
        .enumerate()
        .filter_map(|(index, original)| {
            [Some("in"), Some("out"), Some("abstain"), None][index % 4]
                .map(|state| membership_line(&original.id(), state))
        })
        .collect()
}

fn budget() -> Value {
    json!({"total": 6000, "duplicate_rule": "first_pool_wins", "shortfall": "leave_unfilled",
           "pools": [
               {"name": "general", "limit": 4000, "from": {"intersection": ["d", "c"]},
                "order": ["score_desc", "record_id_ascending"]},
               {"name": "unfamiliar", "limit": 1500,
                "from": {"intersection": ["d", {"state": {"set": "c", "is": "not_evaluated"}}]},
                "order": ["record_id_ascending"]},
               {"name": "audit", "limit": 500, "from": {"difference": ["d", "c"]},
                "order": ["seeded_hash", "record_id_ascending"], "seed": 5}]})
}

/// One call of a step: its name, the tool, the arguments and the result field kept.
type Call<'a> = &'a mut dyn FnMut(&str, &str, Value, &str) -> Option<Value>;

fn refused(value: &Value) -> bool {
    value["status"] == "error" && value["error"]["code"] == "refused"
}

/// One server's steps under `usable` bytes: `steps` makes the calls through `call`.
/// Returns what every step gave, `refused` where the budget refused one.
fn measure(
    service: Service,
    usable: u64,
    measured: bool,
    before: usize,
    steps: &mut dyn FnMut(Call<'_>),
    dir: &Path,
) -> Vec<(String, String)> {
    let usage = service.usage();
    let mut outcome: Vec<(String, String)> = Vec::new();
    let mut kept: Vec<String> = Vec::new();
    let mut held_after: Vec<u64> = vec![service.held_bytes()];
    {
        let mut call = |step: &str, tool: &str, args: Value, field: &str| -> Option<Value> {
            let reply = service.call(tool, &args);
            let value: Value = serde_json::from_str(&reply.json).unwrap();
            kept.push(reply.json);
            held_after.push(service.held_bytes());
            if refused(&value) {
                eprintln!(
                    "  {step} refused under {} MiB: {}",
                    usable / MIB,
                    value["error"]["message"].as_str().unwrap_or_default()
                );
                outcome.push((step.into(), "refused".into()));
                return None;
            }
            assert_eq!(value["status"], "ready", "{step}: {value}");
            outcome.push((step.into(), value[field].to_string()));
            Some(value)
        };
        steps(&mut call);
    }
    // Every step that keeps something holds at least what it visibly keeps: its result
    // twice, and a reopened receipt its relation (record ID, identity and count of
    // every retained original).
    for (index, ((step, result), reply)) in outcome.iter().zip(&kept).enumerate() {
        if result == "refused" {
            continue;
        }
        let grown = held_after[index + 1].saturating_sub(held_after[index]);
        let value: Value = serde_json::from_str(reply).unwrap();
        // A batch, a submission and a collection are task 2.1's, measured by
        // `service_drill_memory.rs`.
        let least = if step.starts_with("save")
            || step.starts_with("issue-")
            || step.starts_with("submit-")
        {
            0
        } else if step == "reopen" && value["cost"]["index_on_disk"] == false {
            2 * reply.len() as u64 + 44 * value["counts"]["distinct_originals"].as_u64().unwrap()
        } else {
            2 * reply.len() as u64
        };
        assert!(
            grown >= least,
            "{step}: the service holds {grown} bytes more after it, and it keeps at least {least}"
        );
    }
    let replies: usize = kept.iter().map(String::capacity).sum();
    let retained = CURRENT
        .load(Ordering::Relaxed)
        .saturating_sub(before + replies) as u64;
    let held = service.held_bytes();
    let growth = PEAK.load(Ordering::Relaxed).saturating_sub(before) as u64;
    let admitted = usage.report().counted_peak_bytes.saturating_sub(BASELINE);
    let artifacts = held - ADAPTER_FIXED_BYTES;
    // A save and a batch make no artifact: their result is kept once, in the job table.
    let unowned: u64 = outcome
        .iter()
        .zip(&kept)
        .filter(|((step, _), _)| step.starts_with("save") || step.starts_with("issue-"))
        .map(|(_, reply)| reply.len() as u64)
        .sum();
    eprintln!(
        "receipt usable {:>4} MiB: heap {:>6.2} MiB = {:.2} x admitted ({:>6.2} MiB); retained {} of {} bytes held, {} beyond the artifacts; {}",
        usable / MIB,
        growth as f64 / MIB as f64,
        growth as f64 / admitted.max(1) as f64,
        admitted as f64 / MIB as f64,
        retained,
        artifacts,
        retained as i64 - artifacts as i64 - unowned as i64,
        outcome
            .iter()
            .map(|(step, result)| format!(
                "{step}={}",
                if result == "refused" { "refused" } else { "ok" }
            ))
            .collect::<Vec<_>>()
            .join(" ")
    );
    if measured {
        assert!(
            growth <= usable,
            "the heap grew by {growth} bytes under a limit that leaves {usable} bytes"
        );
        assert!(
            growth <= admitted,
            "the heap grew by {growth} bytes, and the budget admitted a peak of {admitted} bytes"
        );
        assert!(
            retained
                <= artifacts + unowned + JOB_TABLE_BYTES + JOB_RECORD_BYTES * outcome.len() as u64,
            "the live service keeps {retained} bytes; its artifacts hold {artifacts} and the job table {unowned} of results"
        );
    }
    drop(service);
    drop(kept);
    let _ = dir;
    outcome
}

fn options(dir: &Path, usable: u64) -> HostOptions {
    let universe = oracle(&entries(), ".log");
    let _ = dir;
    HostOptions {
        usable,
        memberships: vec![("c".into(), membership(&universe))],
        ..HostOptions::default()
    }
}
