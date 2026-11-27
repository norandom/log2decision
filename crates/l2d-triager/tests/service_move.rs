//! Triager task 3.4, requirements 1.2, 6.2 and 6.3: a committed table moves from
//! memory to disk when memory runs short.
//!
//! A new table is placed in memory whenever the budget admits it, so the tables of
//! earlier sets and projections can take what a later job needs. The setup
//! (`support/moves.rs`) is built twice: once under a generous limit, to learn what its
//! sets and four occurrence projections hold, and once under a limit that leaves a
//! little more than that ([`support::moves::ROOM`]), so that every table is placed in
//! memory as before and the next job that reads the source does not fit beside them.
//! That job is a re-scan of a second snapshot, whose dictionaries are asked for whole
//! before anything is read. It completes once the committed tables were moved to disk,
//! and everything read from those tables is the same as before the move: handles,
//! revisions, counts, pages, fields, histograms and evidence, under two batch sizes.
//! Reads keep going while the move runs. A disk without room for the move leaves every
//! table where it was, and a job that does not fit even with every table on disk is
//! refused with what was moved for it.

mod support;

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use serde_json::{Value, json};
use support::moves::{
    FIELDS, LINES, ROOMY, entries, field, fixture, inline_reads, moved_tables, ok, reads, serve,
    short_after_moving, tight, too_large, trigger,
};
use support::{Host, HostOptions, MIB};

#[test]
fn a_job_short_of_memory_moves_committed_tables_and_every_read_stays_the_same() {
    let dir = fixture();
    let mut across = Vec::new();
    for batch_rows in [None, Some(4_096)] {
        let (service, made) = tight(dir.path(), batch_rows);
        let before = reads(&service, &made);
        let held = service.held_bytes();
        let triggered = trigger(&service, &made);
        assert_eq!(triggered["status"], "ready", "{triggered}");
        let moved = &triggered["cost"]["moved_to_disk"];
        // The four occurrence tables and the scores of A are worth moving; the
        // memberships of 187,500 originals take less than a block read.
        assert_eq!(moved["tables"], 5, "{triggered}");
        assert!(moved["bytes"].as_u64().unwrap() > 30 * MIB, "{moved}");
        // The re-scan was refused before it read: its refused attempt did no work.
        assert_eq!(
            moved["refused_attempt"],
            json!({"archive_scans": 0, "bytes_unpacked": 0, "rows_scored": 0, "scorer_loads": 0,
                   "membership_reads": 0, "rows_encoded": 0, "genai_rows_issued": 0,
                   "genai_rows_submitted": 0, "evidence_bytes_disclosed": 0})
        );
        assert_eq!(moved_tables(&service, &made), 5);
        let overview = ok(
            &service,
            "triager_inspect",
            json!({"v": 1, "handle": made.a, "view": "overview"}),
        );
        assert_eq!(overview["tables"]["shares_scores"], false);
        assert!(
            service.held_bytes() < held,
            "the memory of the moved tables is released"
        );
        // The handles, revisions, memberships and orders are those of before.
        let after = reads(&service, &made);
        assert_eq!(after, before, "under batch rows {batch_rows:?}");
        // Reading them read no source and scored nothing.
        let activity = ok(
            &service,
            "triager_inspect",
            json!({"v": 1, "handle": made.snapshot, "view": "overview"}),
        )["activity"]
            .clone();
        let scans = activity["archive_scans"].clone();
        let again = reads(&service, &made);
        assert_eq!(again, before);
        let still = ok(
            &service,
            "triager_inspect",
            json!({"v": 1, "handle": made.snapshot, "view": "overview"}),
        )["activity"]
            .clone();
        assert_eq!(still["archive_scans"], scans);
        assert_eq!(still["rows_scored"], activity["rows_scored"]);
        across.push(scrubbed(after));
        drop(service);
        assert!(
            std::fs::read_dir(dir.path().join("work"))
                .map_or(true, |mut left| left.next().is_none()),
            "the work directory is emptied with the service"
        );
    }
    assert_eq!(
        across[0], across[1],
        "the same reads under every batch size"
    );
}

/// The handles bind the host's directory; revisions and counts do not.
fn scrubbed(mut value: Value) -> Value {
    fn scrub(value: &mut Value) {
        match value {
            Value::String(text) => {
                for kind in ["set-", "view-", "snap-", "proj-"] {
                    if text.starts_with(kind) {
                        *text = kind.to_string();
                    }
                }
            }
            Value::Array(items) => items.iter_mut().for_each(scrub),
            Value::Object(fields) => fields.values_mut().for_each(scrub),
            _ => {}
        }
    }
    scrub(&mut value);
    value
}

#[test]
fn reads_in_flight_while_tables_move_read_what_they_read_before() {
    let dir = fixture();
    let (service, made) = tight(dir.path(), None);
    let service = Arc::new(service);
    let made = Arc::new(made);
    let before = inline_reads(&service, &made);
    let done = Arc::new(AtomicBool::new(false));
    let rounds = Arc::new(AtomicU64::new(0));
    let reader = {
        let (service, made, done, rounds, before) = (
            service.clone(),
            made.clone(),
            done.clone(),
            rounds.clone(),
            before.clone(),
        );
        std::thread::spawn(move || {
            // Until the move is over and one more round read the tables on disk.
            let mut after_done = 0;
            while after_done < 2 {
                if done.load(Ordering::Relaxed) {
                    after_done += 1;
                }
                assert_eq!(inline_reads(&service, &made), before);
                rounds.fetch_add(1, Ordering::Relaxed);
            }
        })
    };
    while rounds.load(Ordering::Relaxed) == 0 {
        std::thread::yield_now();
    }
    let triggered = trigger(&service, &made);
    done.store(true, Ordering::Relaxed);
    reader.join().unwrap();
    assert_eq!(triggered["status"], "ready", "{triggered}");
    assert_eq!(
        triggered["cost"]["moved_to_disk"]["tables"], 5,
        "{triggered}"
    );
    assert!(rounds.load(Ordering::Relaxed) >= 3);
    assert_eq!(reads(&service, &made)["regions"], before["regions"]);
}

#[test]
fn a_disk_without_room_for_the_move_moves_nothing_and_states_both_figures() {
    let dir = fixture();
    // As much disk as the widest projection's build asks for: less than the move.
    let widest = 24 + 4 * FIELDS.len() as u64;
    let occurrences = 2 * LINES as u64;
    let options = HostOptions {
        usable: ROOMY,
        ..HostOptions::default()
    };
    let (service, made) = serve(dir.path(), &options, Some(3 * widest * occurrences));
    let before = reads(&service, &made);
    let held = service.held_bytes();
    let refused = short_after_moving(&service, &made);
    assert_eq!(refused["status"], "error", "{refused}");
    assert_eq!(refused["error"]["code"], "refused", "{refused}");
    let message = refused["error"]["message"].as_str().unwrap();
    // What the job needed and what the memory limit left, and what the move needed
    // and what the disk had.
    assert!(message.contains("left of the memory limit"), "{message}");
    assert!(
        message.contains("moving 5 committed tables from memory to disk to make room needs"),
        "{message}"
    );
    assert!(
        message.contains("of disk space in the work directory"),
        "{message}"
    );
    assert!(
        message.contains(&format!("({} bytes) is free", 3 * widest * occurrences)),
        "{message}"
    );
    assert_eq!(moved_tables(&service, &made), 0);
    assert_eq!(service.held_bytes(), held);
    assert_eq!(reads(&service, &made), before);
}

/// A job too large for the limit even with every table on disk still has the tables
/// moved for it: what a job will need cannot be read from its first refusal. It is
/// refused with what was moved, and the tables stay on disk.
#[test]
fn a_job_too_large_after_the_move_has_still_caused_it_and_is_refused_with_what_was_moved() {
    let dir = fixture();
    let options = HostOptions {
        usable: ROOMY,
        ..HostOptions::default()
    };
    let (service, made) = serve(dir.path(), &options, None);
    let before = reads(&service, &made);
    let held = service.held_bytes();
    // 248 MiB asked for, 97.5 MiB left and 33.1 MiB in tables.
    let refused = too_large(&service, &made);
    assert_eq!(refused["error"]["code"], "refused", "{refused}");
    let message = refused["error"]["message"].as_str().unwrap();
    assert!(message.contains("left of the memory limit"), "{message}");
    assert!(
        message.contains("before this attempt 5 committed tables"),
        "{message}"
    );
    // The tables stay on disk, their memory released, and they read as before.
    assert_eq!(moved_tables(&service, &made), 5);
    assert!(held - service.held_bytes() > 30 * MIB);
    assert_eq!(reads(&service, &made), before);
    // Nothing is left to move: the refusal is the job's own.
    let again = too_large(&service, &made);
    let message = again["error"]["message"].as_str().unwrap();
    assert!(message.contains("left of the memory limit"), "{message}");
    assert!(!message.contains("committed tables"), "{message}");
    assert_eq!(moved_tables(&service, &made), 5);
}
/// A refused attempt discloses every work counter it moved: a score selection loads
/// its scorer, then asks for what its read takes and is refused; after the move it
/// loads the scorer again and completes. The server counts both loads.
#[test]
fn a_refused_score_selection_states_the_scorer_load_of_its_refused_attempt() {
    let dir = fixture();
    let (service, made) = tight(dir.path(), None);
    let activity = |service: &l2d_triager::service::Service| {
        ok(
            service,
            "triager_inspect",
            json!({"v": 1, "handle": made.snapshot, "view": "overview"}),
        )["activity"]
            .clone()
    };
    let before = activity(&service);
    let selected = ok(
        &service,
        "triager_select",
        json!({"v": 1, "scope": made.other, "producer": {
            "kind": "score", "model": "sum", "top_k": 100, "ties": "record_id_ascending"}}),
    );
    let after = activity(&service);
    let moved = &selected["cost"]["moved_to_disk"];
    assert_eq!(moved["tables"], 5, "{selected}");
    let grown = |name: &str| after[name].as_u64().unwrap() - before[name].as_u64().unwrap();
    // The retried run loaded the scorer once; the refused attempt did as well.
    let refused = &moved["refused_attempt"];
    assert_eq!(
        refused["scorer_loads"],
        grown("scorer_loads") - 1,
        "{moved}"
    );
    assert_eq!(refused["scorer_loads"], 1, "{moved}");
    // Every work counter of the server is the retried run's plus the refused attempt's.
    let scanned = selected["cost"]["archive_scans"].as_u64().unwrap();
    assert_eq!(
        refused["archive_scans"].as_u64().unwrap() + scanned,
        grown("archive_scans"),
        "{moved}"
    );
    let scored = selected["cost"]["rows_scored"].as_u64().unwrap();
    assert_eq!(
        refused["rows_scored"].as_u64().unwrap() + scored,
        grown("rows_scored"),
        "{moved}"
    );
    for counter in [
        "membership_reads",
        "rows_encoded",
        "genai_rows_issued",
        "genai_rows_submitted",
        "evidence_bytes_disclosed",
    ] {
        assert_eq!(refused[counter], grown(counter), "{counter}: {moved}");
    }
}
/// Without room to make, a refusal is the refusal it was.
#[test]
fn a_host_that_keeps_tables_on_disk_has_nothing_to_move() {
    let entries = entries();
    let host = Host::new(
        &entries,
        HostOptions {
            usable: 40 * MIB,
            tables: l2d_triager::service::TablePlacement::Disk,
            ..HostOptions::default()
        },
    );
    let opened = host.open("private");
    let snapshot = opened["snapshot"].as_str().unwrap();
    let (code, message) = host.err(
        "triager_open",
        json!({"v": 1, "snapshot": snapshot, "projections": {
            "fields": FIELDS.iter().map(|name| field(name)).collect::<Vec<_>>(),
            "max_values": 100_000}}),
    );
    assert_eq!(code, "refused");
    assert!(message.contains("left of the memory limit"), "{message}");
    assert!(!message.contains("committed tables"), "{message}");
    assert_eq!(host.activity(snapshot)["tables_moved_to_disk"], 0);
}
