//! A selection the read refuses in memory is read again onto disk within its share.

use super::*;

/// What one selection under one limit gave, with the heap it took.
struct Attempt {
    selected: Value,
    /// The peak of the heap above its level before the service started.
    run_peak: u64,
    /// The peak of the heap during the selection above its level before it.
    select_peak: u64,
    /// The highest figure the budget admitted, the share of the process aside.
    admitted: u64,
    scored_by_the_server: u64,
}

/// Opens the archive under `usable` bytes and selects the top `top_k` of the test
/// scorer; `None` when the open or the selection is refused.
fn select_under(
    dir: &std::path::Path,
    usable: u64,
    tables: TablePlacement,
    top_k: usize,
) -> Option<Attempt> {
    // Small batches and deduplication on disk, so that the read takes little heap of
    // its own. What it keeps per original (3.7 MB here) is still about one list of
    // candidates: a second list made for an instant between the two reads would not
    // be the peak of the selection, and this test would not see it. That the
    // candidates are emptied without a second list is measured where it happens, in
    // `candidates_are_emptied_and_used_again_without_a_second_list` (`ops.rs`).
    let options = HostOptions {
        usable,
        tables,
        batch_rows: Some(1_024),
        dedup_set_texts: Some(2_000),
        ..HostOptions::default()
    };
    let _ = std::fs::remove_dir_all(dir.join("work"));
    let before = CURRENT.load(Ordering::Relaxed);
    PEAK.store(before, Ordering::Relaxed);
    let service = start(dir, "memory", &options).ok()?;
    let call = |tool: &str, args: Value| -> Option<Value> {
        let value: Value = serde_json::from_str(&service.call(tool, &args).json).unwrap();
        if refused(&value) {
            return None;
        }
        assert_eq!(value["status"], "ready", "{value}");
        Some(value)
    };
    let opened = call(
        "triager_open",
        json!({"v": 1, "source": {"ref": "private"}}),
    )?;
    let open_peak = PEAK.load(Ordering::Relaxed).saturating_sub(before) as u64;
    let level = CURRENT.load(Ordering::Relaxed);
    PEAK.store(level, Ordering::Relaxed);
    let selected = call(
        "triager_select",
        json!({"v": 1, "scope": opened["snapshot"], "producer": {
            "kind": "score", "model": "sum", "top_k": top_k, "ties": "record_id_ascending"}}),
    )?;
    let peak = PEAK.load(Ordering::Relaxed);
    let overview = call(
        "triager_inspect",
        json!({"v": 1, "handle": opened["snapshot"], "view": "overview"}),
    )?;
    Some(Attempt {
        selected,
        run_peak: open_peak.max(peak.saturating_sub(before) as u64),
        select_peak: peak.saturating_sub(level) as u64,
        admitted: service
            .usage()
            .report()
            .counted_peak_bytes
            .saturating_sub(BASELINE),
        scored_by_the_server: overview["activity"]["rows_scored"].as_u64().unwrap(),
    })
}

/// Requirement 6.2 by admission, in the default suite and with the heap measured
/// (review round 1 of task 1.3): under the lowest memory limit at which a selection
/// completes, the read of the source is refused with the tables in memory, and the
/// selection is placed on disk and read again. The top-k is every original, so the
/// kept candidates are the largest thing the selection holds: they are charged once,
/// and the selection that was read again takes no more heap than one that the host
/// placed on disk from the start.
///
/// The limit is found by bisection between 12 MiB, which refuses, and 48 MiB, which
/// admits the tables in memory, to 64 KiB: about ten services over an archive of
/// 150,000 originals. The tables take 637,500 bytes in memory and 327,680 on disk, so
/// the limits at which only the disk form completes span more than four such steps.
#[test]
fn a_selection_the_read_refuses_in_memory_is_read_again_onto_disk_within_its_share() {
    let _one = ONE_AT_A_TIME.lock().unwrap();
    const ORIGINALS: usize = 150_000;
    let dir = tempfile::tempdir().unwrap();
    let entries: Vec<(String, Vec<String>)> = (0..3)
        .map(|entry| {
            let lines = (0..ORIGINALS / 3)
                .map(|line| format!("host-{entry} request {line} took {} ms", line * 7 % 1000))
                .collect();
            (format!("logs/host-{entry}.log"), lines)
        })
        .collect();
    write_archive(&dir.path().join("private.zip"), &entries);
    write_archive(&dir.path().join("public.zip"), &entries[..1]);
    drop(entries);
    warm_up();
    let auto = TablePlacement::MemoryWhenAdmitted;
    let dir = dir.path();

    let (mut refused_at, mut completes_at) = (12 * MIB, 48 * MIB);
    assert!(select_under(dir, refused_at, auto, ORIGINALS).is_none());
    let roomy = select_under(dir, completes_at, auto, ORIGINALS).expect("48 MiB complete");
    assert_eq!(roomy.selected["cost"]["tables_on_disk"], false);
    assert_eq!(roomy.selected["counts"]["in"], ORIGINALS as u64);
    let mut lowest = None;
    while completes_at - refused_at > 64 * 1024 {
        let middle = refused_at + (completes_at - refused_at) / 2;
        match select_under(dir, middle, auto, ORIGINALS) {
            Some(attempt) => {
                completes_at = middle;
                lowest = Some(attempt);
            }
            None => refused_at = middle,
        }
    }
    let lowest = lowest.expect("a limit below 48 MiB completes");
    let cost = &lowest.selected["cost"];
    eprintln!(
        "the lowest limit that completes leaves {completes_at} bytes: tables on disk {}, read \
         again {}, archive scans {}, rows scored {}; heap {} of {} admitted, {} during the \
         selection",
        cost["tables_on_disk"],
        cost["read_again_for_disk"],
        cost["archive_scans"],
        cost["rows_scored"],
        lowest.run_peak,
        lowest.admitted,
        lowest.select_peak
    );
    // On disk, by admission: no option placed the tables there.
    assert_eq!(cost["tables_on_disk"], true);
    assert_eq!(cost["read_again_for_disk"], true);
    assert_eq!(cost["archive_scans"], 2);
    assert_eq!(lowest.selected["revision"], roomy.selected["revision"]);
    assert_eq!(lowest.selected["counts"], roomy.selected["counts"]);
    // The cost counts both reads, as the server's work counters do.
    assert_eq!(cost["rows_scored"], lowest.scored_by_the_server);
    assert!(cost["rows_scored"].as_u64().unwrap() >= ORIGINALS as u64);
    assert!(
        lowest.run_peak <= completes_at && lowest.run_peak <= lowest.admitted,
        "the heap grew by {} bytes; the limit leaves {completes_at} and the budget admitted {}",
        lowest.run_peak,
        lowest.admitted
    );
    // The same limit with the tables placed on disk from the start: at its peak the
    // selection that was read again holds what that one holds, and nothing of the
    // first read beside it (the tables it had in memory are 637,500 bytes).
    let placed = select_under(dir, completes_at, TablePlacement::Disk, ORIGINALS)
        .expect("the limit completes with the tables on disk");
    assert_eq!(placed.selected["cost"]["read_again_for_disk"], false);
    assert_eq!(placed.selected["revision"], roomy.selected["revision"]);
    eprintln!(
        "placed on disk from the start: {} bytes during the selection",
        placed.select_peak
    );
    assert!(
        lowest.select_peak <= placed.select_peak + 512 * 1024,
        "read again, the selection took {} bytes of heap, and {} when it was placed on disk \
         from the start",
        lowest.select_peak,
        placed.select_peak
    );
    // Two mebibytes above, the tables are admitted in memory beside the read.
    let above = select_under(dir, completes_at + 2 * MIB, auto, ORIGINALS).expect("above");
    assert_eq!(above.selected["cost"]["tables_on_disk"], false);
    assert_eq!(above.selected["revision"], roomy.selected["revision"]);
}
