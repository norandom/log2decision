//! One run of the service's operations, and the ladder of memory limits it is measured
//! under.

use super::*;

/// Runs every operation once under `setup` and gives each step's result; a measured
/// run also checks the heap against the limit, the admitted peak and what is held.
pub(super) fn run(dir: &std::path::Path, setup: &Setup<'_>) -> Outcome {
    let Setup {
        usable,
        batch_rows,
        dedup_set_texts,
        tables,
        first,
        fixture,
        measured,
    } = *setup;
    let options = HostOptions {
        usable,
        batch_rows,
        dedup_set_texts,
        tables,
        index: match tables {
            TablePlacement::Disk => IndexPlacement::Disk,
            TablePlacement::MemoryWhenAdmitted => IndexPlacement::MemoryWhenAdmitted,
        },
        memberships: vec![("fixture".into(), fixture.to_string())],
        ..HostOptions::default()
    };
    let _ = std::fs::remove_dir_all(dir.join("work"));
    let before = CURRENT.load(Ordering::Relaxed);
    PEAK.store(before, Ordering::Relaxed);
    let started = std::time::Instant::now();
    let service = match start(dir, "memory", &options) {
        Ok(service) => service,
        Err(l2d_core::L2dError::Refused { reason }) => {
            eprintln!(
                "service usable {:>3} MiB: not started: {reason}",
                usable / MIB
            );
            return vec![("start".into(), "refused".into())];
        }
        Err(other) => panic!("{other:?}"),
    };
    let usage = service.usage();
    let mut outcome = Outcome::new();
    // Everything a call returns stays alive until the end of the measurement.
    let mut kept: Vec<String> = Vec::new();
    let mut on_disk = 0;
    let mut call = |step: &str, tool: &str, args: Value, field: &str| -> Option<Value> {
        let reply = service.call(tool, &args);
        let value: Value = serde_json::from_str(&reply.json).unwrap();
        kept.push(reply.json);
        if refused(&value) {
            let reason = value["error"]["message"].as_str().unwrap_or_default();
            let shown: String = reason.chars().take(260).collect();
            eprintln!("  {step} refused under {} MiB: {shown}", usable / MIB);
            outcome.push((step.into(), "refused".into()));
            return None;
        }
        assert_eq!(value["status"], "ready", "{step}: {value}");
        if value["cost"]["tables_on_disk"] == true {
            on_disk += 1;
        }
        outcome.push((step.into(), value[field].to_string()));
        Some(value)
    };
    (|| {
        let opened = call(
            "open",
            "triager_open",
            json!({"v": 1, "source": {"ref": "private"}}),
            "snapshot",
        )?;
        let snapshot = opened["snapshot"].clone();
        let a = call(
            "score",
            "triager_select",
            json!({"v": 1, "scope": snapshot, "producer": {
                "kind": "score", "model": "sum", "top_k": 5000, "ties": "record_id_ascending"}}),
            "revision",
        );
        let b = call(
            "filter",
            "triager_select",
            json!({"v": 1, "scope": snapshot, "producer": {
                "kind": "filter", "syntax": "regex", "query": r"login request \d+7 "}}),
            "revision",
        );
        let (a, b) = (a?, b?);
        let view = call(
            "compose",
            "triager_compose",
            json!({"v": 1, "mode": "view", "snapshot": snapshot,
                   "sets": {"a": a["set"], "b": b["set"]}, "expr": {"difference": ["a", "b"]}}),
            "revision",
        )?;
        call(
            "regions",
            "triager_inspect",
            json!({"v": 1, "handle": snapshot, "view": "regions",
                   "sets": {"a": a["set"], "b": b["set"]}}),
            "regions",
        )?;
        call(
            "records",
            "triager_inspect",
            json!({"v": 1, "handle": view["view"], "view": "records", "limit": 100,
                   "sets": {"a": a["set"], "b": b["set"]}}),
            "rows",
        )?;
        let evidence = call(
            "evidence",
            "triager_inspect",
            json!({"v": 1, "handle": snapshot, "view": "evidence", "record": first.id(),
                   "sets": {"a": a["set"], "b": b["set"]},
                   "projection": ["id", "membership", "explanation", "excerpt"]}),
            "excerpt",
        )?;
        // A registered membership, joined by key; another rule from the scores of the
        // first; the filter and the membership again inside the view, from the sets
        // over the whole snapshot.
        let fixture = call(
            "membership",
            "triager_select",
            json!({"v": 1, "scope": snapshot, "producer": {"kind": "membership", "ref": "fixture"}}),
            "revision",
        )?;
        let derived = call(
            "threshold",
            "triager_select",
            json!({"v": 1, "scope": snapshot,
                   "producer": {"kind": "score", "model": "sum", "threshold": 0.9}}),
            "revision",
        )?;
        assert_eq!(derived["cost"]["archive_scans"], 0, "{derived}");
        let within = call(
            "filter-in-view",
            "triager_select",
            json!({"v": 1, "scope": view["view"], "producer": {
                "kind": "filter", "syntax": "regex", "query": r"login request \d+7 "}}),
            "revision",
        )?;
        assert_eq!(within["cost"]["archive_scans"], 0, "{within}");
        call(
            "regions-3",
            "triager_inspect",
            json!({"v": 1, "handle": snapshot, "view": "regions",
                   "sets": {"a": a["set"], "b": b["set"], "c": fixture["set"]}}),
            "regions",
        )?;
        // More selections and views, so that what the membership tables take is far
        // more than the tolerance of the check below: twenty-two tables in all.
        for index in 1..=4 {
            let more = call(
                &format!("filter-{index}"),
                "triager_select",
                json!({"v": 1, "scope": snapshot, "producer": {
                    "kind": "filter", "syntax": "literal", "query": format!("request {index}7 from")}}),
                "revision",
            )?;
            for operator in ["union", "intersection", "difference"] {
                call(
                    &format!("{operator}-{index}"),
                    "triager_compose",
                    json!({"v": 1, "mode": "view", "snapshot": snapshot,
                           "sets": {"a": a["set"], "m": more["set"]},
                           "expr": {operator: ["a", "m"]}}),
                    "revision",
                )?;
            }
        }
        Some(evidence)
    })();
    // What stays allocated while the service lives is what it reports as held, the
    // replies kept here aside.
    let replies: usize = kept.iter().map(String::capacity).sum();
    let retained = CURRENT
        .load(Ordering::Relaxed)
        .saturating_sub(before + replies) as u64;
    let held = service.held_bytes();
    let growth = PEAK.load(Ordering::Relaxed).saturating_sub(before) as u64;
    let admitted = usage.report().counted_peak_bytes.saturating_sub(BASELINE);
    // With the tables on disk every set that was made says so, and nothing of a
    // table is in memory.
    let made = outcome
        .iter()
        .filter(|(step, result)| {
            result != "refused"
                && !["open", "regions", "regions-3", "records", "evidence"].contains(&step.as_str())
        })
        .count();
    if tables == TablePlacement::Disk {
        assert_eq!(on_disk, made, "{outcome:?}");
    }
    eprintln!(
        "service usable {:>3} MiB batch {:>5} set {:>5} tables {}: {on_disk} of {made} sets on disk; heap {:>6.2} MiB = {:.2} x usable, {:.2} x admitted ({:>6.2} MiB); retained {:.2} of {:.2} MiB held, {} bytes beyond the artifacts; {:.1?}; {}",
        usable / MIB,
        batch_rows.map_or("auto".into(), |rows| rows.to_string()),
        dedup_set_texts.map_or("auto".into(), |texts| texts.to_string()),
        if tables == TablePlacement::Disk {
            "disk"
        } else {
            "auto"
        },
        growth as f64 / MIB as f64,
        growth as f64 / usable as f64,
        growth as f64 / admitted.max(1) as f64,
        admitted as f64 / MIB as f64,
        retained as f64 / MIB as f64,
        held as f64 / MIB as f64,
        retained as i64 - (held - ADAPTER_FIXED_BYTES) as i64,
        started.elapsed(),
        outcome
            .iter()
            .map(|(step, result)| format!(
                "{step}={}",
                if result == "refused" { "refused" } else { "ok" }
            ))
            .collect::<Vec<_>>()
            .join(" ")
    );
    if !measured {
        return outcome;
    }
    assert!(
        growth <= usable,
        "the heap grew by {growth} bytes under a limit that leaves {usable} bytes"
    );
    assert!(
        growth <= admitted,
        "the heap grew by {growth} bytes, and the budget admitted a peak of {admitted} bytes"
    );
    // The artifacts are held byte for byte; of the adapter's fixed share only the
    // table of this run's few jobs and their results is in use between calls.
    let artifacts = held - ADAPTER_FIXED_BYTES;
    assert!(
        retained <= artifacts + JOB_TABLE_BYTES,
        "the live service keeps {retained} bytes, and its artifacts hold {artifacts}"
    );
    drop(service);
    drop(kept);
    assert!(
        std::fs::read_dir(dir.join("work")).map_or(true, |mut left| left.next().is_none()),
        "the work directory is emptied with the service"
    );
    outcome
}

#[test]
fn the_operations_stay_within_the_limit_and_the_admitted_peak() {
    let _one = ONE_AT_A_TIME.lock().unwrap();
    let dir = tempfile::tempdir().unwrap();
    let entries = entries();
    write_archive(&dir.path().join("private.zip"), &entries);
    write_archive(&dir.path().join("public.zip"), &entries[..1]);
    let universe = oracle(&entries, ".log");
    assert_eq!(universe.len(), ORIGINALS);
    let first = universe[ORIGINALS / 2].clone();
    let fixture = fixture(&universe);
    drop(universe);
    drop(entries);
    warm_up();

    let mut complete: Option<Outcome> = None;
    let mut completed = 0;
    let mut completed_on_disk = 0;
    let mut refusals = 0;
    let (auto, disk) = (TablePlacement::MemoryWhenAdmitted, TablePlacement::Disk);
    for (usable, placements) in [
        (10 * MIB, &[auto, disk][..]),
        (16 * MIB, &[auto, disk]),
        (24 * MIB, &[auto]),
        (40 * MIB, &[auto, disk]),
        (128 * MIB, &[auto]),
    ] {
        for (batch_rows, dedup_set_texts, tables) in placements
            .iter()
            .flat_map(|tables| [(None, None, *tables), (Some(1_024), Some(4_000), *tables)])
        {
            let outcome = run(
                dir.path(),
                &Setup {
                    usable,
                    batch_rows,
                    dedup_set_texts,
                    tables,
                    first: &first,
                    fixture: &fixture,
                    measured: true,
                },
            );
            // A step that completed gave what it gives at every limit.
            if let Some(reference) = &complete {
                for (step, result) in &outcome {
                    if result != "refused" {
                        let expected = reference.iter().find(|(name, _)| name == step).unwrap();
                        assert_eq!(result, &expected.1, "{step} at {usable}");
                    }
                }
            }
            if outcome.iter().all(|(_, result)| result != "refused") && outcome.len() == STEPS {
                completed += 1;
                completed_on_disk += usize::from(tables == disk);
                complete.get_or_insert(outcome);
            } else {
                refusals += 1;
            }
        }
    }
    // The ladder shows both: limits that are refused and limits that complete, with
    // the tables in memory and with the tables on disk.
    assert!(completed >= 2, "{completed} runs completed");
    assert!(
        completed_on_disk >= 2,
        "{completed_on_disk} runs completed with the tables on disk"
    );
    assert!(refusals >= 1, "no limit of the ladder was refused");
}
