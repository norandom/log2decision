//! Batched reading (12.6): the fixture and the real CSIC dataset read the same in
//! batches of any size, free memory is read again before every batch and its drop and
//! recovery change nothing else, and a read that runs out of memory, meets a low limit
//! or a record larger than the limit is refused.

use super::*;

// --- Batched reading: the same result for any batch size (12.6) ----------------------------

#[test]
fn the_fixture_reads_the_same_in_batches_of_any_size() {
    let path = fixture_path();
    let adapter = LabelledAdapter::new(LabelledFormat::Csv).with_group_column("group");
    let (expected, default_plan) = split(
        adapter
            .read_with(
                &path,
                &mut MemoryBudget::observe(&MemorySettings::default()).unwrap(),
            )
            .unwrap(),
    );
    assert_eq!(expected.1.records, 200);
    assert_eq!(expected.1.distinct_texts, 169);
    assert_eq!(expected.1.label_conflicts, 1);
    assert_eq!(expected.1.skipped.len(), 1);
    assert_eq!(expected.1.skipped[0].position, 121);
    assert_eq!(
        expected.1.content_sha256,
        content_sha256(&std::fs::read(&path).unwrap())
    );
    // `read` is the same read with the default budget.
    assert_eq!(adapter.read(&path).unwrap(), expected);

    // The default plan: free memory read from the host, the maximum batch.
    assert!(default_plan.free_bytes > 64 * MIB);
    assert_eq!(default_plan.batch_rows, DEFAULT_MAX_BATCH_ROWS);
    assert!(!default_plan.overridden);
    assert!(default_plan.bytes_per_row > 0);
    assert!(default_plan.changes.is_empty());
    assert_eq!(default_plan.min_rows_used, DEFAULT_MAX_BATCH_ROWS);
    assert_eq!(default_plan.max_rows_used, DEFAULT_MAX_BATCH_ROWS);

    for rows in [
        1, 2, 7, 64, 120, 121, 199, 200, 201, 1_024, 10_000, 1_000_000,
    ] {
        let mut budget = fixed(&settings(None, Some(rows)), 64 * GIB);
        let (read, plan) = split(adapter.read_with(&path, &mut budget).unwrap());
        assert_eq!(read, expected, "batches of {rows} rows");
        assert!(plan.overridden);
        assert_eq!(plan.batch_rows, rows);
        assert_eq!((plan.min_rows_used, plan.max_rows_used), (rows, rows));
        // The sample is never larger than a batch; from 200 rows on it is the whole
        // fixture and gives the same bytes per row as the default plan.
        assert!(plan.bytes_per_row > 0);
        if rows >= 200 {
            assert_eq!(plan.bytes_per_row, default_plan.bytes_per_row, "{rows}");
        }
    }
}

#[test]
fn the_real_csic_dataset_reads_the_same_in_batches_of_any_size() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("..").join("..");
    let path = match Csic2010Adapter::locate(&ProjectPaths::new(root), None) {
        Ok(path) => path,
        Err(error @ L2dError::Missing { .. }) => {
            eprintln!(
                "SKIPPED the_real_csic_dataset_reads_the_same_in_batches_of_any_size: {error}"
            );
            return;
        }
        Err(other) => panic!("locating the dataset failed: {other:?}"),
    };
    let adapter = Csic2010Adapter::new();

    // One batch for the whole file.
    let mut whole = fixed(&settings(None, Some(1_000_000)), 1024 * GIB);
    let started = std::time::Instant::now();
    let (logs, summary, counts, plan) = adapter.read_counted_with(&path, &mut whole).unwrap();
    let whole_time = started.elapsed();
    assert_eq!(summary.records, 61_065);
    assert_eq!((counts.good, counts.bad), (36_000, 25_065));
    assert_eq!(summary.distinct_texts, 25_608);
    assert!(summary.skipped.is_empty());
    assert_eq!(
        summary.content_sha256,
        "c420f0bc0464376de75b6c419a0ac226fe69fe12c8ac4908843273721e44e637"
    );
    assert_eq!(plan.batch_rows, 1_000_000);
    assert!(
        plan.batch_rows > summary.records,
        "one batch holds the file"
    );
    eprintln!("CSIC 2010 in one batch: {whole_time:.2?}; {plan}");

    // 1,024 rows with the memory of this host, 10,000 rows, and the default plan.
    let mut budgets = [
        (
            "1,024 rows",
            MemoryBudget::observe(&settings(None, Some(1_024))).unwrap(),
        ),
        (
            "10,000 rows",
            fixed(&settings(None, Some(10_000)), 64 * GIB),
        ),
        (
            "default plan",
            MemoryBudget::observe(&MemorySettings::default()).unwrap(),
        ),
    ];
    for (name, budget) in &mut budgets {
        let started = std::time::Instant::now();
        let (logs_again, summary_again, counts_again, plan) =
            adapter.read_counted_with(&path, budget).unwrap();
        let elapsed = started.elapsed();
        assert_eq!(logs_again, logs, "{name}");
        assert_eq!(summary_again, summary, "{name}");
        assert_eq!(counts_again, counts, "{name}");
        eprintln!("CSIC 2010 in batches ({name}): {elapsed:.2?}; {plan}");
    }
}

/// 20,000 lines of which 7,000 are distinct, some blank and some not UTF-8.
fn many_lines() -> Vec<u8> {
    let mut content = Vec::new();
    for index in 0..20_000u32 {
        if index % 4_001 == 4_000 {
            content.extend_from_slice(b"   \n");
        } else if index % 5_003 == 5_002 {
            content.extend_from_slice(b"GET /\xff\xfe broken\n");
        } else {
            let line = format!("GET /item/{}?page={} HTTP/1.1\n", index % 7_000, index % 13);
            content.extend_from_slice(line.as_bytes());
        }
    }
    content
}

#[test]
fn a_drop_and_recovery_of_free_memory_shrinks_and_regrows_the_batch_and_changes_nothing_else() {
    let path = scratch_file("drop-and-recovery.log", &many_lines());
    let expected = LinesAdapter.read(&path).unwrap();
    assert_eq!(expected.1.records, 20_000);
    assert_eq!(expected.1.skipped.len(), 4 + 3);

    let mut budget = scripted(
        &settings(None, Some(4_096)),
        &[
            8 * GIB, // at the start: reserve 2 GiB
            8 * GIB, // batch 1 at row 0: 4,096 rows
            GIB,     // batch 2 at row 4,096: halved to 2,048
            GIB,     // batch 3 at row 6,144: halved to 1,024
            GIB,     // batch 4 at row 7,168: the minimum stays
            8 * GIB, // batch 5 at row 8,192: doubled to 2,048
            8 * GIB, // batch 6 at row 10,240: doubled to 4,096
            8 * GIB, // batches 7 and 8: unchanged
        ],
    );
    let (read, plan) = split(LinesAdapter.read_with(&path, &mut budget).unwrap());
    assert_eq!(
        read, expected,
        "the result does not depend on the batch sizes"
    );

    let changes: Vec<(u64, u64, u64, u64, BatchCause)> = plan
        .changes
        .iter()
        .map(|change| {
            (
                change.at_row,
                change.from_rows,
                change.to_rows,
                change.free_bytes,
                change.cause,
            )
        })
        .collect();
    let (fell, rose) = (BatchCause::BelowReserve, BatchCause::Recovered);
    assert_eq!(
        changes,
        [
            (4_096, 4_096, 2_048, GIB, fell),
            (6_144, 2_048, 1_024, GIB, fell),
            (8_192, 1_024, 2_048, 8 * GIB, rose),
            (10_240, 2_048, 4_096, 8 * GIB, rose),
        ]
    );
    assert_eq!(plan.batch_rows, 4_096);
    assert_eq!((plan.min_rows_used, plan.max_rows_used), (1_024, 4_096));
    assert_eq!(plan.free_bytes, 8 * GIB);
    assert_eq!(plan.reserve_bytes, 2 * GIB);
    assert!(plan.overridden);
}

#[test]
fn free_memory_is_read_again_before_every_batch() {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicU64, Ordering};

    let path = scratch_file("readings.log", &many_lines());
    let readings = Arc::new(AtomicU64::new(0));
    let counter = Arc::clone(&readings);
    let mut budget = MemoryBudget::observe_with(&settings(None, Some(3_000)), move || {
        counter.fetch_add(1, Ordering::SeqCst);
        Ok(8 * GIB)
    })
    .unwrap();
    assert_eq!(readings.load(Ordering::SeqCst), 1, "once before loading");
    LinesAdapter.read_with(&path, &mut budget).unwrap();
    // 20,000 rows in batches of 3,000 are seven batches.
    assert_eq!(readings.load(Ordering::SeqCst), 1 + 7);
}

#[test]
fn a_read_that_runs_out_of_memory_mid_run_is_refused_with_the_rows_completed() {
    let path = scratch_file("mid-run.log", &many_lines());
    let mut budget = scripted(
        &settings(None, Some(4_096)),
        &[8 * GIB, 8 * GIB, 8 * GIB, 10],
    );
    let message = refusal(LinesAdapter.read_with(&path, &mut budget));
    assert!(message.contains("8192 rows"), "{message}");
    assert!(message.contains("10 bytes"), "{message}");
    assert!(message.contains("1024 rows"), "{message}");
}

#[test]
fn an_artificially_low_memory_limit_refuses_the_read_with_the_figures() {
    let path = fixture_path();
    let adapter = LabelledAdapter::new(LabelledFormat::Csv).with_group_column("group");
    let bytes_per_row = adapter
        .read_with(&path, &mut fixed(&MemorySettings::default(), 8 * GIB))
        .unwrap()
        .2
        .bytes_per_row;

    // A limit that leaves 1,000 bytes beside the baseline and the fixed cost of a batch.
    let limit = BASELINE + PARSE_BATCH_BYTES + 1_000;
    let mut budget = fixed(&settings(Some(limit), None), 8 * GIB);
    let message = refusal(adapter.read_with(&path, &mut budget));
    // The fixture has 200 rows, fewer than the minimum batch: all of them must fit.
    for part in [
        "200 rows".to_string(),
        format!("{} bytes", 200 * bytes_per_row),
        "1000 bytes".to_string(),
    ] {
        assert!(message.contains(&part), "`{part}` missing in: {message}");
    }

    // The lines and CSIC adapters go through the same check.
    let lines = scratch_file("low-limit.log", &many_lines());
    let message = refusal(LinesAdapter.read_with(&lines, &mut budget));
    assert!(message.contains("1024 rows"), "{message}");
    assert!(message.contains("1000 bytes"), "{message}");
}

#[test]
fn a_single_record_larger_than_the_limit_is_refused_instead_of_loaded() {
    let mut content = Vec::new();
    for index in 0..300 {
        content.extend_from_slice(format!("short line {index}\n").as_bytes());
    }
    content.extend(std::iter::repeat_n(b'x', 3 * MIB as usize));
    content.extend_from_slice(b"\nlast line\n");
    let path = scratch_file("long-line.log", &content);

    // Without a limit of the analyst the line is read.
    let (logs, summary) = LinesAdapter.read(&path).unwrap();
    assert_eq!(summary.records, 302);
    assert_eq!(logs.len(), 302);

    // A limit that leaves 2 MiB for a batch: a third of a megabyte for one record.
    let limit = BASELINE + PARSE_BATCH_BYTES + 2 * MIB;
    let mut budget = fixed(&settings(Some(limit), None), 8 * GIB);
    let message = refusal(LinesAdapter.read_with(&path, &mut budget));
    assert!(message.contains("position 301"), "{message}");
    assert!(message.contains(&format!("{limit} bytes")), "{message}");

    // The same for a CSV field that never closes its quote and takes the rest of the file.
    let mut content = b"text,label\n".to_vec();
    for index in 0..300 {
        content.extend_from_slice(format!("row {index},good\n").as_bytes());
    }
    content.extend_from_slice(b"\"never closed,good\n");
    content.extend(std::iter::repeat_n(b'y', 3 * MIB as usize));
    let path = scratch_file("open-quote.csv", &content);
    let adapter = LabelledAdapter::new(LabelledFormat::Csv);
    let message = refusal(adapter.read_with(&path, &mut budget));
    assert!(message.contains("position 301"), "{message}");
}
