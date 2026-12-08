//! Section What one long transaction costs (on request), with its banner:
//! `watch_files`, `synthetic_logs` and `one_transaction_measured`, which is ignored and
//! runs in release on request; and, under the same banner as before the split,
//! `the_session_on_the_npu_is_the_tools_encoder`, a type check that runs by default.

use super::*;

// ---------------------------------------------------------------------------------------
// What one long transaction costs (on request)
// ---------------------------------------------------------------------------------------

/// The largest sizes the store file and its rollback journal had while `run` ran, read
/// every few milliseconds from another thread.
fn watch_files<T>(store_file: &Path, run: impl FnOnce() -> T) -> (T, u64, u64) {
    use std::sync::atomic::AtomicBool;
    let journal = PathBuf::from(format!("{}-journal", store_file.display()));
    let wal = PathBuf::from(format!("{}-wal", store_file.display()));
    let stop = AtomicBool::new(false);
    let size = |path: &Path| std::fs::metadata(path).map_or(0, |metadata| metadata.len());
    std::thread::scope(|scope| {
        let watcher = scope.spawn(|| {
            let (mut file_peak, mut journal_peak) = (0u64, 0u64);
            loop {
                let done = stop.load(Ordering::Relaxed);
                file_peak = file_peak.max(size(store_file));
                journal_peak = journal_peak.max(size(&journal)).max(size(&wal));
                if done {
                    return (file_peak, journal_peak);
                }
                std::thread::sleep(std::time::Duration::from_millis(2));
            }
        });
        let result = run();
        stop.store(true, Ordering::Relaxed);
        let (file_peak, journal_peak) = watcher.join().expect("the watcher ran");
        (result, file_peak, journal_peak)
    })
}

fn synthetic_logs(from: u64, count: u64) -> LogsFrame {
    let records: Vec<LogRecord> = (from..from + count)
        .map(|index| {
            record(
                &format!(
                    "GET /shop/item/{}/view?session={:016x}&page={}&ref=search HTTP/1.1",
                    index % 977,
                    index.wrapping_mul(0x9E37_79B9_7F4A_7C15),
                    index % 13
                ),
                index + 1,
            )
        })
        .collect();
    LogsFrame::from_records(&records).unwrap()
}

/// Figures for the notes of task 2.7 (owner decision B): what it costs that all batches
/// of a fill are one transaction. Run on request, in release:
///
/// ```text
/// cargo test --release -p l2d-decide --test encode_store -- --ignored --nocapture one_transaction_measured
/// ```
#[test]
#[ignore = "measurement of one long transaction; run in release mode on request"]
fn one_transaction_measured() {
    let scratch = Scratch::new("measured");
    let paths = scratch.paths();
    let mib = |bytes: u64| bytes as f64 / MIB as f64;
    let measure = |what: &str,
                   encoder: &mut StandIn,
                   store: &mut Store,
                   logs: &LogsFrame,
                   budget: &mut MemoryBudget| {
        let before = std::fs::metadata(store.path()).unwrap().len();
        let path = store.path().to_path_buf();
        let started = std::time::Instant::now();
        let (report, file_peak, journal_peak) =
            watch_files(&path, || fill(encoder, store, logs, budget));
        let seconds = started.elapsed().as_secs_f64();
        let after = std::fs::metadata(&path).unwrap().len();
        println!(
            "one_transaction_measured: {what}: {} logs, dimension {}, {} adds in one \
             transaction (batches of {} to {} rows); store file {:.2} MiB before, at most \
             {:.2} MiB during, {:.2} MiB after; rollback journal or WAL at most {:.3} MiB \
             ({} bytes); the store's share of the budget per add {:.2} MiB, {} bytes per row \
             planned; {seconds:.2} s",
            report.encoded,
            encoder.identity.dimension,
            report.adds,
            report.plan.min_rows_used,
            report.plan.max_rows_used,
            mib(before),
            mib(file_peak),
            mib(after),
            mib(journal_peak),
            journal_peak,
            mib(report.add_held_bytes),
            report.plan.bytes_per_row,
        );
    };

    // The fixture, in eleven batches.
    let fixture = fixture_logs();
    let mut encoder = small();
    let mut store = Store::create(&paths, "fixture", encoder.origin()).unwrap();
    measure(
        "fixture, new store",
        &mut encoder,
        &mut store,
        &fixture,
        &mut budget_with(None, Some(16)),
    );
    measure(
        "fixture again (only occurrences change)",
        &mut encoder,
        &mut store,
        &fixture,
        &mut budget_with(None, Some(16)),
    );

    // A larger fill: 200,000 logs with vectors of 64 values, then 200,000 more into the
    // store that holds the first.
    let mut encoder = stand_in(64, 8, InputMode::Payload, RELEASE);
    let mut store = Store::create(&paths, "synthetic", encoder.origin()).unwrap();
    for (what, from) in [
        ("synthetic, new store", 0u64),
        ("synthetic, 200,000 more into the same store", 200_000),
    ] {
        let logs = synthetic_logs(from, 200_000);
        let mut budget = budget_with(None, Some(16_384));
        budget.hold(logs.frame().estimated_size() as u64);
        measure(what, &mut encoder, &mut store, &logs, &mut budget);
    }
    assert_eq!(store.len().unwrap(), 400_000);

    // The same larger fill, stopped in its last batch: what a rollback leaves.
    let logs = synthetic_logs(400_000, 200_000);
    let mut budget = budget_with(None, Some(16_384));
    budget.hold(logs.frame().estimated_size() as u64);
    let before = std::fs::metadata(store.path()).unwrap().len();
    encoder.calls.clear();
    encoder.fail_at = Some(12);
    let path = store.path().to_path_buf();
    let started = std::time::Instant::now();
    let (result, file_peak, journal_peak) = watch_files(&path, || {
        encode_into_store(&mut encoder, &mut store, &logs, SOURCE, &mut budget)
    });
    let error = result.expect_err("the thirteenth batch fails");
    let after = std::fs::metadata(&path).unwrap().len();
    println!(
        "one_transaction_measured: synthetic, stopped in batch 13 of 13 after {} logs were \
         encoded: store file {:.2} MiB before, at most {:.2} MiB during, {:.2} MiB after the \
         rollback; rollback journal or WAL at most {:.3} MiB; {:.2} s",
        error.encoded,
        mib(before),
        mib(file_peak),
        mib(after),
        mib(journal_peak),
        started.elapsed().as_secs_f64()
    );
    assert_eq!(after, before, "the rollback gave the file its length back");
    assert_eq!(store.len().unwrap(), 400_000);
}

/// The tool's one encoder for the seam is the session on the NPU.
#[test]
fn the_session_on_the_npu_is_the_tools_encoder() {
    fn is_an_encoder<E: LogEncoder>() {}
    is_an_encoder::<EncoderSession>();
}
