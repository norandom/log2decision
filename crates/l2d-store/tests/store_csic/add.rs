//! The add measured on request: 12,000 synthetic rows, and the 25,608 logs of HTTP CSIC
//! 2010 with a restart, stay within what the add asks of the budget; with `fts_ids`,
//! `scan_ids` and `print_taken`, which only these two use.

use super::*;

/// The ids of the rows whose text contains `phrase`, through the FTS5 index.
fn fts_ids(path: &Path, phrase: &str) -> Vec<String> {
    let connection = Connection::open_with_flags(path, OpenFlags::SQLITE_OPEN_READ_ONLY).unwrap();
    let mut statement = connection
        .prepare(
            "SELECT logs.id FROM logs_fts JOIN logs ON logs.seq = logs_fts.rowid \
             WHERE logs_fts MATCH ?1 ORDER BY logs.seq",
        )
        .unwrap();
    let quoted = format!("\"{}\"", phrase.replace('"', "\"\""));
    statement
        .query_map([quoted], |row| row.get(0))
        .unwrap()
        .collect::<Result<_, _>>()
        .unwrap()
}

/// By a plain scan, ignoring ASCII case only (the index folds Unicode case; the phrases
/// used here are ASCII).
fn scan_ids(logs: &LogsFrame, source: &str, phrase: &str) -> Vec<String> {
    let phrase = phrase.to_ascii_lowercase();
    logs.records()
        .filter(|record| record.text.to_ascii_lowercase().contains(&phrase))
        .map(|record| log_id(source, &record.text))
        .collect()
}

fn print_taken(what: &str, report: &AddReport, taken: &Taken) {
    println!(
        "{what}: SQLite heap peak {:.2} MiB (fixed share {:.0} MiB), Rust heap peak {:.2} MiB, \
         together {:.2} MiB of the {:.2} MiB asked of the budget ({} bytes per row, batches of \
         up to {} rows)",
        taken.sqlite_bytes as f64 / MIB,
        ADD_FIXED_BYTES as f64 / MIB,
        taken.rust_bytes as f64 / MIB,
        (taken.sqlite_bytes + taken.rust_bytes) as f64 / MIB,
        asked(report) as f64 / MIB,
        report.plan.bytes_per_row,
        report.plan.max_rows_used,
    );
}

/// The fixed share covers what SQLite takes for short texts, and the whole add stays
/// within what it asked of the budget, also when one transaction is several times the
/// page cache. On request: 12,000 rows are slow in a debug build.
#[test]
#[ignore = "12,000-row measurement; run in release mode on request"]
fn an_add_takes_no_more_memory_than_it_asks_of_the_budget() {
    let one = alone();
    // 12,000 logs of about 400 bytes with 128-dimension vectors: a database file of
    // about 23 MiB, nearly three times the page cache, written in twelve batches.
    let records: Vec<LogRecord> = (0..12_000u32)
        .map(|index| LogRecord {
            text: format!(
                "POST http://localhost:8080/shop/pay.jsp?item={index}\n{}",
                (0..12)
                    .map(|field| format!("field{field}={:016x}", fnv(&format!("{index}/{field}"))))
                    .collect::<Vec<_>>()
                    .join("&")
            ),
            label: if index % 3 == 0 {
                Label::Bad
            } else {
                Label::Good
            },
            group: Some(format!("/shop/{}", index % 40)),
            first_position: u64::from(index) + 1,
            occurrences: 1,
        })
        .collect();
    let logs = LogsFrame::from_records(&records).unwrap();
    drop(records);
    let rows = rows_of(&logs, "synthetic", 128);

    {
        let batch_rows = Some(1_024);
        let scratch = Scratch::new(&one, "synthetic");
        let paths = scratch.paths();
        let mut store =
            Store::create(&paths, "s", VectorOrigin::without_release(&identity(128))).unwrap();
        let settings = MemorySettings {
            max_batch_rows: batch_rows,
            ..MemorySettings::default()
        };
        // A fixed reading in place of the host's: 8 GiB free, so a limit of 4 GiB.
        let mut budget =
            MemoryBudget::observe_with(&settings, || Ok(8 << 30)).expect("the budget is usable");

        // All or nothing, also when the transaction has long outgrown the page cache
        // and most of it is in the file already: the last of the 12,000 rows cannot be
        // stored, and the store is as it was.
        let empty = std::fs::read(paths.store_path("s")).unwrap();
        let mut vectors = vectors_of(&logs, 128);
        *vectors.last_mut().unwrap() = f32::NAN;
        let flags = vec![LogFlags::default(); logs.len()];
        let spoiled = rows_frame(&logs, "synthetic", &vectors, 128, &flags).unwrap();
        drop(vectors);
        match store.add_with(
            &spoiled,
            VectorOrigin::without_release(&identity(128)),
            &mut budget,
        ) {
            Err(StoreError::InvalidRows { detail }) => {
                assert!(detail.contains("row 12000"), "{detail}");
            }
            other => panic!("expected InvalidRows, got {other:?}"),
        }
        drop(spoiled);
        assert_eq!(store.len().unwrap(), 0);
        assert_eq!(std::fs::read(paths.store_path("s")).unwrap(), empty);

        let started = Instant::now();
        let (report, taken) = measure(&one, || {
            store.add_with(
                &rows,
                VectorOrigin::without_release(&identity(128)),
                &mut budget,
            )
        });
        let report = report.expect("the logs are added");
        let seconds = started.elapsed().as_secs_f64();
        drop(store);
        let file = std::fs::metadata(paths.store_path("s")).unwrap().len();
        print_taken(
            &format!("12,000 synthetic logs, batch {batch_rows:?}"),
            &report,
            &taken,
        );
        println!("  {seconds:.2} s, file {:.1} MiB", file as f64 / MIB);
        assert_eq!((report.added, report.repeated), (12_000, 0));
        assert!(
            file > 2 * l2d_store::CACHE_BYTES,
            "the test is meant to write more than the page cache holds"
        );
        assert!(
            taken.sqlite_bytes > 0,
            "SQLite's allocation counters are off; the measurement says nothing"
        );
        assert!(
            taken.sqlite_bytes <= ADD_FIXED_BYTES,
            "SQLite took {} bytes, the fixed share is {ADD_FIXED_BYTES}",
            taken.sqlite_bytes
        );
        assert!(
            taken.sqlite_bytes + taken.rust_bytes <= asked(&report),
            "the add took {} bytes and asked the budget for {}",
            taken.sqlite_bytes + taken.rust_bytes,
            asked(&report)
        );
        // Nothing of the frame is copied: the Rust side stays far below one batch.
        assert!(
            taken.rust_bytes <= 1024 * 1024,
            "the Rust side took {} bytes",
            taken.rust_bytes
        );
    }
}

/// Populates a store with the 25,608 distinct logs of HTTP CSIC 2010 and synthetic
/// 128-dimension vectors, restarts, and prints time, file size and memory.
#[test]
#[ignore = "CSIC measurement; run in release mode on request"]
fn csic_populates_a_store_within_its_memory_share() {
    let one = alone();
    let Some(logs) = csic("csic_populates_a_store_within_its_memory_share") else {
        return;
    };
    const SOURCE: &str = "data/csic-2010/csic_database.csv";
    const DIMENSION: u16 = 128;
    assert_eq!(logs.len(), 25_608);
    let text_bytes: usize = logs.records().map(|record| record.text.len()).sum();
    let rows = rows_of(&logs, SOURCE, DIMENSION);

    let scratch = Scratch::new(&one, "csic");
    let paths = scratch.paths();
    let mut store = Store::create(
        &paths,
        "csic",
        VectorOrigin::without_release(&identity(DIMENSION)),
    )
    .unwrap();
    let mut budget =
        MemoryBudget::observe(&MemorySettings::default()).expect("the host has free memory");

    let started = Instant::now();
    let (report, taken) = measure(&one, || {
        store.add_with(
            &rows,
            VectorOrigin::without_release(&identity(DIMENSION)),
            &mut budget,
        )
    });
    let report = report.expect("the logs are added");
    let seconds = started.elapsed().as_secs_f64();
    assert_eq!(
        (report.rows, report.added, report.repeated),
        (25_608, 25_608, 0)
    );
    println!(
        "CSIC 2010: 25,608 logs ({:.1} MiB of text, {:.1} MiB of vectors) added in {seconds:.2} s \
         ({:.0} logs/s)",
        text_bytes as f64 / MIB,
        (25_608 * usize::from(DIMENSION) * 4) as f64 / MIB,
        25_608.0 / seconds
    );
    println!("  plan: {}", report.plan);
    println!(
        "  longest text {} bytes; own share of the budget {:.2} MiB",
        report.longest_text_bytes,
        report.held_bytes as f64 / MIB
    );
    print_taken("  first add", &report, &taken);
    assert!(
        taken.sqlite_bytes > 0,
        "SQLite's allocation counters are off"
    );
    assert!(taken.sqlite_bytes <= ADD_FIXED_BYTES);
    assert!(taken.sqlite_bytes + taken.rust_bytes <= asked(&report));

    // The same logs again: every id is stored already.
    let started = Instant::now();
    let (again, taken) = measure(&one, || {
        store.add_with(
            &rows,
            VectorOrigin::without_release(&identity(DIMENSION)),
            &mut budget,
        )
    });
    let again = again.expect("the logs are added again");
    println!(
        "  second add of the same logs: {:.2} s, all {} repeated",
        started.elapsed().as_secs_f64(),
        again.repeated
    );
    print_taken("  second add", &again, &taken);
    assert_eq!((again.added, again.repeated), (0, 25_608));
    assert!(taken.sqlite_bytes <= ADD_FIXED_BYTES);
    drop(store);

    let path = paths.store_path("csic");
    println!(
        "  file: {:.1} MiB",
        std::fs::metadata(&path).unwrap().len() as f64 / MIB
    );

    // Restart.
    let started = Instant::now();
    let store = Store::open(&paths, "csic").expect("the store opens again");
    assert_eq!(store.len().unwrap(), 25_608);
    assert_eq!(store.identity(), &identity(DIMENSION));
    drop(store);
    println!(
        "  reopened and counted in {:.3} s",
        started.elapsed().as_secs_f64()
    );

    let connection = Connection::open_with_flags(&path, OpenFlags::SQLITE_OPEN_READ_ONLY).unwrap();
    let (occurrences, labelled_bad): (i64, i64) = connection
        .query_row(
            "SELECT sum(occurrences), sum(label = 'bad') FROM logs",
            [],
            |row| Ok((row.get(0)?, row.get(1)?)),
        )
        .unwrap();
    let wanted: i64 = logs
        .records()
        .map(|record| i64::from(record.occurrences))
        .sum();
    assert_eq!(occurrences, 2 * wanted, "each log was added twice");
    assert_eq!(labelled_bad, 15_964);
    drop(connection);

    for phrase in [
        "/tienda1/publico/anadir.jsp",
        "DROP+TABLE",
        "%3Cscript%3E",
        "alert%28",
    ] {
        let started = Instant::now();
        let found = fts_ids(&path, phrase);
        let seconds = started.elapsed().as_secs_f64();
        assert!(!found.is_empty(), "'{phrase}' matches nothing");
        assert_eq!(found, scan_ids(&logs, SOURCE, phrase), "'{phrase}'");
        println!(
            "  text index: '{phrase}' is in {} logs ({seconds:.3} s)",
            found.len()
        );
    }
    let started = Instant::now();
    assert_fts_consistent(&path);
    println!(
        "  text index agrees with the logs table (checked in {:.2} s)",
        started.elapsed().as_secs_f64()
    );
}
