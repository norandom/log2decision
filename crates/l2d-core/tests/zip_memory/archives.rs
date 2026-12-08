//! Archives of many shapes, each read under a ladder of memory limits: completed or
//! refused, the heap grows by no more than the limit leaves.

use super::*;

#[derive(Debug, PartialEq, Eq, Clone, Copy)]
enum Outcome {
    Completed,
    Refused,
}

/// Reads `path` under a limit that leaves `usable` bytes beside the baseline, with
/// plenty of free memory, and checks the heap growth against it.
fn read_within(
    shape: &str,
    path: &Path,
    settings: &ZipInputSettings,
    usable: u64,
    batch_rows: Option<u64>,
    records: u64,
) -> Outcome {
    let limit = BASELINE + usable;
    let memory = MemorySettings {
        memory_limit_bytes: Some(limit),
        max_batch_rows: batch_rows,
        ..MemorySettings::default()
    };
    let mut budget = MemoryBudget::observe_with(&memory, || Ok(64 * GIB)).unwrap();
    let started = std::time::Instant::now();
    let (result, growth) = measure(|| read_all(path, settings, &mut budget));
    let elapsed = started.elapsed();
    let (outcome, detail) = match &result {
        Ok((summary, plan, rows)) => {
            assert_eq!(summary.input.records, records, "{shape}");
            assert_eq!(summary.input.distinct_texts, *rows, "{shape}");
            (
                Outcome::Completed,
                format!(
                    "{} distinct, {} skipped, {} entries, {} bytes per row, batches {}..{}",
                    summary.input.distinct_texts,
                    summary.input.skipped.len(),
                    summary.entries.len(),
                    plan.bytes_per_row,
                    plan.min_rows_used,
                    plan.max_rows_used
                ),
            )
        }
        Err(L2dError::Refused { reason }) => (Outcome::Refused, reason.clone()),
        Err(other) => panic!("{shape}: {other:?}"),
    };
    eprintln!(
        "13.8 {shape:<30} batch {:>6}  usable {:>4} MiB  {:<9}  heap growth {:>6.1} MiB = {:>4.2} x usable  {elapsed:.1?}  {detail}",
        batch_rows.map_or("auto".to_string(), |rows| rows.to_string()),
        usable / MIB,
        format!("{outcome:?}"),
        growth as f64 / MIB as f64,
        growth as f64 / usable as f64,
    );
    assert!(
        growth <= usable,
        "{shape}: the heap grew by {growth} bytes under a limit of {limit} bytes that leaves \
         {usable} bytes beside the baseline ({outcome:?})"
    );
    drop(result);
    outcome
}

/// What a shape is expected to do at the smallest limit of the ladder.
#[derive(PartialEq, Clone, Copy)]
enum Smallest {
    Completes,
    IsRefused,
}

#[test]
fn archives_stay_within_their_memory_limits() {
    let _guard = ONE_AT_A_TIME
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    let scratch = Scratch::new("shapes");
    let rows = 200_000u64;
    let defaults = ZipInputSettings::default();

    let short = scratch.lines("short-distinct.zip", rows, |index| format!("u{index}"));
    let blank = scratch.lines("all-blank.zip", rows, |_| " ".to_string());
    let medium = scratch.lines("medium-distinct.zip", rows / 2, |index| {
        format!(
            "203.0.113.{} - - [11/Nov/2026:10:00:00 +0000] \"GET /shop/item/{index}/detail?session={} HTTP/1.1\" 200 5120",
            index % 250,
            index * 7919
        )
    });
    let repeats = scratch.lines("thousand-distinct.zip", rows, |index| {
        format!("GET /item/{}?page=1 HTTP/1.1", index % 1_000)
    });
    // One line of 64 MiB between two short ones: it is skipped, never held.
    let long = scratch.archive("one-long-line.zip", |writer| {
        writer
            .start_file("long.log", zip::write::SimpleFileOptions::default())
            .unwrap();
        writer.write_all(b"before\n").unwrap();
        let piece = vec![b'x'; MIB as usize];
        for _ in 0..64 {
            writer.write_all(&piece).unwrap();
        }
        writer.write_all(b"\nafter\n").unwrap();
    });
    // The same line in a gzip file that is a deflated entry: both inflaters at work,
    // and next to nothing else, so the growth of the heap is what the readers take.
    let long_gzip = scratch.archive("one-long-line-gzip.zip", |writer| {
        let mut encoder = flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::fast());
        encoder.write_all(b"before\n").unwrap();
        let piece = vec![b'x'; MIB as usize];
        for _ in 0..64 {
            encoder.write_all(&piece).unwrap();
        }
        encoder.write_all(b"\nafter\n").unwrap();
        writer
            .start_file("long.log.gz", zip::write::SimpleFileOptions::default())
            .unwrap();
        writer.write_all(&encoder.finish().unwrap()).unwrap();
    });
    // A gzip file of 1,000 distinct lines as a deflated entry.
    let gzip = scratch.archive("gzip-entry.zip", |writer| {
        let mut encoder = flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::fast());
        for index in 0..rows {
            let line = format!("GET /item/{}?page=1 HTTP/1.1\n", index % 1_000);
            encoder.write_all(line.as_bytes()).unwrap();
        }
        writer
            .start_file("logs/all.log.gz", zip::write::SimpleFileOptions::default())
            .unwrap();
        writer.write_all(&encoder.finish().unwrap()).unwrap();
    });
    // Lines of the largest record length the tool accepts.
    let widest = ZipInputSettings {
        max_record_bytes: l2d_core::zip_input::MAX_RECORD_BYTES,
        ..ZipInputSettings::default()
    };
    let wide = scratch.lines("wide-lines.zip", 60, |index| {
        format!("{index}:{}", "w".repeat(1_000_000))
    });
    // 30,000 entries of one line each, every tenth a gzip file.
    let many = scratch.archive("many-entries.zip", |writer| {
        let options = zip::write::SimpleFileOptions::default()
            .compression_method(zip::CompressionMethod::Stored);
        for index in 0..30_000u32 {
            writer
                .start_file(format!("host-{}/logs/e{index}.log", index % 40), options)
                .unwrap();
            let line = format!("line of entry {}\n", index % 5_000);
            if index % 10 == 0 {
                let mut encoder =
                    flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::fast());
                encoder.write_all(line.as_bytes()).unwrap();
                writer.write_all(&encoder.finish().unwrap()).unwrap();
            } else {
                writer.write_all(line.as_bytes()).unwrap();
            }
        }
    });

    // Warm up: the first read starts the thread pool, which is not the read's memory.
    let mut warm = MemoryBudget::observe_with(&MemorySettings::default(), || Ok(64 * GIB)).unwrap();
    read_all(&repeats, &defaults, &mut warm).unwrap();

    // The usable memory in MiB. Sixty records of 1 MB are fewer than the smallest
    // batch, so the batcher wants them in one batch: six times their bytes.
    let ladder: &[u64] = &[6, 16, 48, 256];
    let wide_ladder: &[u64] = &[6, 64, 512];
    let many_ladder: &[u64] = &[3, 16, 256];
    type Case<'a> = (
        &'a str,
        &'a Path,
        &'a ZipInputSettings,
        u64,
        Smallest,
        &'a [u64],
    );
    let cases: [Case; 9] = [
        (
            "short distinct lines",
            &short,
            &defaults,
            rows,
            Smallest::IsRefused,
            ladder,
        ),
        (
            "blank lines, all skipped",
            &blank,
            &defaults,
            rows,
            Smallest::IsRefused,
            ladder,
        ),
        (
            "medium distinct lines",
            &medium,
            &defaults,
            rows / 2,
            Smallest::IsRefused,
            ladder,
        ),
        (
            "1,000 distinct lines",
            &repeats,
            &defaults,
            rows,
            Smallest::Completes,
            ladder,
        ),
        (
            "one line of 64 MiB, skipped",
            &long,
            &defaults,
            3,
            Smallest::Completes,
            ladder,
        ),
        (
            "64 MiB line in a gzip entry",
            &long_gzip,
            &defaults,
            3,
            Smallest::Completes,
            ladder,
        ),
        (
            "gzip entry, 1,000 distinct",
            &gzip,
            &defaults,
            rows,
            Smallest::Completes,
            ladder,
        ),
        (
            "60 lines of 1 MB",
            &wide,
            &widest,
            60,
            Smallest::IsRefused,
            wide_ladder,
        ),
        (
            "30,000 entries",
            &many,
            &defaults,
            30_000,
            Smallest::IsRefused,
            many_ladder,
        ),
    ];
    for (shape, path, settings, records, smallest, ladder) in cases {
        let largest = ladder[ladder.len() - 1] * MIB;
        let outcomes: Vec<Outcome> = ladder
            .iter()
            .map(|usable| read_within(shape, path, settings, usable * MIB, None, records))
            .collect();
        // Once a limit is enough, every larger one is.
        let completed_from = outcomes
            .iter()
            .position(|outcome| *outcome == Outcome::Completed)
            .unwrap_or(outcomes.len());
        assert!(
            outcomes[completed_from..]
                .iter()
                .all(|outcome| *outcome == Outcome::Completed),
            "{shape}: {outcomes:?}"
        );
        assert_eq!(
            outcomes.last(),
            Some(&Outcome::Completed),
            "{shape}: the largest limit of the ladder is enough"
        );
        let expected = match smallest {
            Smallest::Completes => Outcome::Completed,
            Smallest::IsRefused => Outcome::Refused,
        };
        assert_eq!(
            outcomes[0], expected,
            "{shape}: the smallest limit of the ladder"
        );
        // Small batches, as memory pressure would choose them, at the largest limit.
        assert_eq!(
            read_within(shape, path, settings, largest, Some(1_024), records),
            Outcome::Completed,
            "{shape}"
        );
    }
}
