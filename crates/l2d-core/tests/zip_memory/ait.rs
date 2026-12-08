//! On request: an archive of the AIT Log Data Set, opened and read within the memory
//! limit.

use super::*;

fn workspace_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("..").join("..")
}

#[test]
#[ignore = "on request: reads an archive of the AIT Log Data Set (7.1 GB); run in release"]
fn the_ait_archive_is_read_within_the_memory_limit() {
    let _guard = ONE_AT_A_TIME
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    let archive = std::env::var_os("L2D_AIT_ARCHIVE").map_or_else(
        || {
            workspace_root()
                .join("data")
                .join("ait-lds-v2")
                .join("russellmitchell.zip")
        },
        PathBuf::from,
    );
    let entry_patterns = std::env::var("L2D_AIT_ENTRY").unwrap_or_else(|_| "*.log".to_string());
    let limit =
        parse_memory_size(&std::env::var("L2D_AIT_LIMIT").unwrap_or_else(|_| "512MB".to_string()))
            .unwrap();
    let batch_rows = std::env::var("L2D_AIT_BATCH_ROWS")
        .ok()
        .map(|rows| rows.parse().unwrap());
    let settings = ZipInputSettings {
        entries: entry_patterns
            .split(';')
            .filter(|pattern| !pattern.is_empty())
            .map(str::to_string)
            .collect(),
        ..ZipInputSettings::default()
    };
    let memory = MemorySettings {
        memory_limit_bytes: Some(limit),
        max_batch_rows: batch_rows,
        ..MemorySettings::default()
    };
    let usable = limit - BASELINE;
    let archive_bytes = std::fs::metadata(&archive).unwrap().len();
    eprintln!(
        "AIT archive {} ({archive_bytes} bytes), entry patterns {:?}, memory limit {limit} bytes \
         ({usable} bytes beside the tool's own share), batch rows {batch_rows:?}",
        archive.display(),
        settings.entries
    );

    // Opening: the content hash (one pass over the whole file) and the directory.
    let mut budget = MemoryBudget::observe(&memory).unwrap();
    eprintln!(
        "free physical memory at the start: {} bytes",
        budget.free_bytes()
    );
    let before = CURRENT.load(Ordering::Relaxed) as u64;
    let started = std::time::Instant::now();
    let ((mut input, opened), open_growth) = measure(|| {
        let input = ZipInput::open(&archive, &settings, &budget).unwrap();
        (input, started.elapsed())
    });
    eprintln!(
        "opened in {opened:.1?} ({:.0} MB/s over the file): heap growth {:.1} MiB, held {:.1} MiB",
        archive_bytes as f64 / 1e6 / opened.as_secs_f64(),
        open_growth as f64 / MIB as f64,
        input.held_bytes() as f64 / MIB as f64
    );

    // Reading: the peak stays counted from before the archive was opened.
    let reading = std::time::Instant::now();
    let mut rows = 0u64;
    let mut batches = 0u64;
    let mut largest = 0usize;
    let mut text_bytes = 0u64;
    for batch in input.batches(&mut budget) {
        let batch = batch.unwrap();
        rows += batch.len() as u64;
        batches += 1;
        largest = largest.max(batch.len());
        text_bytes += batch
            .frame()
            .column("text")
            .unwrap()
            .str()
            .unwrap()
            .into_no_null_iter()
            .map(|text| text.len() as u64)
            .sum::<u64>();
    }
    let read = reading.elapsed();
    let peak = PEAK.load(Ordering::Relaxed) as u64;
    let growth = peak.saturating_sub(before);
    let held = input.held_bytes();
    let plan = input.batch_plan().cloned().unwrap();
    let summary = input.finish();

    let mut reasons: BTreeMap<String, u64> = BTreeMap::new();
    let mut read_entries = 0u64;
    for entry in &summary.entries {
        match &entry.skipped {
            None => read_entries += 1,
            Some(EntrySkip::Damaged(reason)) => {
                eprintln!("damaged entry {}: {reason}", entry.path);
                *reasons.entry("damaged".into()).or_default() += 1;
            }
            Some(EntrySkip::UnsupportedMethod(method)) => {
                *reasons.entry(format!("method {method}")).or_default() += 1;
            }
            Some(other) => *reasons.entry(format!("{other:?}")).or_default() += 1,
        }
    }
    let mut skip_reasons: BTreeMap<&str, u64> = BTreeMap::new();
    for record in &summary.input.skipped {
        let kind = if record.reason.starts_with("record of") {
            "longer than the maximum record length"
        } else {
            record.reason.as_str()
        };
        *skip_reasons.entry(kind).or_default() += 1;
    }
    eprintln!(
        "entries: {} in the directory, {read_entries} read, not read {reasons:?}",
        summary.entries.len()
    );
    eprintln!(
        "records: {} read in {read:.1?} ({:.0} records/s), {} distinct texts ({} bytes of text) \
         in {batches} batches (largest {largest} rows), {} skipped {skip_reasons:?}",
        summary.input.records,
        summary.input.records as f64 / read.as_secs_f64(),
        summary.input.distinct_texts,
        text_bytes,
        summary.input.skipped.len(),
    );
    eprintln!("plan: {plan}");
    eprintln!(
        "memory: heap peak {:.1} MiB above the heap before opening = {:.2} x the {:.1} MiB the \
         limit leaves; held at the end {:.1} MiB; sha256 {}",
        growth as f64 / MIB as f64,
        growth as f64 / usable as f64,
        usable as f64 / MIB as f64,
        held as f64 / MIB as f64,
        summary.input.content_sha256
    );
    assert_eq!(summary.input.distinct_texts, rows);
    assert_eq!(
        summary
            .entries
            .iter()
            .map(|entry| entry.records)
            .sum::<u64>(),
        summary.input.records
    );
    assert!(read_entries > 0, "the patterns matched no readable entry");
    assert!(
        growth <= usable,
        "the heap grew by {growth} bytes under a limit that leaves {usable} bytes"
    );
}
