//! Deduplication on disk: the rows and counts of the memory path, its files kept in its
//! directory and removed when the read is dropped or fails, a set that outgrows the
//! memory limit going on on disk, and what the selected entries hold known before the
//! read.

use super::*;

// --- Deduplication on disk -----------------------------------------------------------------

/// Reads the archive with a spill directory; the set in memory holds at most
/// `set_texts` texts when given.
fn read_with_spill(
    path: &Path,
    settings: &ZipInputSettings,
    spill: &Path,
    set_texts: Option<u64>,
    budget: &mut MemoryBudget,
) -> Result<Read, L2dError> {
    let mut input = ZipInput::open(path, settings, budget)?;
    input.spill_into(spill, set_texts)?;
    let mut rows = Vec::new();
    for batch in input.batches(budget) {
        let batch: LogsFrame = batch?;
        assert!(!batch.is_empty(), "a batch without rows is not handed out");
        for record in batch.records() {
            rows.push((record.text, record.first_position, 0));
        }
    }
    let mut counts = Vec::new();
    for chunk in input.occurrence_counts() {
        counts.extend(chunk?);
    }
    assert_eq!(counts.len(), rows.len(), "one count per row handed out");
    for (row, count) in rows.iter_mut().zip(counts) {
        row.2 = count;
    }
    assert!(input.batch_plan().is_some());
    let on_disk = input.disk_dedup().map(|report| {
        assert_eq!(
            report.set_texts + report.spilled_distinct,
            rows.len() as u64,
            "{report:?}"
        );
        assert!(
            report.spilled_records >= report.spilled_distinct,
            "{report:?}"
        );
        report.set_texts
    });
    Ok(Read {
        rows,
        summary: input.finish(),
        on_disk,
    })
}

#[test]
fn deduplication_on_disk_gives_the_rows_and_counts_of_the_memory_path() {
    let scratch = Scratch::new("equal");
    let path = scratch.write("repeating.zip", &repeating());
    let settings = ZipInputSettings {
        max_record_bytes: 200,
        ..ZipInputSettings::default()
    };
    let reference = read_in_memory(&path, &settings, None);
    assert_eq!(reference.summary.input.records, 2_011);
    assert_eq!(reference.rows.len(), 467);
    assert_eq!(reference.summary.input.skipped.len(), 10);
    let total: u64 = reference.rows.iter().map(|row| u64::from(row.2)).sum();
    assert_eq!(total, 2_011 - 10);
    assert_eq!(reference.rows[0], ("GET /page/0 200".to_string(), 1, 24));

    let spill = scratch.path("spill");
    for batch_rows in [1, 3, 100, 4_096] {
        assert_eq!(
            read_in_memory(&path, &settings, Some(batch_rows)),
            reference,
            "in memory, batches of {batch_rows}"
        );
        for set_texts in [None, Some(0), Some(37), Some(200), Some(466), Some(467)] {
            // Batches of one row are slow to read: two of the cases are enough there.
            if batch_rows == 1 && !matches!(set_texts, Some(0 | 200)) {
                continue;
            }
            let mut budget = budget(None, Some(batch_rows));
            let read = read_with_spill(&path, &settings, &spill, set_texts, &mut budget)
                .unwrap_or_else(|error| panic!("{batch_rows} {set_texts:?}: {error}"));
            let what = format!("batches of {batch_rows}, at most {set_texts:?} texts in memory");
            assert_eq!(read.rows, reference.rows, "{what}");
            assert_eq!(read.summary, reference.summary, "{what}");
            match set_texts {
                // With room for every text nothing goes to disk.
                None | Some(467) => assert_eq!(read.on_disk, None, "{what}"),
                Some(most) => {
                    let held = read
                        .on_disk
                        .unwrap_or_else(|| panic!("{what}: not on disk"));
                    assert!(held <= most, "{what}: {held} texts in memory");
                }
            }
            // Nothing is left of the deduplication on disk.
            assert!(!spill.exists(), "{what}: {:?}", listing(&spill));
        }
    }
    assert_eq!(listing(&scratch.dir), ["repeating.zip"]);
}

#[test]
fn the_files_of_deduplication_on_disk_stay_in_its_directory() {
    let scratch = Scratch::new("inside");
    // Entry names that would leave the directory if they were used as paths.
    let content = |tag: &str| {
        (0..300)
            .map(|line| format!("{tag} {}\n", line % 90))
            .collect::<String>()
    };
    let (up, absolute, plain) = (content("up"), content("absolute"), content("up"));
    let bytes = archive(&[
        ("../../escaped.log", up.as_bytes()),
        ("/absolute.log", absolute.as_bytes()),
        ("C:\\drive.log", plain.as_bytes()),
    ]);
    let path = scratch.write("names.zip", &bytes);
    let spill = scratch.path("work/dedup");
    let mut budget = budget(None, Some(16));
    let settings = ZipInputSettings::default();

    let mut input = ZipInput::open(&path, &settings, &budget).unwrap();
    input.spill_into(&spill, Some(10)).unwrap();
    let mut rows = 0;
    let mut seen_files = Vec::new();
    for batch in input.batches(&mut budget) {
        rows += batch.unwrap().len();
        seen_files = listing(&spill);
    }
    assert_eq!(rows, 180);
    // While it ran, the directory held files with made-up names only.
    assert!(!seen_files.is_empty());
    for file in &seen_files {
        assert!(
            file.ends_with(".bin") && !file.contains("log") && !file.contains('/'),
            "{seen_files:?}"
        );
    }
    let summary = input.finish();
    assert_eq!(summary.input.distinct_texts, 180);
    assert_eq!(listing(&scratch.dir), ["names.zip", "work"]);

    // A spill directory that holds something is not used.
    std::fs::create_dir_all(&spill).unwrap();
    std::fs::write(spill.join("keep.txt"), b"mine").unwrap();
    let mut input = ZipInput::open(&path, &settings, &budget).unwrap();
    let error = input.spill_into(&spill, None).unwrap_err();
    assert!(matches!(error, L2dError::Refused { .. }), "{error}");
    drop(input);
    assert_eq!(std::fs::read(spill.join("keep.txt")).unwrap(), b"mine");
}

#[test]
fn a_read_that_is_dropped_or_fails_removes_its_files() {
    let scratch = Scratch::new("dropped");
    let path = scratch.write("repeating.zip", &repeating());
    let spill = scratch.path("spill");
    let mut budget = budget(None, Some(50));
    let mut input = ZipInput::open(&path, &ZipInputSettings::default(), &budget).unwrap();
    input.spill_into(&spill, Some(5)).unwrap();
    let mut batches = input.batches(&mut budget);
    batches.next().unwrap().unwrap();
    batches.next();
    drop(batches);
    assert!(!listing(&spill).is_empty());
    drop(input);
    assert!(!spill.exists());
}

#[test]
fn a_set_that_outgrows_the_memory_limit_goes_on_on_disk() {
    let scratch = Scratch::new("outgrown");
    // 300,000 distinct lines, each twice, the second time in another entry and in
    // reverse: the set of their keys needs a table of 11 MiB and 22 MiB to grow to it.
    let lines = 300_000u32;
    let mut forward = String::new();
    let mut backward = String::new();
    for line in 0..lines {
        forward.push_str(&format!("line {line}\n"));
        backward.push_str(&format!("line {}\n", lines - 1 - line));
    }
    let path = scratch.write(
        "many.zip",
        &archive(&[
            ("forward.log", forward.as_bytes()),
            ("backward.log", backward.as_bytes()),
        ]),
    );
    let settings = ZipInputSettings::default();
    let limit = Some(l2d_core::memory::PROCESS_BASELINE_BYTES + 20 * MIB);

    // In memory alone the read is refused, with the memory needed and available.
    let mut short = budget(limit, None);
    let mut input = ZipInput::open(&path, &settings, &short).unwrap();
    let error = input
        .batches(&mut short)
        .find_map(Result::err)
        .expect("the read is refused in memory");
    assert!(matches!(error, L2dError::Refused { .. }), "{error}");
    assert!(error.to_string().contains("deduplication set"), "{error}");
    drop(input);

    // With a spill directory it completes, with the rows of a read with room.
    let mut short = budget(limit, None);
    let spill = scratch.path("spill");
    let read = read_with_spill(&path, &settings, &spill, None, &mut short).unwrap();
    let held = read.on_disk.expect("the read went on on disk");
    assert!(held > 0 && held < u64::from(lines), "{held}");
    assert_eq!(read.rows.len() as u64, u64::from(lines));
    assert_eq!(read.summary.input.distinct_texts, u64::from(lines));
    assert_eq!(read.summary.input.records, 2 * u64::from(lines));
    for (index, (text, position, count)) in read.rows.iter().enumerate() {
        assert_eq!(text, &format!("line {index}"));
        assert_eq!(*position, index as u64 + 1);
        assert_eq!(*count, 2);
    }
    assert!(!spill.exists());
}

#[test]
fn what_the_selected_entries_hold_is_known_before_the_read() {
    let scratch = Scratch::new("selected");
    let path = scratch.write("repeating.zip", &repeating());
    let budget = budget(None, None);
    let all = ZipInput::open(&path, &ZipInputSettings::default(), &budget).unwrap();
    let logs = ZipInput::open(
        &path,
        &ZipInputSettings {
            entries: vec!["logs/*".into()],
            ..ZipInputSettings::default()
        },
        &budget,
    )
    .unwrap();
    let (all, logs) = (all.selected_bytes(), logs.selected_bytes());
    assert_eq!((all.entries, logs.entries), (3, 2));
    assert!(
        logs.unpacked < all.unpacked && logs.packed < all.packed,
        "{all:?} {logs:?}"
    );
    assert!(all.packed < all.unpacked, "{all:?}");
}
