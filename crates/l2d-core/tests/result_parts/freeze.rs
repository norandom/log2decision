//! Remediation after the review of d03b1db: a partition is given room by its distinct
//! keys at any batch size, and a read makes its work directory only at the freeze,
//! where too little free disk is refused.

use super::*;

// --- Task 1.20, remediation after the review of d03b1db ------------------------------------

/// The archive of the review of d03b1db: 300,000 distinct filler lines, then 1,000,000
/// rows of only 10 distinct texts, all of whose keys fall into partition 0.
fn filler_then_ten() -> Vec<u8> {
    let mut content = String::new();
    for line in 0..300_000 {
        content.push_str(&format!("filler line number {line} of the archive\n"));
    }
    let mut ten = Vec::new();
    let mut index = 0u64;
    while ten.len() < 10 {
        let text = format!("dup{index}");
        if Sha256::digest(text.as_bytes())[0] % 64 == 0 {
            ten.push(text);
        }
        index += 1;
    }
    for row in 0..1_000_000 {
        content.push_str(&ten[row % 10]);
        content.push('\n');
    }
    archive(&[("dup.log", content.as_bytes())])
}

/// Remediation, item 3: the room a partition needs is decided by the distinct keys it
/// holds, not by its rows on disk, whose number grows as the batches get smaller
/// (requirement 12.6: the outcome does not depend on the batch size). The archive of
/// the review, read four times; in batches of 10 that takes minutes in a debug build,
/// so the test runs on request. The default run has the same case on `Spill` itself
/// (`zip_spill::tests`).
///
/// ```text
/// cargo test -j 4 -p l2d-core --test result_parts -- --ignored --nocapture distinct_keys
/// ```
#[test]
#[ignore = "on request: reads 1,300,000 records in batches of 10; minutes in a debug build"]
fn a_partition_is_given_room_by_its_distinct_keys_at_any_batch_size() {
    let scratch = Scratch::new("ten");
    let path = scratch.write("dup.zip", &filler_then_ten());
    let settings = ZipInputSettings::default();
    let spill = scratch.path("spill");
    // The directory named before the read (`baseline score`) and made at the freeze
    // (`ingest`), each under the limit of the review.
    for when_needed in [false, true] {
        for batch_rows in [Some(10), Some(64), Some(1_024), None] {
            let what = format!("made at the freeze: {when_needed}, batches of {batch_rows:?}");
            let mut budget = budget(Some(42 * MIB), batch_rows);
            let mut input = ZipInput::open(&path, &settings, &budget).unwrap();
            match when_needed {
                false => input.spill_into(&spill, None).unwrap(),
                true => input.spill_when_needed(&spill, None),
            }
            let mut rows = 0u64;
            for batch in input.batches(&mut budget) {
                let batch = batch.unwrap_or_else(|error| panic!("{what}: {error}"));
                rows += batch.len() as u64;
            }
            let mut occurrences = 0u64;
            if !when_needed {
                for chunk in input.occurrence_counts() {
                    occurrences += chunk
                        .unwrap()
                        .iter()
                        .map(|count| u64::from(*count))
                        .sum::<u64>();
                }
            }
            let report = input
                .disk_dedup()
                .unwrap_or_else(|| panic!("{what}: the read stayed in memory"));
            let summary = input.finish();
            assert_eq!(
                (summary.input.records, summary.input.distinct_texts, rows),
                (1_300_000, 300_010, 300_010),
                "{what}: {report:?}"
            );
            if !when_needed {
                assert_eq!(occurrences, 1_300_000, "{what}");
            }
            assert!(!spill.exists(), "{what}: {:?}", listing(&scratch.dir));
        }
    }
}

/// Remediation, item 1: a read that names its work directory for when the set no
/// longer fits makes nothing, checks no disk and holds nothing more while the set fits.
#[test]
fn a_read_that_fits_in_memory_makes_no_directory_and_holds_nothing_more() {
    let scratch = Scratch::new("fits");
    let path = scratch.write("repeating.zip", &repeating());
    let settings = ZipInputSettings {
        max_record_bytes: 200,
        ..ZipInputSettings::default()
    };
    let reference = read_in_memory(&path, &settings, Some(100));
    let work = scratch.path("work/run");
    let mut budget = budget(None, Some(100));
    let mut input = ZipInput::open(&path, &settings, &budget).unwrap();
    let held = input.held_bytes();
    input.spill_when_needed(&work, None);
    // No free disk at all: a check would refuse the read.
    input.check_disk_at_freeze(FreezeDiskCheck {
        beside: Vec::new(),
        free_bytes: Some(0),
    });
    assert_eq!(input.held_bytes(), held, "nothing more is held");
    let mut rows = Vec::new();
    for batch in input.batches(&mut budget) {
        for record in batch.unwrap().records() {
            rows.push((record.text, record.first_position, 0));
        }
        assert!(!scratch.path("work").exists(), "a directory was made");
    }
    for row in &mut rows {
        row.2 = u32::try_from(input.occurrences(&row.0)).unwrap();
    }
    assert!(input.disk_dedup().is_none());
    assert!(input.freeze_disk().is_none());
    assert_eq!(rows, reference.rows);
    assert_eq!(input.finish(), reference.summary);
    assert_eq!(listing(&scratch.dir), ["repeating.zip"]);
}

/// Remediation, item 1: when the set no longer fits, the directory is made then, the
/// disk is checked then, the rows are those of a read in memory, and what was made
/// is gone when the read is finished.
#[test]
fn a_read_that_outgrows_the_memory_makes_its_directory_at_the_freeze() {
    let scratch = Scratch::new("freeze");
    let path = scratch.write("repeating.zip", &repeating());
    let settings = ZipInputSettings {
        max_record_bytes: 200,
        ..ZipInputSettings::default()
    };
    let reference = read_in_memory(&path, &settings, Some(100));
    let work = scratch.path("a/b/run");
    let mut budget = budget(None, Some(100));
    let mut input = ZipInput::open(&path, &settings, &budget).unwrap();
    input.spill_when_needed(&work, Some(200));
    input.check_disk_at_freeze(FreezeDiskCheck {
        beside: vec![("something else".to_string(), 7)],
        free_bytes: Some(u64::MAX),
    });
    let mut rows = Vec::new();
    let mut made = Vec::new();
    for batch in input.batches(&mut budget) {
        for record in batch.unwrap().records() {
            rows.push((record.text, record.first_position, 0));
        }
        made.push(work.exists());
    }
    assert_eq!(made.first(), Some(&false), "{made:?}");
    assert_eq!(made.last(), Some(&true), "{made:?}");
    let report = input.disk_dedup().expect("the read went on on disk");
    assert!(report.set_texts <= 200, "{report:?}");
    assert_eq!(report.set_texts + report.spilled_distinct, 467);
    let disk = input
        .freeze_disk()
        .expect("the disk was checked at the freeze");
    assert_eq!(disk.directory, work);
    assert_eq!(disk.free_bytes, u64::MAX);
    assert_eq!(
        disk.estimated_bytes,
        input.selected_bytes().dedup_disk_bytes() + 7
    );
    // The occurrence counts of every row are not kept by such a read.
    let counts = input.occurrence_counts().next().expect("one item");
    assert!(counts.is_err());
    let texts = |rows: &[(String, u64, u32)]| {
        rows.iter()
            .map(|(text, position, _)| (text.clone(), *position))
            .collect::<Vec<_>>()
    };
    assert_eq!(texts(&rows), texts(&reference.rows));
    assert_eq!(input.finish(), reference.summary);
    assert_eq!(listing(&scratch.dir), ["repeating.zip"]);
}

/// Remediation, item 1: too little free disk at the freeze is a refusal there, with
/// what was read, and nothing is left; a read with its directory named before the read
/// (`baseline score`) takes the same check at the freeze, and none while the set fits.
#[test]
fn too_little_disk_at_the_freeze_is_refused_there_and_leaves_nothing() {
    let scratch = Scratch::new("freeze-disk");
    let path = scratch.write("repeating.zip", &repeating());
    let settings = ZipInputSettings {
        max_record_bytes: 200,
        ..ZipInputSettings::default()
    };
    let check = || FreezeDiskCheck {
        beside: vec![("the result parts".to_string(), 5)],
        free_bytes: Some(1),
    };
    let refused = |input: &mut ZipInput, budget: &mut MemoryBudget| {
        let error = input
            .batches(budget)
            .find_map(Result::err)
            .expect("the read is refused at the freeze");
        assert!(matches!(error, L2dError::Refused { .. }), "{error}");
        let text = error.to_string();
        for part in [
            "for deduplication on disk",
            "5 B (5 bytes) for the result parts",
            "1 B (1 bytes) is free there",
            "stopped after ",
        ] {
            assert!(text.contains(part), "{part}: {text}");
        }
        assert!(!text.contains("nothing was read"), "{text}");
    };

    // The directory is made at the freeze.
    let work = scratch.path("a/run");
    let mut memory = budget(None, Some(100));
    let mut input = ZipInput::open(&path, &settings, &memory).unwrap();
    input.spill_when_needed(&work, Some(200));
    input.check_disk_at_freeze(check());
    refused(&mut input, &mut memory);
    let summary = input.finish();
    assert!(summary.input.records > 0 && summary.input.records < 2_011);
    assert_eq!(listing(&scratch.dir), ["repeating.zip"]);

    // The directory is named before the read: no check while the set fits ...
    let spill = scratch.path("work/dedup");
    let mut memory = budget(None, Some(100));
    let mut input = ZipInput::open(&path, &settings, &memory).unwrap();
    input.spill_into(&spill, None).unwrap();
    input.check_disk_at_freeze(check());
    for batch in input.batches(&mut memory) {
        batch.unwrap();
    }
    assert!(input.freeze_disk().is_none());
    drop(input);
    // ... and the check at the freeze when it does not.
    let mut memory = budget(None, Some(100));
    let mut input = ZipInput::open(&path, &settings, &memory).unwrap();
    input.spill_into(&spill, Some(200)).unwrap();
    input.check_disk_at_freeze(check());
    refused(&mut input, &mut memory);
    drop(input);
    assert!(!spill.exists(), "{:?}", listing(&scratch.dir));
}
