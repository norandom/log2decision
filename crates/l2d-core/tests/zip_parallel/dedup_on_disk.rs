//! Deduplication on disk with entries read at once: the rows and counts of one at a
//! time, a freeze inside the first batch, and a set that outgrows a tight limit.

use super::*;

// --- Deduplication on disk -----------------------------------------------------------------

#[test]
fn deduplication_on_disk_gives_the_rows_and_counts_of_one_at_a_time() {
    let scratch = Scratch::new("spill");
    let small = scratch.write("varied.zip", &varied(false));
    let big = scratch.write("big.zip", &varied(true));
    let spill = scratch.path("spill");
    for (path, set_texts, batch_rows) in [
        (&small, Some(0), Some(7)),
        (&small, Some(150), Some(7)),
        (&small, Some(150), None),
        (&big, Some(0), None),
        (&big, Some(2_000), None),
    ] {
        let (reference, _) = read(path, &settings(Some(1)), None);
        let what = format!("at most {set_texts:?} texts in memory, batches of {batch_rows:?}");
        let read_at = |at_once: usize| {
            read_with(
                path,
                &settings(Some(at_once)),
                &mut budget(None, batch_rows),
                Some((&spill, set_texts)),
            )
            .unwrap_or_else(|error| panic!("{what}, {at_once} at once: {error}"))
        };
        let (one, _) = read_at(1);
        assert!(one.dedup.is_some(), "{what}: on disk");
        assert!(!spill.exists(), "{what}: the files are removed");
        for at_once in [2, MAX_ENTRIES_AT_ONCE] {
            let (several, counted) = read_at(at_once);
            assert_eq!(counted, at_once, "{what}");
            assert_eq!(several, one, "{what}, {at_once} at once");
            assert!(!spill.exists(), "{what}: the files are removed");
        }
        // And the rows and counts of a read in memory alone.
        let rows = |read: &Read| {
            read.rows()
                .into_iter()
                .map(|(text, position, _)| (text.clone(), *position))
                .collect::<Vec<_>>()
        };
        assert_eq!(rows(&one), rows(&reference), "{what}");
        assert_eq!(one.counts, reference.counts, "{what}");
        assert_eq!(one.summary, reference.summary, "{what}");
    }
}

#[test]
fn freeze_inside_the_first_batch_preserves_rows_while_readers_are_active() {
    let scratch = Scratch::new("freeze-inside-batch");
    let path = scratch.write("big.zip", &varied(true));
    let spill = scratch.path("spill");
    let (reference, _) = read(&path, &settings(Some(1)), Some(1024));
    // No previously completed batch exists when the first batch crosses this set
    // threshold. This exercises accept_batch's freeze, rather than the between-batch
    // memory check, with later-entry readers already running and handing on pieces.
    for at_once in [2, MAX_ENTRIES_AT_ONCE] {
        let (got, readers) = read_with(
            &path,
            &settings(Some(at_once)),
            &mut budget(None, Some(1024)),
            Some((&spill, Some(3))),
        )
        .unwrap();
        assert_eq!(readers, at_once);
        let disk = got.dedup.as_ref().unwrap();
        assert_eq!(disk.set_texts, 0, "frozen before accepting the first batch");
        assert!(disk.spilled_records > 1024);
        let texts = |read: &Read| {
            read.rows()
                .into_iter()
                .map(|(text, position, _)| (text.clone(), *position))
                .collect::<Vec<_>>()
        };
        assert_eq!(texts(&got), texts(&reference));
        assert_eq!(got.counts, reference.counts);
        assert_eq!(got.summary, reference.summary);
        assert!(!spill.exists());
    }
}

#[test]
fn a_set_that_outgrows_a_tight_limit_goes_to_disk_with_entries_read_at_once() {
    let scratch = Scratch::new("tight");
    // 250,000 distinct lines in each of four entries, each line in two of them: the
    // 500,000 keys need a table of 22 MiB, and 33 MiB to grow to it.
    let lines = 250_000u32;
    let entry = |from: u32, reverse: bool| {
        let mut content = String::new();
        for line in 0..lines {
            let line = if reverse { lines - 1 - line } else { line };
            content.push_str(&format!("line {}\n", from + line));
        }
        content.into_bytes()
    };
    let path = scratch.write(
        "many.zip",
        &archive(&[
            ("one.log".into(), entry(0, false), Pack::Deflated),
            ("two.log".into(), entry(lines, false), Pack::Deflated),
            ("three.log".into(), entry(0, true), Pack::Deflated),
            ("four.log".into(), entry(lines, true), Pack::Stored),
        ]),
    );
    let spill = scratch.path("spill");
    // What is held before the first record with two readers (some 38 MiB of readers,
    // the buffers of deduplication on disk, the fixed memory of a batch), as the
    // refusal under the smallest limit that reads at all states it.
    let mut tight = budget(Some(PROCESS_BASELINE_BYTES + 4 * MIB + 256 * 1024), None);
    let mut input = ZipInput::open(&path, &settings(Some(2)), &tight).unwrap();
    input.spill_into(&spill, None).unwrap();
    let message = input
        .batches(&mut tight)
        .next()
        .expect("an item")
        .expect_err("refused")
        .to_string();
    drop(input);
    let needs = message
        .split(" bytes) before its next record")
        .next()
        .filter(|before| before.len() < message.len())
        .and_then(|before| before.rsplit('(').next()?.parse::<u64>().ok())
        .unwrap_or_else(|| panic!("{message}"));
    // 8 MiB beside that: the set goes to disk when entries are read at once (its growth
    // to 500,000 keys takes 33 MiB), and has room in memory one at a time, where the
    // memory of the second reader is free. The limit follows the readers' size.
    let limit = Some(PROCESS_BASELINE_BYTES + needs + 8 * MIB);
    let read_at = |at_once: usize| {
        let (read, counted) = read_with(
            &path,
            &settings(Some(at_once)),
            &mut budget(limit, None),
            Some((&spill, None)),
        )
        .unwrap_or_else(|error| panic!("{at_once} at once: {error}"));
        assert_eq!(counted, at_once);
        assert!(!spill.exists());
        read
    };
    let one = read_at(1);
    assert!(one.dedup.is_none(), "one at a time has room in memory");
    assert_eq!(one.summary.input.records, 4 * u64::from(lines));
    assert_eq!(one.summary.input.distinct_texts, 2 * u64::from(lines));
    for (index, ((text, position, _), count)) in one.rows().into_iter().zip(&one.counts).enumerate()
    {
        let index = index as u64;
        let (entry, line) = if index < u64::from(lines) {
            (0, index + 1)
        } else {
            (1, index - u64::from(lines) + 1)
        };
        assert_eq!(text, &format!("line {index}"));
        assert_eq!(*position, (entry << 40) | line);
        assert_eq!(*count, 2);
    }
    let several = read_at(2);
    let held = several.dedup.as_ref().expect("on disk").set_texts;
    assert!(held > 0 && held < 2 * u64::from(lines), "{held}");
    // The point of the freeze follows from what is held, so the batches may be cut
    // otherwise and a row's count in its batch may differ (a frame from disk counts
    // over the archive); the rows, the counts over the archive and the summary may not.
    let rows = |read: &Read| {
        read.rows()
            .into_iter()
            .map(|(text, position, _)| (text.clone(), *position))
            .collect::<Vec<_>>()
    };
    assert_eq!(rows(&several), rows(&one));
    assert_eq!(several.counts, one.counts);
    assert_eq!(several.summary, one.summary);
}
