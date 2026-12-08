//! Equality with reading one entry at a time: the batches and summary of entries read
//! at once, entries larger than a piece, a damaged entry, and a read stopped early.

use super::*;

// --- Equality with reading one entry at a time --------------------------------------------

#[test]
fn entries_read_at_once_give_the_batches_and_summary_of_one_at_a_time() {
    let scratch = Scratch::new("equal");
    let path = scratch.write("varied.zip", &varied(false));
    let reference = same_as_one_at_a_time(&path, None, &[2, 3, MAX_ENTRIES_AT_ONCE]);
    // 22 entries; 21 are opened (all but the directory), 18 are read to their end.
    assert_eq!(reference.summary.entries.len(), 22);
    assert_eq!(reference.summary.read().count(), 18);
    assert!(reference.summary.input.records > 1_000);
    // Six blank lines in one entry, three times a long, a blank and a broken line in
    // another.
    assert_eq!(reference.summary.input.skipped.len(), 15);
    // Batches of one row are slow to read: two numbers are enough there.
    let single = same_as_one_at_a_time(&path, Some(1), &[3, MAX_ENTRIES_AT_ONCE]);
    same_as_one_at_a_time(&path, Some(7), &[2, 5, MAX_ENTRIES_AT_ONCE]);
    // The rows of the default batch size are those of batches of one row.
    let rows = |read: &Read| {
        read.rows()
            .into_iter()
            .map(|(text, position, _)| (text.clone(), *position))
            .collect::<Vec<_>>()
    };
    assert_eq!(rows(&single), rows(&reference));
    assert_eq!(single.counts, reference.counts);
    assert_eq!(single.summary, reference.summary);
}

#[test]
fn entries_larger_than_a_piece_give_the_batches_of_one_at_a_time() {
    let scratch = Scratch::new("big");
    let path = scratch.write("big.zip", &varied(true));
    for (batch_rows, at_once) in [
        (Some(100), &[2, MAX_ENTRIES_AT_ONCE][..]),
        (None, &[2, 3, MAX_ENTRIES_AT_ONCE][..]),
    ] {
        let read = same_as_one_at_a_time(&path, batch_rows, at_once);
        let big = read
            .summary
            .entries
            .iter()
            .find(|entry| entry.path == "f/big-one.log")
            .unwrap();
        assert_eq!((big.records, &big.skipped), (12_000, &None));
    }
}

#[test]
fn a_damaged_entry_keeps_its_lines_when_entries_are_read_at_once() {
    let scratch = Scratch::new("damaged");
    let path = scratch.write("varied.zip", &varied(false));
    let read = same_as_one_at_a_time(&path, Some(7), &[4]);
    let damaged: Vec<_> = read.summary.damaged().collect();
    assert_eq!(damaged.len(), 1, "{:?}", read.summary.entries);
    assert_eq!(damaged[0].path, "d/damaged.log");
    assert_eq!(damaged[0].records, 601);
    assert_eq!(
        damaged[0].skipped,
        Some(EntrySkip::Damaged(
            "reading stopped after line 601: it fails its checksum".into()
        ))
    );
    // The lines before the damage and the entries after it are read.
    let texts: Vec<&str> = read
        .rows()
        .into_iter()
        .map(|(text, _, _)| text.as_str())
        .collect();
    assert!(texts.contains(&"damaged entry line 599 GET /page/4 200"));
    assert!(texts.contains(&"after 79"));
    let by_path = |path: &str| {
        read.summary
            .entries
            .iter()
            .find(|entry| entry.path == path)
            .unwrap()
            .skipped
            .clone()
    };
    assert_eq!(by_path("c/capture.pcap"), Some(EntrySkip::NotText));
    assert_eq!(by_path("c/nested.zip"), Some(EntrySkip::NestedArchive));
    assert_eq!(by_path("a/"), Some(EntrySkip::Directory));
    assert_eq!(by_path("b/rotated.log.1.gz"), None);
    assert_eq!(by_path("a/empty.log"), None);
}

#[test]
fn a_read_stopped_early_leaves_the_summary_of_one_at_a_time() {
    let scratch = Scratch::new("stopped");
    let path = scratch.write("big.zip", &varied(true));
    let stopped = |at_once: usize| {
        let mut budget = budget(None, Some(50));
        let mut input = ZipInput::open(&path, &settings(Some(at_once)), &budget).unwrap();
        let mut batches = input.batches(&mut budget);
        let first: Vec<Vec<(String, u64, u32)>> = (0..9)
            .map(|_| {
                let batch = batches.next().unwrap().unwrap();
                batch
                    .records()
                    .map(|record| (record.text, record.first_position, record.occurrences))
                    .collect()
            })
            .collect();
        // The batches are let go before the end of the archive: the readers stop.
        drop(batches);
        (first, input.finish())
    };
    let one = stopped(1);
    assert!(
        one.1
            .entries
            .iter()
            .any(|entry| entry.skipped == Some(EntrySkip::NotReached)),
        "the read stopped before the end"
    );
    for at_once in [2, MAX_ENTRIES_AT_ONCE] {
        assert_eq!(stopped(at_once), one, "{at_once} entries at once");
    }
}
