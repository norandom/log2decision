//! What the readers take and how many there are: readers that do not fit the memory
//! limit are refused before a record is read, and the entries read at once are bounded
//! and stated.

use super::*;

// --- What the readers take, and how many there are ----------------------------------------

#[test]
fn readers_that_do_not_fit_the_memory_limit_are_refused_before_a_record_is_read() {
    let scratch = Scratch::new("refused");
    let path = scratch.write("varied.zip", &varied(false));
    let limit = Some(PROCESS_BASELINE_BYTES + 10 * MIB);
    // One at a time the archive is read within the limit.
    let (one, _) = read_with(&path, &settings(Some(1)), &mut budget(limit, None), None)
        .expect("one entry at a time fits");
    // All of them at once do not fit; nothing is read.
    let mut short = budget(limit, None);
    let mut input = ZipInput::open(&path, &settings(Some(MAX_ENTRIES_AT_ONCE)), &short).unwrap();
    let first = input.batches(&mut short).next().expect("an item");
    let error = first.expect_err("refused");
    assert!(matches!(error, L2dError::Refused { .. }), "{error}");
    let message = error.to_string();
    assert!(
        message.contains(&format!(
            "the readers of {MAX_ENTRIES_AT_ONCE} entries read at once"
        )),
        "{message}"
    );
    assert!(message.contains("fewer entries at once"), "{message}");
    assert!(message.contains("stopped after 0 records"), "{message}");
    assert_eq!(input.entries_at_once(), MAX_ENTRIES_AT_ONCE);
    let summary = input.finish();
    assert_eq!(summary.input.records, 0);
    assert!(
        summary
            .entries
            .iter()
            .all(|entry| entry.skipped == Some(EntrySkip::NotReached) && entry.records == 0)
    );
    // The default takes one at a time under this limit and reads it.
    let (default, counted) = read_with(&path, &settings(None), &mut budget(limit, None), None)
        .expect("the default fits");
    assert_eq!(counted, 1);
    assert_eq!(default, one);
}

#[test]
fn the_entries_read_at_once_are_bounded_and_stated() {
    let scratch = Scratch::new("bounded");
    let path = scratch.write("varied.zip", &varied(false));
    for wrong in [0, MAX_ENTRIES_AT_ONCE + 1] {
        let error = ZipInput::open(&path, &settings(Some(wrong)), &budget(None, None))
            .expect_err("refused");
        assert!(matches!(error, L2dError::InvalidInput { .. }), "{error}");
        assert!(
            error
                .to_string()
                .contains(&format!("1 to {MAX_ENTRIES_AT_ONCE}, not {wrong}")),
            "{error}"
        );
    }
    // Before the batches begin nothing is decided.
    let input = ZipInput::open(&path, &settings(Some(3)), &budget(None, None)).unwrap();
    assert_eq!(input.entries_at_once(), 1);
    drop(input);
    // The default with room for the readers, and what the analyst asks for.
    assert_eq!(
        read(&path, &settings(None), None).1,
        DEFAULT_ENTRIES_AT_ONCE
    );
    assert_eq!(read(&path, &settings(Some(3)), None).1, 3);
    // Never more than the entries that will be opened: one entry is read alone, and
    // so is an archive whose patterns select one entry.
    let single = scratch.write(
        "single.zip",
        &archive(&[("only.log".into(), b"one\ntwo\n".to_vec(), Pack::Deflated)]),
    );
    assert_eq!(read(&single, &settings(Some(4)), None).1, 1);
    let one_pattern = ZipInputSettings {
        entries: vec!["g/*".into()],
        ..settings(Some(4))
    };
    let (picked, counted) = read(&path, &one_pattern, None);
    assert_eq!(counted, 1);
    assert_eq!(picked.summary.read().count(), 1);
    let two_patterns = ZipInputSettings {
        entries: vec!["g/*".into(), "a/*.log".into()],
        ..settings(Some(MAX_ENTRIES_AT_ONCE))
    };
    assert_eq!(read(&path, &two_patterns, None).1, 3);
}
