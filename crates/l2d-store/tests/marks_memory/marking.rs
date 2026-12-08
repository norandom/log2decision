//! Marking a store measured: by a regular expression and by a phrase, under a ladder of
//! memory limits and two batch sizes, the Rust and SQLite heaps together stay within
//! the limit, the smallest limit is refused and the largest completes, tight limits
//! spill the ids, and every limit gives the same ids.

use super::*;

#[test]
fn marking_a_store_stays_within_its_memory_limit() {
    let _guard = ONE_AT_A_TIME
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    let scratch = Scratch {
        root: std::env::temp_dir().join(format!("l2d-store-marks-memory-{}", std::process::id())),
    };
    let _ = std::fs::remove_dir_all(&scratch.root);
    let rows = 70_000u64;
    let records: Vec<LogRecord> = (0..rows)
        .map(|index| LogRecord {
            text: format!(
                "203.0.113.{} GET /shop/item/{index}/detail?session={} HTTP/1.1 200",
                index % 250,
                index * 7919
            ),
            label: Label::Unknown,
            group: None,
            first_position: index + 1,
            occurrences: 1,
        })
        .collect();
    let logs = LogsFrame::from_records(&records).unwrap();
    drop(records);
    let vectors: Vec<f32> = (0..rows).flat_map(|_| [1.0, 0.0, 0.0, 0.0]).collect();
    let flags = vec![LogFlags::default(); rows as usize];
    let frame = rows_frame(&logs, "synthetic", &vectors, DIM, &flags).unwrap();
    let identity = identity();
    let origin = VectorOrigin::without_release(&identity);
    let paths = ProjectPaths::new(&scratch.root);
    {
        let mut store = Store::create(&paths, "s", origin).unwrap();
        let mut budget =
            MemoryBudget::observe_with(&MemorySettings::default(), || Ok(64 * GIB)).unwrap();
        store.add_with(&frame, origin, &mut budget).unwrap();
    }
    drop((frame, logs, vectors, flags));
    let store = Store::open(&paths, "s").unwrap();

    let every = MarkQuery::Regex {
        pattern: r"GET /shop/item/\d+/detail".into(),
    };
    let phrase = MarkQuery::Phrase {
        phrase: "item/1".into(),
    };
    let phrase_marked = (0..rows)
        .filter(|index| format!("/shop/item/{index}/").contains("item/1"))
        .count() as u64;
    // The smaller budgets refuse before SQLite starts; successful tight budgets
    // spill the IDs, and larger ones retain them. Both must give the same IDs.
    let ladder = [16, 24, 25, 26, 28, 32, 48].map(|mib| mib * MIB);
    for (shape, query, marked) in [
        ("regex, every log", &every, rows),
        ("phrase, some logs", &phrase, phrase_marked),
    ] {
        for batch_rows in [None, Some(1_024)] {
            let outcomes: Vec<Outcome> = ladder
                .iter()
                .map(|&usable| mark_within(shape, &store, query, usable, batch_rows, marked))
                .collect();
            assert_eq!(
                outcomes[0],
                Outcome::Refused,
                "{shape}: the smallest is refused"
            );
            assert_eq!(
                outcomes.last(),
                Some(&Outcome::Completed),
                "{shape}: the largest completes"
            );
        }
    }
    assert!(
        SPILLED.load(Ordering::Relaxed) > 0,
        "tight successful marks must spill instead of refusing growing IDs"
    );
    assert_eq!(ID_HASHES.lock().unwrap().len(), 2);
}
