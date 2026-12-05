//! The ladder of memory limits: scopes and joins stay within the limit and the admitted
//! estimate.

use super::*;

#[test]
fn scopes_and_joins_stay_within_the_memory_limit_and_the_admitted_estimate() {
    let _serial = ONE_AT_A_TIME
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let dir = tempfile::tempdir().unwrap();

    // An archive: 140,000 distinct lines, and 20,000 of them again in a second entry.
    // Its relation takes more memory than the archive read needs at the least, so a
    // limit exists that reads the archive and leaves the relation on disk.
    let line = |index: u64| {
        format!(
            "203.0.113.{} GET /shop/item/{index}/detail?session={} HTTP/1.1 200\n",
            index % 250,
            index * 7919
        )
    };
    let archive = dir.path().join("logs.zip");
    {
        let mut writer = zip::ZipWriter::new(std::fs::File::create(&archive).unwrap());
        let options = zip::write::SimpleFileOptions::default();
        writer.start_file("first.log", options).unwrap();
        for index in 0..140_000 {
            writer.write_all(line(index).as_bytes()).unwrap();
        }
        writer.start_file("second.log", options).unwrap();
        for index in 0..20_000 {
            writer.write_all(line(index * 5).as_bytes()).unwrap();
        }
        writer.finish().unwrap();
    }
    let zip = ZipInputSettings::default();
    // What the process sets up once and keeps (the data layer's thread pool, the
    // lease records) is no part of a scope: one open before the measurements.
    {
        let mut budget =
            MemoryBudget::observe_with(&MemorySettings::default(), || Ok(64 * GIB)).unwrap();
        let warm = ScopeSettings::new(dir.path().join("warm"));
        Scope::open_archive(&archive, &zip, &warm, &mut budget).unwrap();
    }
    let outcomes = ladder(
        "archive",
        dir.path(),
        &[2, 10, 12, 16, 64].map(|mib| mib * MIB),
        |run| {
            measured(
                run,
                |settings, budget| {
                    Scope::open_archive(&archive, &zip, settings, budget)
                        .map(|(scope, summary)| (scope, Kept::Archive(summary)))
                },
                (1..=140_000u64)
                    .step_by(3)
                    .map(|line| NativeKey::Position(ArchivePosition { entry: 0, line }.pack())),
            )
        },
    );
    let completed = |on_disk: bool, index: IndexPlacement| {
        outcomes.iter().any(|(placed, _, outcome)| {
            *placed == index && outcome.sizes() == Some((140_000, 160_000, on_disk))
        })
    };
    assert!(
        completed(false, IndexPlacement::MemoryWhenAdmitted),
        "a wide limit keeps the index in memory"
    );
    assert!(
        completed(true, IndexPlacement::MemoryWhenAdmitted),
        "a tight limit that still reads the archive leaves the index on disk"
    );
    assert!(completed(true, IndexPlacement::Disk));

    // A store of 30,000 logs.
    let rows = 30_000u64;
    let text = |index: u64| line(index).trim_end().to_string();
    let records: Vec<LogRecord> = (0..rows)
        .map(|index| LogRecord {
            text: text(index),
            label: Label::Unknown,
            group: None,
            first_position: index + 1,
            occurrences: 1 + (index % 3) as u32,
        })
        .collect();
    let logs = LogsFrame::from_records(&records).unwrap();
    drop(records);
    let vectors: Vec<f32> = (0..rows).flat_map(|_| [1.0, 0.0, 0.0, 0.0]).collect();
    let flags = vec![LogFlags::default(); rows as usize];
    let frame = rows_frame(&logs, "synthetic", &vectors, 4, &flags).unwrap();
    let identity = EncoderIdentity {
        name: "bytecnn".to_string(),
        revision: "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef".to_string(),
        dimension: 4,
    };
    let origin = VectorOrigin::without_release(&identity);
    let paths = ProjectPaths::new(dir.path().join("project"));
    {
        let mut store = Store::create(&paths, "s", origin).unwrap();
        let mut budget =
            MemoryBudget::observe_with(&MemorySettings::default(), || Ok(64 * GIB)).unwrap();
        store.add_with(&frame, origin, &mut budget).unwrap();
    }
    drop((frame, logs, vectors, flags));
    let store = Store::open(&paths, "s").unwrap();
    let ids: Vec<String> = (0..rows)
        .step_by(3)
        .map(|index| log_id("synthetic", &text(index)))
        .collect();
    let outcomes = ladder(
        "store",
        dir.path(),
        &[2, 8, 16, 24, 32, 64].map(|mib| mib * MIB),
        |run| {
            measured(
                run,
                |settings, budget| {
                    Scope::open_store(&store, settings, budget).map(|scope| (scope, Kept::Nothing))
                },
                ids.iter().map(|id| NativeKey::StoreId(id)),
            )
        },
    );
    let expected_occurrences: u64 = (0..rows).map(|index| 1 + index % 3).sum();
    assert!(outcomes.iter().any(|(index, _, outcome)| {
        *index == IndexPlacement::Disk
            && outcome.sizes() == Some((30_000, expected_occurrences, true))
    }));
    assert!(outcomes.iter().any(|(index, _, outcome)| {
        *index == IndexPlacement::MemoryWhenAdmitted
            && outcome.sizes() == Some((30_000, expected_occurrences, false))
    }));

    // A plain file of 30,000 lines: its deduplicated rows are in memory as a whole
    // while the relation is written, as in every plain-file read.
    let plain = dir.path().join("plain.log");
    std::fs::write(&plain, (0..rows).map(line).collect::<String>()).unwrap();
    let outcomes = ladder(
        "file",
        dir.path(),
        &[2, 32, 64].map(|mib| mib * MIB),
        |run| {
            measured(
                run,
                |settings, budget| {
                    Scope::open_file(&plain, &LinesAdapter, settings, budget)
                        .map(|(scope, summary)| (scope, Kept::Input(summary)))
                },
                (1..=rows).step_by(3).map(NativeKey::Position),
            )
        },
    );
    for on_disk in [false, true] {
        assert!(
            outcomes
                .iter()
                .any(|(_, _, outcome)| outcome.sizes() == Some((rows, rows, on_disk)))
        );
    }
}
