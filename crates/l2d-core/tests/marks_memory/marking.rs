//! Marking measured: the ids a store spills, the save and the load stay within the
//! memory limit, and so does marking an archive by regular expression, positions or
//! phrase under a ladder of limits.

use super::*;

#[test]
fn store_id_spill_save_and_load_stay_within_the_memory_limit() {
    use l2d_core::MarkStore;
    use l2d_core::polars::prelude::DataFrame;
    struct Many;
    impl MarkStore for Many {
        fn store_name(&self) -> &str {
            "many"
        }
        fn content_sha256(&self, _: &mut MemoryBudget) -> Result<String, L2dError> {
            Ok("a".repeat(64))
        }
        fn phrase_ids(
            &self,
            _: &str,
            bytes: u64,
            budget: &mut MemoryBudget,
            each: &mut dyn FnMut(&str),
        ) -> Result<(), L2dError> {
            budget.require_whole(100_000 * bytes, "IDs")?;
            for index in (0..100_000).rev() {
                each(&format!("{index:064x}"));
            }
            Ok(())
        }
        fn text_batches(
            &self,
            _: u64,
            _: u64,
            _: &mut MemoryBudget,
            _: &mut dyn FnMut(&DataFrame) -> Result<u64, L2dError>,
        ) -> Result<(), L2dError> {
            unreachable!()
        }
    }
    let _serial = ONE_AT_A_TIME
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let root = std::env::temp_dir().join(format!("l2d-store-mark-memory-{}", std::process::id()));
    let paths = l2d_core::ProjectPaths::new(&root);
    for usable in [MIB / 2, MIB, 2 * MIB, 8 * MIB] {
        let mut budget = MemoryBudget::observe_with(
            &MemorySettings {
                memory_limit_bytes: Some(BASELINE + usable),
                ..MemorySettings::default()
            },
            || Ok(8 * GIB),
        )
        .unwrap();
        let (result, peak) = measure(|| {
            MarkSet::mark_store(
                "many",
                Label::Bad,
                MarkQuery::Phrase {
                    phrase: "match".into(),
                },
                &Many,
                &mut budget,
            )
        });
        assert!(peak <= usable, "mark at {usable}: {peak}");
        let set = result.unwrap();
        assert!(set.ids_spilled());
        budget.hold(256 * 1024); // the disk-ID object's fixed share, beside save/load
        let (saved, peak) = measure(|| set.save(&paths, &budget));
        assert!(
            peak + budget.held_bytes() <= usable,
            "save at {usable}: {peak}"
        );
        if let Err(error) = saved {
            assert!(matches!(error, L2dError::Refused { .. }));
            continue;
        }
        let (loaded, peak) = measure(|| MarkSet::load(&paths, "many", &budget));
        assert!(
            peak + budget.held_bytes() <= usable,
            "load at {usable}: {peak}"
        );
        if usable >= 2 * MIB {
            assert_eq!(loaded.unwrap().count(), 100_000);
        } else if let Err(error) = loaded {
            assert!(matches!(error, L2dError::Refused { .. }));
        }
        std::fs::remove_file(paths.mark_set_path("many")).unwrap();
    }
    std::fs::remove_dir_all(root).unwrap();
}

#[test]
fn marking_an_archive_stays_within_its_memory_limit() {
    let _guard = ONE_AT_A_TIME
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    let scratch = Scratch::new("shapes");
    let rows = 100_000u64;
    let archive = scratch.lines("medium-distinct.zip", rows, |index| {
        format!(
            "203.0.113.{} - - [11/Nov/2026:10:00:00 +0000] \"GET /shop/item/{index}/detail?session={} HTTP/1.1\" 200 5120",
            index % 250,
            index * 7919
        )
    });
    // Every line is marked: the positions grow with every batch.
    let every = MarkQuery::Regex {
        pattern: r"GET /shop/item/\d+/detail".into(),
    };
    // Every other line, by position: the positions asked for are held as well.
    let every_other = MarkQuery::Positions {
        positions: (1..=rows)
            .step_by(2)
            .map(|line| ArchivePosition { entry: 0, line }.pack())
            .collect(),
    };
    let phrase = MarkQuery::Phrase {
        phrase: "item/1".into(),
    };
    let phrase_marked = (0..rows)
        .filter(|index| format!("/shop/item/{index}/").contains("item/1"))
        .count() as u64;

    let ladder = [8, 12, 16, 24, 48].map(|mib| mib * MIB);
    for (shape, query, marked) in [
        ("regex, every line", &every, rows),
        ("positions, every other", &every_other, rows.div_ceil(2)),
        ("phrase, some lines", &phrase, phrase_marked),
    ] {
        for batch_rows in [None, Some(1_024)] {
            let outcomes: Vec<Outcome> = ladder
                .iter()
                .map(|&usable| mark_within(shape, &archive, query, usable, batch_rows, marked))
                .collect();
            assert_eq!(
                outcomes.last(),
                Some(&Outcome::Completed),
                "{shape}: the largest limit completes"
            );
        }
    }
}
