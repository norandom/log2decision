//! The Review round 2 archive tests for batch sizing across the reader's lag.
//! They compare copied bytes with the reservation made when each batch was sized.

use super::*;

// The original banner describes the two archive tests. It also preceded the later
// redaction refusal test in the old file; that test now lives in `fit_limits.rs`.
// ---------------------------------------------------------------------------------------
// Review round 2: the reader sizes batch j with what the fit told it after batch j - 2
// ---------------------------------------------------------------------------------------

/// The host of [`short_lines`]: a long directory name, so that each copy (its record,
/// a short text and the host as its group key) comes close to what a batch row is
/// charged by the reader (500 bytes and 6 times the text).
fn long_host() -> String {
    format!("host-{}", "h".repeat(190))
}

/// An archive of `rows` short distinct lines in one entry of [`long_host`].
fn short_lines(scratch: &Scratch, rows: u64) -> PathBuf {
    let path = scratch.dir.join("short.zip");
    let file = std::io::BufWriter::new(std::fs::File::create(&path).unwrap());
    let mut writer = zip::ZipWriter::new(file);
    writer
        .start_file(
            format!("gather/{}/logs/all.log", long_host()),
            zip::write::SimpleFileOptions::default(),
        )
        .unwrap();
    for index in 0..rows {
        writeln!(writer, "l{index:07}").unwrap();
    }
    writer.finish().unwrap().flush().unwrap();
    path
}

fn fit_archive(
    set: &MarkSet,
    path: &Path,
    usable: u64,
    batch_rows: Option<u64>,
) -> (Result<l2d_baseline::MarkFit, L2dError>, u64) {
    let memory = MemorySettings {
        memory_limit_bytes: Some(BASELINE + usable),
        max_batch_rows: batch_rows,
        ..MemorySettings::default()
    };
    let mut budget = MemoryBudget::observe_with(&memory, || Ok(64 * GIB)).unwrap();
    let zip = ZipInputSettings::default();
    let (result, growth) = measure(|| {
        fit_from_marks(
            set,
            None,
            RedactionInput::Archive {
                path,
                settings: &zip,
            },
            &settings(),
            &mut budget,
        )
    });
    assert_eq!(budget.held_bytes(), 0);
    (result, growth)
}

#[test]
fn the_copies_of_every_archive_batch_fit_the_room_kept_when_it_was_sized() {
    let _one = ONE_AT_A_TIME
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    // Batches cut by their size: the copies of two batches in a row must fit the room
    // the fit kept when the first of them was sized. The check in the fit enforces it;
    // this test guards the combined accounting (host key and the reader's one-batch
    // lag). On this data room for one batch alone is not caught, because the bound on
    // a batch's copies has slack (task 1.23 notes, review round 2).
    let scratch = Scratch::new("lag");
    let path = short_lines(&scratch, 120_000);
    let mut roomy =
        MemoryBudget::observe_with(&MemorySettings::default(), || Ok(64 * GIB)).unwrap();
    let (set, _) = MarkSet::mark_archive(
        "early",
        Label::Bad,
        MarkQuery::Phrase {
            phrase: "l00".into(),
        },
        &path,
        &ZipInputSettings::default(),
        &mut roomy,
    )
    .unwrap();
    assert_eq!(set.count(), 100_000);
    let mut ladder_outcomes = Vec::new();
    for usable in [24 * MIB, 32 * MIB, 48 * MIB, 64 * MIB, 96 * MIB, 128 * MIB] {
        let started = std::time::Instant::now();
        let (result, growth) = fit_archive(&set, &path, usable, None);
        let detail = match &result {
            Ok(fit) => format!(
                "Completed, {} batches: {:?}",
                fit.archive_batches.len(),
                fit.archive_batches
            ),
            Err(L2dError::Refused { reason }) => format!("Refused: {reason}"),
            Err(other) => panic!("{other:?}"),
        };
        eprintln!(
            "16.12 lag usable {:>3} MiB  heap growth {:>6.2} MiB = {:.2} x usable  {:.1?}  {detail}",
            usable / MIB,
            growth as f64 / MIB as f64,
            growth as f64 / usable as f64,
            started.elapsed()
        );
        assert!(growth <= usable, "{growth} > {usable}: {detail}");
        assert!(!detail.contains("was too small"), "{detail}");
        if let Ok(fit) = &result {
            for batch in &fit.archive_batches {
                assert!(batch.held_after <= batch.reserved, "{batch:?}");
            }
            let batches = &fit.archive_batches;
            let cut_by_size = batches[..batches.len() - 1]
                .iter()
                .any(|batch| batch.rows < 65_536);
            ladder_outcomes.push((usable, batches.len(), cut_by_size));
        }
    }
    // The largest rung completes; a rung completes after reading at least three batches
    // cut by their size (fewer rows than the largest batch of 65,536), where the lag
    // between sizing a batch and the figure reaching the reader matters.
    assert!(
        ladder_outcomes
            .iter()
            .any(|(usable, batches, _)| *usable == 128 * MIB && *batches >= 2),
        "{ladder_outcomes:?}"
    );
    assert!(
        ladder_outcomes
            .iter()
            .any(|(_, batches, cut_by_size)| *batches >= 3 && *cut_by_size),
        "{ladder_outcomes:?}"
    );
}

#[test]
fn an_archive_read_in_many_batches_reports_each_batch_within_its_room() {
    let _one = ONE_AT_A_TIME
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    let scratch = Scratch::new("batches");
    let path = scratch.archive();
    let mut roomy =
        MemoryBudget::observe_with(&MemorySettings::default(), || Ok(64 * GIB)).unwrap();
    let (set, _) = MarkSet::mark_archive(
        "flagged",
        Label::Bad,
        MarkQuery::Phrase {
            phrase: "&m=0&".into(),
        },
        &path,
        &ZipInputSettings::default(),
        &mut roomy,
    )
    .unwrap();
    let (result, growth) = fit_archive(&set, &path, 64 * MIB, Some(2_048));
    let fit = result.unwrap();
    eprintln!(
        "16.12 batches: heap growth {:.2} MiB; {:?}",
        growth as f64 / MIB as f64,
        fit.archive_batches
    );
    assert!(growth <= 64 * MIB);
    assert!(fit.archive_batches.len() >= 3, "{:?}", fit.archive_batches);
    assert_eq!(
        fit.archive_batches
            .iter()
            .map(|batch| batch.rows)
            .sum::<u64>(),
        LOGS
    );
    for (index, batch) in fit.archive_batches.iter().enumerate() {
        assert_eq!(batch.batch, index as u64 + 1);
        assert!(batch.held_after <= batch.reserved, "{batch:?}");
    }
    // Batches 1 and 2 were sized with the figure given before the first batch.
    assert_eq!(
        fit.archive_batches[0].reserved,
        fit.archive_batches[1].reserved
    );
}
