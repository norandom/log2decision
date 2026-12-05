//! A summary with many skipped records is charged while the index is placed, for an
//! archive and for a plain file.

use super::*;

/// Review round 1 of task 1.1: a summary with many skipped records is alive while the
/// index is placed, so it has to be charged then. Each limit is chosen so that the
/// index alone fits what the limit leaves, and the index with the summary does not.
#[test]
fn an_archive_summary_with_many_skipped_records_is_charged_while_the_index_is_placed() {
    let _serial = ONE_AT_A_TIME
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let dir = tempfile::tempdir().unwrap();
    warm_up(dir.path());
    let archived = 500_000u64;
    let run = |shape: &'static str, usable: u64, work: &str| Run {
        shape,
        usable: usable * MIB,
        batch_rows: None,
        index: IndexPlacement::MemoryWhenAdmitted,
        // The reader counts its set of distinct texts against the limit as well; on
        // disk it leaves the room in which the index is placed.
        dedup_set_texts: Some(1_000),
        work: dir.path().join(work),
    };

    // An archive: 500,000 distinct lines and 200,000 blank lines, each a skipped
    // record of the summary.
    let archive = dir.path().join("blank.zip");
    {
        let mut writer = zip::ZipWriter::new(std::fs::File::create(&archive).unwrap());
        writer
            .start_file("only.log", zip::write::SimpleFileOptions::default())
            .unwrap();
        for index in 0..archived {
            writeln!(writer, "request {index} served").unwrap();
        }
        writer.write_all("\n".repeat(200_000).as_bytes()).unwrap();
        writer.finish().unwrap();
    }
    let zip = ZipInputSettings::default();
    let open_archive = |usable: u64, work: &str| {
        measured(
            &run("blank zip", usable, work),
            |settings, budget| {
                let (scope, summary) = Scope::open_archive(&archive, &zip, settings, budget)?;
                assert_eq!(summary.input.skipped.len(), 200_000);
                Ok((scope, Kept::Archive(summary)))
            },
            (1..=archived)
                .step_by(7)
                .map(|line| NativeKey::Position(ArchivePosition { entry: 0, line }.pack())),
        )
    };
    let tight = open_archive(ARCHIVE_TIGHT_MIB, "zip-tight");
    let wide = open_archive(ARCHIVE_WIDE_MIB, "zip-wide");
    assert_eq!(tight.sizes(), Some((archived, archived, true)));
    assert_eq!(wide.sizes(), Some((archived, archived, false)));
    assert_eq!(tight.join(), wide.join());
}

/// As the archive above, for a plain file.
///
/// The line adapter counts a skipped record far above what it takes in memory: the
/// same shape through `LinesAdapter` (300,000 short lines and 1,000,000 blank ones) is
/// refused by the adapter itself at 64 and at 128 MiB, long before the summary and the
/// index could meet. So that the scope's own charge is what is measured, the rows and
/// the summary of such a read are handed out by an adapter that charges nothing; the
/// summary is copied inside the measurement, the rows share their buffers.
#[test]
fn a_file_summary_with_many_skipped_records_is_charged_while_the_index_is_placed() {
    struct Handed {
        logs: LogsFrame,
        summary: InputSummary,
    }
    impl InputAdapter for Handed {
        fn read_from(
            &self,
            _: Source,
            budget: &mut MemoryBudget,
        ) -> Result<(LogsFrame, InputSummary, BatchPlan), L2dError> {
            let plan = budget.plan(self.logs.len() as u64, 64)?;
            Ok((self.logs.clone(), self.summary.clone(), plan))
        }
    }

    let _serial = ONE_AT_A_TIME
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let dir = tempfile::tempdir().unwrap();
    warm_up(dir.path());
    let (originals, skipped) = (300_000u64, 500_000u64);
    let run = |shape: &'static str, usable: u64, work: &str| Run {
        shape,
        usable: usable * MIB,
        batch_rows: None,
        index: IndexPlacement::MemoryWhenAdmitted,
        dedup_set_texts: None,
        work: dir.path().join(work),
    };
    let plain = dir.path().join("blank.log");
    std::fs::write(&plain, "the rows are handed out\n").unwrap();
    let records: Vec<LogRecord> = (0..originals)
        .map(|index| LogRecord {
            text: format!("r{index}"),
            label: Label::Unknown,
            group: None,
            first_position: index + 1,
            occurrences: 1,
        })
        .collect();
    let handed = Handed {
        logs: LogsFrame::from_records(&records).unwrap(),
        summary: InputSummary {
            source_path: plain.clone(),
            records: originals + skipped,
            distinct_texts: originals,
            content_sha256: "a".repeat(64),
            skipped: (0..skipped)
                .map(|index| SkippedRecord {
                    position: originals + index + 1,
                    reason: "empty line".into(),
                })
                .collect(),
            label_conflicts: 0,
        },
    };
    drop(records);
    let open_file = |usable: u64, work: &str| {
        measured(
            &run("blank file", usable, work),
            |settings, budget| {
                let (scope, summary) = Scope::open_file(&plain, &handed, settings, budget)?;
                assert_eq!(summary.skipped.len() as u64, skipped);
                Ok((scope, Kept::Input(summary)))
            },
            (1..=originals).step_by(7).map(NativeKey::Position),
        )
    };
    let tight = open_file(FILE_TIGHT_MIB, "file-tight");
    let wide = open_file(FILE_WIDE_MIB, "file-wide");
    assert_eq!(tight.sizes(), Some((originals, originals, true)));
    assert_eq!(wide.sizes(), Some((originals, originals, false)));
    assert_eq!(tight.join(), wide.join());
}

/// The limits of the shapes with many skipped records, in MiB beside the baseline. At
/// the tight one the index (39 MiB for 500,000 originals, 30 MiB for 300,000) fits
/// beside the fixed share and does not fit beside the summary as well; at the wide
/// one both fit.
const ARCHIVE_TIGHT_MIB: u64 = 44;
const ARCHIVE_WIDE_MIB: u64 = 64;
const FILE_TIGHT_MIB: u64 = 40;
const FILE_WIDE_MIB: u64 = 96;
