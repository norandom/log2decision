//! The regular expression measured: a large compiled pattern stays within what it is
//! counted as, one beyond the size limits is refused, and the query's share is counted
//! with the archive's directory before the pattern is compiled.

use super::*;

/// The compiled regular expression is counted as `REGEX_HELD_BYTES`: a pattern of
/// 2,000 alternatives, near the most the size limits let compile (3,000 of them did
/// not, on 2026-11-16), stays within it. One beyond the size limits is refused, with a
/// message of bounded length.
#[test]
fn a_large_regular_expression_stays_within_what_it_is_counted_as() {
    let _guard = ONE_AT_A_TIME
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    let scratch = Scratch::new("large-pattern");
    let rows = 2_000u64;
    let archive = scratch.lines("small.zip", rows, |index| {
        format!(
            "request {index} from host-{} with token t{} done",
            index % 13,
            index * 7919
        )
    });
    // Alternatives of which every tenth is in the archive.
    let words = |count: u64| -> Vec<String> {
        (0..count)
            .map(|index| format!("t{}", index * 7919 * if index % 10 == 0 { 1 } else { 3 }))
            .collect()
    };
    let marked_by = |words: &[String]| {
        (0..rows)
            .filter(|index| words.contains(&format!("t{}", index * 7919)))
            .count() as u64
    };

    let held = l2d_core::marks::REGEX_HELD_BYTES;
    let ladder = [held / 2, held + 4 * MIB, held + 8 * MIB];
    for count in [500u64, 2_000] {
        let words = words(count);
        let query = MarkQuery::Regex {
            pattern: format!("token (?:{}) done", words.join("|")),
        };
        let shape = format!("regex, {count} alternatives");
        let outcomes: Vec<Outcome> = ladder
            .iter()
            .map(|&usable| mark_within(&shape, &archive, &query, usable, None, marked_by(&words)))
            .collect();
        assert_eq!(outcomes[0], Outcome::Refused, "{shape}: counted first");
        assert_eq!(outcomes.last(), Some(&Outcome::Completed), "{shape}");
    }

    // Beyond the size limit of the compiled program: refused before anything is read.
    let pattern = format!(r"token (?:{})\b", words(5_000).join("|"));
    assert!(pattern.len() <= l2d_core::marks::MAX_PATTERN_BYTES);
    let mut budget = MemoryBudget::observe_with(
        &MemorySettings {
            memory_limit_bytes: Some(BASELINE + 64 * MIB),
            ..MemorySettings::default()
        },
        || Ok(64 * GIB),
    )
    .unwrap();
    let error = MarkSet::mark_archive(
        "too-large",
        Label::Bad,
        MarkQuery::Regex { pattern },
        &archive,
        &ZipInputSettings::default(),
        &mut budget,
    )
    .unwrap_err();
    let L2dError::InvalidInput { detail } = error else {
        panic!("expected InvalidInput, got {error:?}");
    };
    assert!(detail.contains("size limit"), "{detail}");
    assert!(detail.len() < 1_000, "{} bytes: {detail}", detail.len());
}

/// The query's share is counted with what the archive holds once its directory is read,
/// before the pattern is compiled (review of task 1.21, round 1): an archive of many
/// entries whose directory fits the limit, but not with the share of a regular
/// expression of 2,000 alternatives, is refused before that expression is built.
#[test]
fn the_query_and_the_directory_are_counted_before_the_pattern_is_compiled() {
    let _guard = ONE_AT_A_TIME
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    let scratch = Scratch::new("many-entries");
    let path = scratch.dir.join("many-entries.zip");
    {
        let file = std::io::BufWriter::new(std::fs::File::create(&path).unwrap());
        let mut writer = zip::ZipWriter::new(file);
        let options = zip::write::SimpleFileOptions::default()
            .compression_method(zip::CompressionMethod::Stored);
        for index in 0..40_000u32 {
            writer
                .start_file(
                    format!(
                        "logs/host-{:05}/a/rather/long/directory/name/that/makes/the/central/\
                         directory/large/file-{index}.log",
                        index % 97
                    ),
                    options,
                )
                .unwrap();
            writer.write_all(b"one line\n").unwrap();
        }
        writer.finish().unwrap().flush().unwrap();
    }
    let settings = ZipInputSettings::default();
    // What the archive holds once its directory is read.
    let held = {
        let budget =
            MemoryBudget::observe_with(&MemorySettings::default(), || Ok(64 * GIB)).unwrap();
        ZipInput::open(&path, &settings, &budget)
            .unwrap()
            .held_bytes()
    };
    let regex = l2d_core::marks::REGEX_HELD_BYTES;
    assert!(
        held > regex,
        "the directory alone is larger than the regex's share"
    );
    // The directory fits with room to spare, the regex's share beside it does not.
    let usable = held + 2 * MIB;
    let words: Vec<String> = (0..2_000u64)
        .map(|index| format!("t{}", index * 7919))
        .collect();
    let query = MarkQuery::Regex {
        pattern: format!("line (?:{})", words.join("|")),
    };
    let mut budget = MemoryBudget::observe_with(
        &MemorySettings {
            memory_limit_bytes: Some(BASELINE + usable),
            ..MemorySettings::default()
        },
        || Ok(64 * GIB),
    )
    .unwrap();
    let (result, growth) =
        measure(|| MarkSet::mark_archive("many", Label::Bad, query, &path, &settings, &mut budget));
    eprintln!(
        "16.12 query before compiling: directory held {:.1} MiB, usable {:.1} MiB, heap growth \
         {:.1} MiB, {result:?}",
        held as f64 / MIB as f64,
        usable as f64 / MIB as f64,
        growth as f64 / MIB as f64
    );
    let Err(L2dError::Refused { reason }) = result else {
        panic!("expected Refused, got {result:?}");
    };
    assert!(reason.contains("before it builds its query"), "{reason}");
    assert!(
        growth <= usable,
        "the heap grew by {growth} bytes under a limit that leaves {usable} bytes"
    );
}
