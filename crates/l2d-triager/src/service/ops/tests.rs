use super::super::membership::{ABSTAINED, State};
use super::super::tables::{BLOCK_ROWS, SetDir, TablePlacement};
use super::membership_file::membership_line;
use super::sink::place_on_disk;
use super::*;

/// The code and the score the test puts for a row; every fifth row is not put.
fn put_for(row: u64) -> Option<(u8, f32)> {
    (row % 5 != 4).then(|| ([0, 1, ABSTAINED][(row % 3) as usize], row as f32 / 8.0))
}

/// A selection that goes to disk: rows put in another order than their rows,
/// with rows that are never put, are sorted and placed within the share the
/// selection asks the budget for, and read as they were put.
#[test]
fn a_spooled_selection_is_placed_within_its_share_and_reads_as_it_was_put() {
    let root = tempfile::tempdir().unwrap();
    let dir = SetDir::create(root.path().join("set-1")).unwrap();
    let rows = 3 * BLOCK_ROWS + 77;
    // A megabyte of spooled rows in the least memory a sort takes: six runs.
    let sort_bytes = MIN_SORT_BYTES;
    let ((states, scores), peak) = crate::test_heap::measure(|| {
        let mut sink = Sink::spool(dir.clone(), rows, true, sort_bytes).unwrap();
        for at in 0..rows {
            let row = (at * 7_919 + 13) % rows;
            if let Some((code, score)) = put_for(row) {
                sink.put(row, code, score.to_bits()).unwrap();
            }
        }
        // A row put twice with one code is one row.
        let (code, score) = put_for(10).unwrap();
        sink.put(10, code, score.to_bits()).unwrap();
        assert_eq!(sink.code(10).unwrap(), None);
        sink.finish(&|_, _| panic!("no row was put with two codes"))
            .unwrap()
    });
    assert!(
        peak <= Sink::spool_share(sort_bytes),
        "the heap peaked at {peak} bytes, and the selection asks for {}",
        Sink::spool_share(sort_bytes)
    );
    let scores = scores.unwrap();
    assert!(states.is_on_disk());
    assert_eq!(states.held_bytes() + scores.held_bytes(), 0);
    for row in (0..rows)
        .step_by(97)
        .chain([0, 4, 10, BLOCK_ROWS - 1, BLOCK_ROWS, rows - 1])
    {
        match put_for(row) {
            Some((code, score)) => {
                assert_eq!(states.code(row).unwrap(), code, "row {row}");
                assert_eq!(scores.get(row).unwrap(), score, "row {row}");
            }
            None => {
                assert_eq!(states.code(row).unwrap(), State::Unknown as u8, "row {row}");
                assert!(scores.get(row).unwrap().is_nan(), "row {row}");
            }
        }
    }
    // Only the tables are left in the directory, and it goes with them.
    let mut left: Vec<String> = std::fs::read_dir(dir.path())
        .unwrap()
        .map(|file| file.unwrap().file_name().to_string_lossy().into_owned())
        .collect();
    left.sort();
    assert_eq!(left, ["scores.bin", "states.bin"]);
    let path = dir.path().to_path_buf();
    drop((dir, states, scores));
    assert!(!path.exists());
}

/// Tables that the budget does not admit beside what the operation holds go to
/// disk; tables it admits stay in memory unless the host placed them on disk.
#[test]
fn tables_go_to_disk_when_the_budget_does_not_admit_them() {
    const MIB: u64 = 1024 * 1024;
    let settings = l2d_core::MemorySettings {
        memory_limit_bytes: Some(l2d_core::memory::PROCESS_BASELINE_BYTES + MIB),
        ..l2d_core::MemorySettings::default()
    };
    let mut budget = MemoryBudget::observe_with(&settings, || Ok(64 << 30)).unwrap();
    let auto = TablePlacement::MemoryWhenAdmitted;
    assert!(!place_on_disk(auto, &budget, MIB));
    assert!(place_on_disk(auto, &budget, MIB + 1));
    assert!(place_on_disk(TablePlacement::Disk, &budget, 1));
    // What the operation holds already counts.
    budget.hold(MIB / 2);
    assert!(!place_on_disk(auto, &budget, MIB / 2));
    assert!(place_on_disk(auto, &budget, MIB / 2 + 1));
}

/// A selection that reads its source again empties its candidates and fills the
/// same list: the budget was asked for one list, and a second one beside it
/// would be 24 bytes a candidate outside the budget (review round 1 of task 1.3).
#[test]
fn candidates_are_emptied_and_used_again_without_a_second_list() {
    const MOST: u64 = 50_000;
    let mut best = Best::new(MOST);
    let fill = |best: &mut Best| {
        for row in 0..2 * MOST {
            best.offer(Kept {
                score: (row % 977) as f32,
                position: row,
                row,
            });
        }
    };
    fill(&mut best);
    assert_eq!(best.kept.len() as u64, MOST);
    let ((), peak) = crate::test_heap::measure(|| {
        best.clear();
        fill(&mut best);
    });
    assert_eq!(peak, 0, "emptying and filling again allocated {peak} bytes");
    assert_eq!(best.kept.len() as u64, MOST);
    // The best are kept: the highest score, the lowest position among equals.
    let worst = best.kept.peek().unwrap();
    assert!(worst.0.score >= 480.0, "{}", worst.0.score);
    // The least memory a spool is sorted in merges its runs, also for many rows.
    assert_eq!(Sink::least_sort_bytes(150_000), MIN_SORT_BYTES);
    for rows in [2_200_000u64, 100_000_000, 2_000_000_000] {
        let memory = Sink::least_sort_bytes(rows);
        let room = memory - IO_BYTES - 4096;
        let runs = (rows * 20).div_ceil(room);
        assert!(
            room / runs >= 2 * 256,
            "{rows} rows: {runs} runs in {room} bytes"
        );
    }
}

#[test]
fn a_row_spooled_with_two_codes_is_refused_and_leaves_no_file() {
    let root = tempfile::tempdir().unwrap();
    let dir = SetDir::create(root.path().join("set-1")).unwrap();
    let path = dir.path().to_path_buf();
    let mut sink = Sink::spool(dir, 100, false, MIN_SORT_BYTES).unwrap();
    sink.put(7, State::In as u8, 3).unwrap();
    sink.put(2, State::Out as u8, 5).unwrap();
    sink.put(7, State::Out as u8, 9).unwrap();
    let refused = sink.finish(&|first, second| L2dError::Refused {
        reason: format!("lines {} and {}", first.min(second), first.max(second)),
    });
    match refused {
        Err(L2dError::Refused { reason }) => assert_eq!(reason, "lines 3 and 9"),
        Err(other) => panic!("{other:?}"),
        Ok(_) => panic!("two codes for one row were accepted"),
    }
    assert!(!path.exists(), "the spool and its directory are removed");
    // A sink that is let go before it is finished leaves nothing either.
    let dir = SetDir::create(root.path().join("set-2")).unwrap();
    let path = dir.path().to_path_buf();
    let mut sink = Sink::spool(dir, 100, true, MIN_SORT_BYTES).unwrap();
    sink.put(1, State::In as u8, 0).unwrap();
    drop(sink);
    assert!(!path.exists());
}

#[test]
fn a_membership_file_is_read_line_by_line_and_refused_where_it_is_none() {
    let root = tempfile::tempdir().unwrap();
    let path = root.path().join("membership.jsonl");
    let read = |content: &[u8]| {
        std::fs::write(&path, content).unwrap();
        let mut lines = Vec::new();
        let hashed = read_membership(&path, "c", &mut |line, position, code| {
            lines.push((line, position, code));
            Ok(())
        });
        hashed.map(|hashed| (lines, hashed))
    };
    let content = b"{\"id\":\"r-0000000000000007\",\"state\":\"in\"}\r\n\
                    { \"state\": \"abstain\", \"id\": \"r-00000100000000ff\" }\n\
                    {\"id\":\"r-0000000000000009\",\"state\":\"out\"}";
    let (lines, hashed) = read(content).unwrap();
    assert_eq!(
        lines,
        [
            (1, 7, State::In as u8),
            (2, (1 << 40) | 0xff, ABSTAINED),
            (3, 9, State::Out as u8)
        ]
    );
    assert_eq!(hashed, hash_membership(&path, "c").unwrap());
    assert_eq!(hashed.1, content.len() as u64);
    assert_eq!(read(b"").unwrap().0, []);
    // The longest line that is taken, and one byte more.
    let padded = |pad: usize| {
        let mut line = format!(
            "{{\"id\":\"r-0000000000000007\",\"state\":\"in\"{}}}",
            " ".repeat(pad)
        );
        line.push('\n');
        line
    };
    let longest = padded(MAX_MEMBERSHIP_LINE - padded(0).len() + 1);
    assert_eq!(longest.len(), MAX_MEMBERSHIP_LINE + 1);
    assert_eq!(
        read(longest.as_bytes()).unwrap().0,
        [(1, 7, State::In as u8)]
    );
    let too_long = padded(MAX_MEMBERSHIP_LINE - padded(0).len() + 2);
    let good = "{\"id\":\"r-0000000000000007\",\"state\":\"in\"}\n";
    let refused: Vec<(Vec<u8>, &str)> = vec![
        (format!("{good}\n").into_bytes(), "line 2"),
        // The tab-separated form of task 1.3 is no longer read.
        (b"r-0000000000000007\tin\n".to_vec(), "JSON lines"),
        (
            b"{\"id\":\"r-0000000000000007\",\"state\":\"IN\"}\n".to_vec(),
            "line 1",
        ),
        (b"{\"id\":\"r-7\",\"state\":\"in\"}\n".to_vec(), "line 1"),
        (b"{\"id\":\"r-0000000000000007\"}\n".to_vec(), "line 1"),
        (
            b"{\"id\":\"r-0000000000000007\",\"state\":\"in\",\"why\":1}\n".to_vec(),
            "line 1",
        ),
        (
            b"{\"id\":\"r-0000000000000007\",\"state\":\"in\",\"state\":\"out\"}\n".to_vec(),
            "line 1",
        ),
        (b"[\"r-0000000000000007\",\"in\"]\n".to_vec(), "line 1"),
        (
            b"{\"id\":\"r-000000000000000\\u0037\",\"state\":\"in\"}\n".to_vec(),
            "line 1",
        ),
        (format!("{good}{too_long}").into_bytes(), "line 2"),
        (
            b"{\"id\":\"r-0000000000000007\",\"state\":\"\xff\"}\n".to_vec(),
            "line 1",
        ),
    ];
    for (content, needle) in refused {
        match read(&content) {
            Err(L2dError::Refused { reason }) => {
                assert!(reason.contains(needle), "{reason}");
                assert!(reason.contains("`c`"), "{reason}");
            }
            other => panic!("{}: {other:?}", String::from_utf8_lossy(&content)),
        }
    }
}

/// Reading a membership line allocates nothing: the line buffer is the reader's,
/// and the fields are borrowed from it.
#[test]
fn a_membership_line_is_parsed_without_an_allocation() {
    let line = b"{\"id\":\"r-00000100000000ff\",\"state\":\"abstain\"}";
    let (parsed, peak) = crate::test_heap::measure(|| membership_line(line));
    assert_eq!(parsed, Some(((1 << 40) | 0xff, ABSTAINED)));
    assert_eq!(peak, 0, "parsing a line allocated {peak} bytes");
}
