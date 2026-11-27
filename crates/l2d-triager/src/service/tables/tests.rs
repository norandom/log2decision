use super::*;

#[test]
fn both_placements_read_what_was_written_and_a_file_goes_with_its_table() {
    let root = tempfile::tempdir().unwrap();
    let dir = SetDir::create(root.path().join("set-1")).unwrap();
    let mut tables = [
        Table::in_memory(10_000, 0),
        Table::on_disk(&dir, "cells.bin", 10_000).unwrap(),
    ];
    for table in &mut tables {
        table.write(9_990, &[7u8; 10]).unwrap();
        table.write(0, &[1, 2, 3]).unwrap();
        let mut out = [9u8; 12];
        table.read(9_988, &mut out).unwrap();
        assert_eq!(out, [0, 0, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7]);
        table.read(1, &mut out[..3]).unwrap();
        assert_eq!(out[..3], [2, 3, 0]);
        assert!(table.read(9_995, &mut out).is_err());
        assert!(table.write(10_000, &[1]).is_err());
    }
    assert_eq!(tables[0].held_bytes(), 10_000);
    assert_eq!(tables[0].disk_bytes(), 0);
    assert!(tables[1].is_on_disk());
    assert_eq!(tables[1].held_bytes(), 0);
    assert_eq!(tables[1].disk_bytes(), 10_000);
    let path = dir.path().to_path_buf();
    drop(dir);
    assert!(path.join("cells.bin").exists());
    drop(tables);
    assert!(!path.exists(), "the directory goes with its last table");
}

#[test]
fn scores_start_as_no_number_in_memory_and_are_written_in_blocks_on_disk() {
    let root = tempfile::tempdir().unwrap();
    let dir = SetDir::create(root.path().join("set-1")).unwrap();
    let mut memory = Scores::in_memory(5);
    assert!(memory.get(4).unwrap().is_nan());
    memory.set(2, 0.5).unwrap();
    assert_eq!(memory.get(2).unwrap(), 0.5);
    assert_eq!(memory.held_bytes(), 20);
    let mut disk = Scores::on_disk(&dir, BLOCK_ROWS + 3).unwrap();
    let mut block = vec![0u8; Scores::BLOCK_BYTES];
    block[..4].copy_from_slice(&1.5f32.to_le_bytes());
    block[8..12].copy_from_slice(&f32::NAN.to_le_bytes());
    disk.write_block(BLOCK_ROWS, &block, 3).unwrap();
    assert_eq!(disk.read_block(BLOCK_ROWS, &mut block).unwrap(), 3);
    assert_eq!(score_in(&block, 0), 1.5);
    assert!(score_in(&block, 2).is_nan());
    assert_eq!(disk.get(BLOCK_ROWS).unwrap(), 1.5);
    assert_eq!(disk.disk_bytes(), (BLOCK_ROWS + 3) * 4);
}

/// A table of `len` bytes that differ from row to row.
fn patterned(len: usize) -> (Table, Vec<u8>) {
    let bytes: Vec<u8> = (0..len).map(|at| (at * 7 + at / 251) as u8).collect();
    (Table::from_bytes(bytes.clone()), bytes)
}

#[test]
fn a_moved_table_reads_the_same_bytes_from_disk_and_frees_its_memory_form() {
    let root = tempfile::tempdir().unwrap();
    let dir = SetDir::create(root.path().join("moved-1")).unwrap();
    let len = 3 * MOVE_CHUNK_BYTES + 12_345;
    let (table, bytes) = patterned(len);
    let capacity = table.held_bytes();
    let ((freed, path), heap) = crate::test_heap::measure(|| {
        let freed = table.move_to_disk(&dir, "states.bin").unwrap();
        (freed, dir.path().join("states.bin"))
    });
    assert_eq!(freed, capacity);
    // The move writes from the memory form: it allocates its path and the
    // handle of its file, not a copy.
    assert!(
        heap <= super::super::relocate::MOVE_FIXED_BYTES,
        "a move allocated {heap} bytes at its peak"
    );
    assert!(table.is_on_disk());
    assert_eq!(table.held_bytes(), 0);
    assert_eq!(table.disk_bytes(), len as u64);
    assert_eq!(std::fs::read(&path).unwrap(), bytes);
    let mut out = vec![0u8; 70_001];
    for at in [0, MOVE_CHUNK_BYTES - 5, len - out.len()] {
        table.read(at as u64, &mut out).unwrap();
        assert_eq!(out, bytes[at..at + out.len()]);
    }
    // A table on disk is not moved again.
    assert_eq!(table.move_to_disk(&dir, "again.bin").unwrap(), 0);
    assert!(!dir.path().join("again.bin").exists());
    let dir_path = dir.path().to_path_buf();
    drop(dir);
    drop(table);
    assert!(!path.exists() && !dir_path.exists());
}

#[test]
fn what_a_moved_table_keeps_in_memory_is_its_disk_form() {
    let root = tempfile::tempdir().unwrap();
    let dir = SetDir::create(root.path().join("moved-1")).unwrap();
    let (table, _) = patterned(200_000);
    let freed = table.held_bytes();
    let before = crate::test_heap::live();
    assert_eq!(table.move_to_disk(&dir, "scores.bin").unwrap(), freed);
    let kept = (crate::test_heap::live() + freed).saturating_sub(before);
    assert!(
        kept <= super::super::relocate::DISK_FORM_BYTES,
        "the disk form keeps {kept} bytes"
    );
}

#[test]
fn a_read_in_flight_keeps_the_memory_form_until_it_ends() {
    let root = tempfile::tempdir().unwrap();
    let dir = SetDir::create(root.path().join("moved-1")).unwrap();
    let (table, bytes) = patterned(300_000);
    let table = Arc::new(table);
    // A read that started before the move: it holds the memory form.
    let reading = table.backing();
    let mover = {
        let (table, dir) = (table.clone(), dir.clone());
        std::thread::spawn(move || table.move_to_disk(&dir, "occurrences.bin").unwrap())
    };
    let file = dir.path().join("occurrences.bin");
    let started = std::time::Instant::now();
    while std::fs::read(&file).map_or(true, |found| found != bytes) {
        assert!(started.elapsed() < std::time::Duration::from_secs(30));
        std::thread::yield_now();
    }
    std::thread::sleep(std::time::Duration::from_millis(50));
    // The file is written; the swap waits for the read, which still reads memory.
    assert!(
        !mover.is_finished(),
        "the move did not wait for a read in flight"
    );
    match &*reading {
        Backing::Memory(memory) => assert_eq!(memory[..], bytes[..]),
        Backing::Disk { .. } => panic!("the read in flight lost its memory form"),
    }
    drop(reading);
    assert_eq!(mover.join().unwrap(), bytes.len() as u64);
    assert!(table.is_on_disk());
    let mut out = vec![0u8; bytes.len()];
    table.read(0, &mut out).unwrap();
    assert_eq!(out, bytes);
}

#[test]
fn readers_read_one_table_while_it_moves() {
    use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
    let root = tempfile::tempdir().unwrap();
    let dir = SetDir::create(root.path().join("moved-1")).unwrap();
    let (table, bytes) = patterned(5 * MOVE_CHUNK_BYTES);
    let (table, bytes) = (Arc::new(table), Arc::new(bytes));
    let stop = Arc::new(AtomicBool::new(false));
    let seen = Arc::new([AtomicU64::new(0), AtomicU64::new(0)]);
    let readers: Vec<_> = (0..3)
        .map(|reader| {
            let (table, bytes, stop, seen) =
                (table.clone(), bytes.clone(), stop.clone(), seen.clone());
            std::thread::spawn(move || {
                let mut block = vec![0u8; 16_384 + reader];
                let mut at = 0usize;
                // Until the table was read from disk at least once.
                while !stop.load(Ordering::Relaxed) || seen[1].load(Ordering::Relaxed) == 0 {
                    let placement = table.is_on_disk() as usize;
                    let end = (at + block.len()).min(bytes.len());
                    table.read(at as u64, &mut block[..end - at]).unwrap();
                    assert_eq!(block[..end - at], bytes[at..end], "at {at}");
                    seen[placement].fetch_add(1, Ordering::Relaxed);
                    at = if end == bytes.len() { 0 } else { end };
                }
            })
        })
        .collect();
    while seen[0].load(Ordering::Relaxed) < 100 {
        std::thread::yield_now();
    }
    assert_eq!(
        table.move_to_disk(&dir, "states.bin").unwrap(),
        bytes.len() as u64
    );
    stop.store(true, Ordering::Relaxed);
    for reader in readers {
        reader.join().unwrap();
    }
    assert!(seen[0].load(Ordering::Relaxed) >= 100 && seen[1].load(Ordering::Relaxed) > 0);
}

#[test]
fn a_disk_without_room_is_refused_with_both_figures() {
    let root = tempfile::tempdir().unwrap();
    assert!(require_disk(root.path(), 4_096, Some(4_096), "a table").is_ok());
    match require_disk(root.path(), 4_097, Some(4_096), "the membership of a view") {
        Err(L2dError::Refused { reason }) => {
            assert!(
                reason.starts_with("the membership of a view needs "),
                "{reason}"
            );
            assert!(reason.contains("(4097 bytes) of disk space"), "{reason}");
            assert!(reason.contains("(4096 bytes) is free"), "{reason}");
        }
        other => panic!("{other:?}"),
    }
    assert!(require_disk(root.path(), 1, None, "a table").is_ok());
}
