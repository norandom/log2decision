use super::super::IndexPlacement;
use l2d_core::MemorySettings;
use l2d_core::memory::PROCESS_BASELINE_BYTES;
use std::fs;

use super::*;

fn budget(usable: u64) -> MemoryBudget {
    let settings = MemorySettings {
        memory_limit_bytes: Some(PROCESS_BASELINE_BYTES + usable),
        ..MemorySettings::default()
    };
    MemoryBudget::observe_with(&settings, || Ok(64 << 30)).unwrap()
}

fn identity(position: u64) -> [u8; ID_BYTES] {
    let mut id = [0u8; ID_BYTES];
    id[..8].copy_from_slice(&mix(position).to_le_bytes());
    id
}

/// Rows handed out in another order than their positions are ordered by position,
/// in memory and on disk, also when they are far more than one run of the sort.
#[test]
fn rows_are_in_the_order_of_their_positions_however_they_were_handed_out() {
    const ROWS: u64 = 30_000;
    for (placement, usable) in [
        (IndexPlacement::MemoryWhenAdmitted, 64 << 20),
        (IndexPlacement::Disk, 64 << 20),
        // 600 KiB: the sort gets what is left beside its buffers, and merges runs.
        (IndexPlacement::MemoryWhenAdmitted, 600 << 10),
    ] {
        let dir = tempfile::tempdir().unwrap();
        let work = Work::create(&dir.path().join("work"), None).unwrap();
        let mut spool = Spool::create(work).unwrap();
        for at in 0..ROWS {
            // A fixed permutation of the positions 10, 20, 30, ...
            let position = ((at * 7_919 + 13) % ROWS + 1) * 10;
            spool.push(position, &identity(position)).unwrap();
            spool.count((position % 7 + 1) as u32).unwrap();
        }
        let budget = budget(usable);
        // Ordering and placing the rows allocates no more than the budget has
        // left: 30,000 rows are 1.3 MB, and the tightest budget leaves 600 KiB.
        let (index, peak) = crate::test_heap::measure(|| spool.finish(placement, &budget).unwrap());
        assert!(
            peak <= usable,
            "{placement:?}: the heap peaked at {peak} bytes with {usable} left"
        );
        assert!(index.sorted());
        assert_eq!(index.rows(), ROWS);
        assert_eq!(
            index.on_disk(),
            usable < (1 << 20) || placement == IndexPlacement::Disk
        );
        for row in [0, 1, 4_095, 4_096, ROWS / 2, ROWS - 1] {
            let entry = index.entry(row).unwrap();
            assert_eq!(entry.position, (row + 1) * 10, "{placement:?} {usable}");
            assert_eq!(entry.id, identity(entry.position));
            assert_eq!(u64::from(entry.count), entry.position % 7 + 1);
            assert_eq!(index.find_position(entry.position).unwrap(), Some(row));
            assert_eq!(index.find_id(&entry.id).unwrap(), Some(row));
        }
        let mut counts = [0u8; 12];
        let mut keys = [0u8; 120];
        index
            .read_rows(ROWS - 3, Some(&mut keys), &mut counts)
            .unwrap();
        assert_eq!(keys[..8], ((ROWS - 2) * 10).to_le_bytes());
        assert!(index.read_rows(ROWS - 2, None, &mut counts).is_err());
        // Only the relation's own files are left beside it.
        let left: Vec<String> = fs::read_dir(dir.path().join("work"))
            .unwrap()
            .map(|file| file.unwrap().file_name().to_string_lossy().into_owned())
            .collect();
        assert!(
            left.iter()
                .all(|name| [KEYS, COUNTS, BY_POSITION, BY_ID].contains(&name.as_str())),
            "{left:?}"
        );
        drop(index);
        assert!(!dir.path().join("work").exists());
    }
}

/// The digest of the relation does not depend on the order of the hand-out.
#[test]
fn the_digest_is_the_same_for_every_order_of_the_hand_out() {
    let digest = |reversed: bool| {
        let dir = tempfile::tempdir().unwrap();
        let work = Work::create(&dir.path().join("work"), None).unwrap();
        let mut spool = Spool::create(work).unwrap();
        for at in 0..500u64 {
            let position = if reversed { 500 - at } else { at + 1 };
            spool.push(position, &identity(position)).unwrap();
            spool.count(3).unwrap();
        }
        let index = spool
            .finish(IndexPlacement::MemoryWhenAdmitted, &budget(64 << 20))
            .unwrap();
        index.digest().to_string()
    };
    assert_eq!(digest(false), digest(true));
}
