//! Unit tests: the bound of the key file, a failed read of the archive file told from
//! damaged data, the table model of the deduplication set, and (on request) the
//! directory of the AIT archive.

use super::*;
use crate::zip_directory::{EntryKind, read_directory};
use std::io::{Cursor, Read};
use std::path::Path;

/// The key file's bound covers a set that fills the whole limit: one 16-byte key
/// per slot the limit can hold, and a full table never holds more texts than slots.
#[test]
fn the_key_file_bound_covers_a_set_that_fills_the_limit() {
    assert_eq!(most_key_file_bytes(0), 0);
    assert_eq!(most_key_file_bytes(21 * 1000), 16 * 1000);
    for limit in [1u64 << 20, 50_000_000, 2_000_000_000] {
        // The most texts a table within `limit` holds: seven eighths of its slots.
        let mut capacity = 1usize;
        while table_bytes(capacity * 2) <= limit {
            capacity *= 2;
        }
        let texts = (table_bytes(capacity) - 32) / SLOT_BYTES * 7 / 8;
        assert!(16 * texts <= most_key_file_bytes(limit), "{limit}");
    }
    assert_eq!(most_key_file_bytes(u64::MAX), u64::MAX / SLOT_BYTES * 16);
}

/// Gives out `good`, then fails as a disk would.
struct Failing {
    good: Cursor<Vec<u8>>,
}

impl Read for Failing {
    fn read(&mut self, out: &mut [u8]) -> std::io::Result<usize> {
        match self.good.read(out)? {
            0 => Err(std::io::Error::other("the device is not ready")),
            count => Ok(count),
        }
    }
}

fn stored(bytes: u64, crc32: u32) -> DirectoryEntry {
    DirectoryEntry {
        method: 0,
        flags: 0,
        crc32,
        compressed_size: bytes,
        size: bytes,
        header_at: 0,
        kind: EntryKind::File,
    }
}

/// Reads the lines of an entry to their end or to the first error.
fn read_out(lines: &mut EntryLines) -> (u64, Option<std::io::Error>) {
    let mut line = Vec::new();
    let mut count = 0;
    loop {
        match lines.next_line(&mut line, DEFAULT_MAX_RECORD_BYTES) {
            Ok(Some(_)) => count += 1,
            Ok(None) => return (count, None),
            Err(error) => return (count, Some(error)),
        }
    }
}

#[test]
fn a_failed_read_of_the_file_is_told_from_damaged_data() {
    let content = "a line of the entry\n".repeat(1_000);

    // The file fails after 15,000 of the 20,000 bytes of a stored entry.
    let failing = Failing {
        good: Cursor::new(content.as_bytes()[..15_000].to_vec()),
    };
    let (lines, failure) = entry_lines(failing, &stored(20_000, 0), Vec::new());
    let (read, error) = read_out(&mut lines.unwrap());
    assert_eq!(read, 750);
    assert!(error.is_some());
    assert_eq!(
        failure.borrow().as_deref(),
        Some("the device is not ready"),
        "the failure of the file is noted"
    );

    // The same under an inflater, in the first bytes: opening fails, and it is
    // the file's failure, not the entry's.
    let mut deflated = stored(20_000, 0);
    deflated.method = 8;
    let failing = Failing {
        good: Cursor::new(Vec::new()),
    };
    let (lines, failure) = entry_lines(failing, &deflated, Vec::new());
    assert!(matches!(lines, Err(EntrySkip::Damaged(_))));
    assert!(failure.borrow().is_some());

    // Data that ends early or fails its checksum is the entry's damage: nothing
    // is noted for the file.
    let whole = Cursor::new(content.clone().into_bytes());
    let (lines, failure) = entry_lines(whole, &stored(20_000, 0x1234_5678), Vec::new());
    let (read, error) = read_out(&mut lines.unwrap());
    assert_eq!(read, 1_000);
    assert!(error.unwrap().to_string().contains("checksum"));
    assert!(failure.borrow().is_none());

    let short = Cursor::new(content.as_bytes()[..15_000].to_vec());
    let (lines, failure) = entry_lines(short, &stored(20_000, 0), Vec::new());
    let (_, error) = read_out(&mut lines.unwrap());
    assert!(error.unwrap().to_string().contains("15000"));
    assert!(failure.borrow().is_none());
}

#[test]
fn the_table_model_follows_the_capacities_the_map_gives() {
    // The capacity the standard map gives for a request says how many slots it has;
    // the model must put a request and that capacity in the same table.
    for wanted in [
        1usize, 3, 4, 7, 8, 14, 15, 28, 29, 1_000, 65_536, 458_752, 458_753,
    ] {
        let mut map: HashMap<[u8; 16], u32> = HashMap::new();
        map.try_reserve(wanted).unwrap();
        let capacity = map.capacity();
        assert!(capacity >= wanted);
        assert_eq!(
            table_bytes(capacity),
            table_bytes(wanted),
            "{wanted} texts: the model gives the table the map allocates"
        );
    }
    assert_eq!(table_bytes(0), 0);
    assert_eq!(table_bytes(7_340_032), (1 << 23) * SLOT_BYTES + 32);
    assert_eq!(table_bytes(7_340_033), (1 << 24) * SLOT_BYTES + 32);
}

/// The figures `data/README.md` gives for the archive; on request.
#[test]
#[ignore = "on request: reads the directory of data/ait-lds-v2/russellmitchell.zip"]
fn the_directory_of_the_ait_archive_is_counted() {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("..")
        .join("data")
        .join("ait-lds-v2")
        .join("russellmitchell.zip");
    let mut file = File::open(&path).unwrap();
    let file_bytes = file.metadata().unwrap().len();
    let budget = MemoryBudget::observe(&crate::memory::MemorySettings::default()).unwrap();
    let (directory, names, _) = read_directory(&mut file, file_bytes, &path, 0, &budget).unwrap();
    let of = |kind: EntryKind| directory.iter().filter(move |entry| entry.kind == kind);
    let files = of(EntryKind::File).count();
    let non_empty = of(EntryKind::File).filter(|entry| entry.size > 0).count();
    let bytes: u64 = of(EntryKind::File).map(|entry| entry.size).sum();
    eprintln!(
        "{} directory entries: {} directories, {} links, {files} files of which {non_empty} \
         are not empty; {bytes} bytes unpacked; {} names",
        directory.len(),
        of(EntryKind::Directory).count(),
        of(EntryKind::Link).count(),
        names.len()
    );
}
