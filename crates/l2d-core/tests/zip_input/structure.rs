//! The structure of the archive: zip64 archives, zip64 fields of the directory and more
//! than 65,535 entries, and hostile archives: entry names that are only names, files
//! that are no archive or whose directory is damaged, and a missing archive.

use super::*;

// --- Zip64 ---------------------------------------------------------------------------------

#[test]
fn a_zip64_archive_is_read() {
    let scratch = Scratch::new("zip64");
    let content = "a zip64 line\nanother\n".repeat(50);
    let bytes = crate_zip(&[
        ("small.log", b"first\n", Pack::Stored),
        ("large.log", content.as_bytes(), Pack::Large),
        ("after.log", b"last\n", Pack::Large),
    ]);
    // The entry carries the zip64 extra field.
    assert!(
        bytes
            .windows(4)
            .any(|window| window == [0x01, 0x00, 0x10, 0x00]
                || window == [0x01, 0x00, 0x1c, 0x00]
                || window == [0x01, 0x00, 0x18, 0x00])
    );
    let got = read(
        &scratch.write("zip64.zip", &bytes),
        &ZipInputSettings::default(),
    );
    assert_eq!(got.texts(), ["first", "a zip64 line", "another", "last"]);
    assert_eq!(got.entry("large.log").records, 100);
    assert!(
        got.summary
            .entries
            .iter()
            .all(|entry| entry.skipped.is_none())
    );
}

#[test]
fn sizes_and_offsets_in_zip64_fields_of_the_directory_are_read() {
    let scratch = Scratch::new("zip64-fields");
    let content = "a line behind zip64 fields\nand another\n".repeat(30);
    let mut stored = RawEntry::stored("stored.log", b"first\n");
    stored.zip64 = true;
    let mut deflated = RawEntry::deflated("deflated.log", content.as_bytes());
    deflated.zip64 = true;
    let raw = raw_zip(&[stored, deflated, RawEntry::stored("plain.log", b"last\n")]);
    // The `zip` crate reads the same archive.
    let mut reference = zip::ZipArchive::new(std::io::Cursor::new(raw.bytes.clone())).unwrap();
    assert_eq!(reference.by_index(1).unwrap().size(), content.len() as u64);
    let got = read(
        &scratch.write("fields.zip", &raw.bytes),
        &ZipInputSettings::default(),
    );
    assert_eq!(
        got.texts(),
        ["first", "a line behind zip64 fields", "and another", "last"]
    );
    assert_eq!(got.entry("deflated.log").records, 60);
    assert!(
        got.summary
            .entries
            .iter()
            .all(|entry| entry.skipped.is_none())
    );

    // A directory entry that announces zip64 fields and has none.
    let mut broken = raw.bytes.clone();
    put_u16(
        &mut broken,
        raw.central_at[0] + 46 + "stored.log".len(),
        0x7777,
    );
    assert!(matches!(
        open_error(
            &scratch.write("no-fields.zip", &broken),
            &ZipInputSettings::default()
        ),
        L2dError::InvalidInput { .. }
    ));
}

/// An archive of `count` stored entries `e<index>.log`, each one line.
fn many_entries(count: u32) -> Vec<u8> {
    let mut writer = zip::ZipWriter::new(std::io::Cursor::new(Vec::new()));
    let options =
        zip::write::SimpleFileOptions::default().compression_method(zip::CompressionMethod::Stored);
    for index in 0..count {
        writer.start_file(format!("e{index}.log"), options).unwrap();
        writer
            .write_all(format!("line of entry {}\n", index % 1_000).as_bytes())
            .unwrap();
    }
    writer.finish().unwrap().into_inner()
}

#[test]
fn an_archive_of_more_than_65535_entries_is_read() {
    let scratch = Scratch::new("many");
    let bytes = many_entries(66_000);
    // More entries than the classic end record can count: the zip64 end record is there.
    assert!(bytes.windows(4).any(|window| window == b"PK\x06\x06"));
    let archive = scratch.write("many.zip", &bytes);
    let got = read(&archive, &ZipInputSettings::default());
    assert_eq!(got.summary.entries.len(), 66_000);
    assert_eq!(got.summary.input.records, 66_000);
    assert_eq!(got.summary.input.distinct_texts, 1_000);
    assert_eq!(got.rows[999].occurrences, 66);
    assert_eq!(
        got.summary.locate(got.rows[999].first_position),
        Some(("e999.log", 1))
    );
    assert!(got.summary.entries.iter().all(|entry| entry.records == 1));

    // The directory of 66,000 entries does not fit a limit that leaves 2 MiB.
    let mut small = budget(Some(34 * MIB), None);
    match read_with(&archive, &ZipInputSettings::default(), &mut small) {
        Err(L2dError::Refused { reason }) => {
            assert!(reason.contains("66000 entries"), "{reason}");
            assert!(reason.contains("memory limit"), "{reason}");
        }
        other => panic!("{other:?}"),
    }

    // A zip64 end record that claims more entries than its directory can hold.
    let mut lying = bytes.clone();
    let end64 = last_of(&lying, b"PK\x06\x06");
    put_u64(&mut lying, end64 + 24, 1 << 40);
    put_u64(&mut lying, end64 + 32, 1 << 40);
    assert!(matches!(
        open_error(
            &scratch.write("lying.zip", &lying),
            &ZipInputSettings::default()
        ),
        L2dError::InvalidInput { .. }
    ));
}

// --- Hostile archives ----------------------------------------------------------------------

#[test]
fn entry_names_are_only_names_and_nothing_is_written() {
    let scratch = Scratch::new("names");
    let names = [
        "../../escaped.log",
        "/absolute/escaped.log",
        "C:\\Windows\\escaped.log",
        "..\\..\\escaped.log",
        "nul",
        "ok/../../escaped.log",
    ];
    let entries: Vec<RawEntry> = names
        .iter()
        .enumerate()
        .map(|(index, name)| RawEntry::stored(name, format!("line {index}\n").as_bytes()))
        .collect();
    let archive = scratch.write("names.zip", &raw_zip(&entries).bytes);
    let before = scratch.listing();
    let got = read(&archive, &ZipInputSettings::default());
    // The entries are read as what they are: data under a name.
    assert_eq!(got.rows.len(), names.len());
    let paths: Vec<&str> = got
        .summary
        .entries
        .iter()
        .map(|entry| entry.path.as_str())
        .collect();
    assert_eq!(paths, names);
    assert_eq!(
        scratch.listing(),
        before,
        "nothing was written beside the archive"
    );
    assert_eq!(before, ["names.zip"]);
    assert!(!scratch.dir.parent().unwrap().join("escaped.log").exists());
    assert_eq!(got.summary.input.source_path, archive);

    // A name that is not UTF-8 is reported with replacement characters.
    let mut odd = RawEntry::stored("odd.log", b"odd\n");
    odd.name = b"odd-\xff\xfe.log".to_vec();
    let got = read(
        &scratch.write("odd.zip", &raw_zip(&[odd]).bytes),
        &ZipInputSettings::default(),
    );
    assert_eq!(got.summary.entries[0].path, "odd-\u{fffd}\u{fffd}.log");
    assert_eq!(got.texts(), ["odd"]);
}

#[test]
fn a_file_that_is_no_archive_or_whose_directory_is_damaged_is_an_analyst_error() {
    let scratch = Scratch::new("directory");
    let invalid = |name: &str, bytes: &[u8]| match open_error(
        &scratch.write(name, bytes),
        &ZipInputSettings::default(),
    ) {
        L2dError::InvalidInput { detail } => detail,
        other => panic!("{name}: {other:?}"),
    };
    let entries = [
        RawEntry::stored("a.log", b"one\n"),
        RawEntry::stored("b.log", b"two\n"),
    ];
    let good = raw_zip(&entries);

    invalid("empty.zip", b"");
    invalid("text.zip", b"just a text file, not an archive\n");
    // Cut off in the middle of the directory: no end record.
    invalid("cut.zip", &good.bytes[..good.central_at[1] + 10]);

    // The end record counts more entries than the directory holds.
    let mut lying = good.bytes.clone();
    put_u16(&mut lying, good.end_at + 8, 60_000);
    put_u16(&mut lying, good.end_at + 10, 60_000);
    invalid("count.zip", &lying);

    // The directory is said to start beyond the file.
    let mut lying = good.bytes.clone();
    put_u32(&mut lying, good.end_at + 16, 0x00ff_ffff);
    invalid("start.zip", &lying);

    // The directory is said to be larger than the file.
    let mut lying = good.bytes.clone();
    put_u32(&mut lying, good.end_at + 12, 0x00ff_ffff);
    invalid("size.zip", &lying);

    // A directory entry without its signature.
    let mut broken = good.bytes.clone();
    broken[good.central_at[1]] = b'X';
    let detail = invalid("signature.zip", &broken);
    assert!(detail.contains("directory"), "{detail}");

    // An archive in several parts.
    let mut parts = good.bytes.clone();
    put_u16(&mut parts, good.end_at + 4, 1);
    invalid("parts.zip", &parts);

    // An archive without entries is an archive.
    let got = read(
        &scratch.write("none.zip", &raw_zip(&[]).bytes),
        &ZipInputSettings::default(),
    );
    assert_eq!(got.summary.input.records, 0);
    assert!(got.summary.entries.is_empty());
}

#[test]
fn a_missing_archive_is_missing() {
    let scratch = Scratch::new("missing");
    let path = scratch.dir.join("absent.zip");
    match open_error(&path, &ZipInputSettings::default()) {
        L2dError::Missing { expected_at, .. } => assert_eq!(expected_at, path),
        other => panic!("{other:?}"),
    }
}
