//! Entries that are not read as text: binary, encrypted, unsupported, directory and
//! link entries, damaged entries and entries that hold more or less than they declare,
//! gzip entries read through or reported, and other nested archives.

use super::*;

// --- Entries that are not read -------------------------------------------------------------

#[test]
fn a_binary_entry_is_skipped_and_reported() {
    let scratch = Scratch::new("binary");
    let mut capture = b"\xd4\xc3\xb2\xa1\x02\x00\x04\x00".to_vec();
    capture.extend_from_slice(&[0u8; 200]);
    let latin1 = b"caf\xe9 without utf-8\n";
    // Text for more than the first 8 KiB, then bytes that are no text: the entry is
    // read, and the lines that are no text are skipped one by one.
    let mut late = "plain line\n".repeat(1_000).into_bytes();
    late.extend_from_slice(b"bad \xff line\nlast\n");
    let archive = scratch.write(
        "binary.zip",
        &crate_zip(&[
            ("before.log", b"before\n", Pack::Deflated),
            ("capture.pcap", &capture, Pack::Deflated),
            ("latin1.log", latin1, Pack::Stored),
            ("late.log", &late, Pack::Deflated),
            ("after.log", b"after\n", Pack::Deflated),
        ]),
    );
    let got = read(&archive, &ZipInputSettings::default());
    assert_eq!(got.texts(), ["before", "plain line", "last", "after"]);
    assert_eq!(got.entry("capture.pcap").skipped, Some(EntrySkip::NotText));
    assert_eq!(got.entry("capture.pcap").records, 0);
    assert_eq!(got.entry("latin1.log").skipped, Some(EntrySkip::NotText));
    assert_eq!(got.entry("late.log").skipped, None);
    assert_eq!(got.entry("late.log").records, 1_002);
    assert_eq!(
        got.skipped(),
        [(
            "late.log".to_string(),
            1_001,
            "line is not valid UTF-8".to_string()
        )]
    );
}

#[test]
fn an_encrypted_entry_is_skipped_and_reported() {
    let scratch = Scratch::new("encrypted");
    let mut secret = RawEntry::stored("secret.log", b"not really encrypted\n");
    secret.flags |= 1;
    let raw = raw_zip(&[
        RawEntry::stored("a.log", b"one\n"),
        secret,
        RawEntry::deflated("b.log", b"two\n"),
    ]);
    let got = read(
        &scratch.write("encrypted.zip", &raw.bytes),
        &ZipInputSettings::default(),
    );
    assert_eq!(got.texts(), ["one", "two"]);
    assert_eq!(got.entry("secret.log").skipped, Some(EntrySkip::Encrypted));
    assert_eq!(got.summary.input.records, 2);
}

#[test]
fn an_entry_with_an_unsupported_method_is_skipped_and_reported() {
    let scratch = Scratch::new("method");
    let mut bzip2 = RawEntry::stored("b.log", b"whatever\n");
    bzip2.method = 12;
    let raw = raw_zip(&[RawEntry::stored("a.log", b"one\n"), bzip2]);
    let got = read(
        &scratch.write("method.zip", &raw.bytes),
        &ZipInputSettings::default(),
    );
    assert_eq!(got.texts(), ["one"]);
    assert_eq!(
        got.entry("b.log").skipped,
        Some(EntrySkip::UnsupportedMethod(12))
    );
}

#[test]
fn directories_and_links_are_not_read() {
    let scratch = Scratch::new("kinds");
    let mut link = RawEntry::stored("current.log", b"logs/a.log");
    link.made_by = (3 << 8) | 20;
    link.external = 0o120777 << 16;
    let raw = raw_zip(&[
        RawEntry::stored("logs/", b""),
        RawEntry::stored("logs/a.log", b"one\n"),
        link,
    ]);
    let got = read(
        &scratch.write("kinds.zip", &raw.bytes),
        &ZipInputSettings::default(),
    );
    assert_eq!(got.texts(), ["one"]);
    assert_eq!(got.entry("logs/").skipped, Some(EntrySkip::Directory));
    assert_eq!(got.entry("current.log").skipped, Some(EntrySkip::Link));
    assert_eq!(got.summary.entries.len(), 3);
}

// --- Damaged entries -----------------------------------------------------------------------

fn damaged_reason(read: &ArchiveRead, path: &str) -> String {
    match &read.entry(path).skipped {
        Some(EntrySkip::Damaged(reason)) => reason.clone(),
        other => panic!("{path}: {other:?}"),
    }
}

#[test]
fn a_damaged_entry_is_reported_and_the_other_entries_are_kept() {
    let scratch = Scratch::new("damaged");
    let content = "line that repeats\n".repeat(400);
    let entries = [
        RawEntry::stored("a.log", b"first\n"),
        RawEntry::stored("stored.log", b"stored one\nstored two\n"),
        RawEntry::deflated("deflated.log", content.as_bytes()),
        RawEntry::stored("big.log", "big line\n".repeat(10_000).as_bytes()),
        RawEntry::stored("z.log", b"last\n"),
    ];

    // A small stored entry with a changed byte: it is whole in the first 8 KiB, so its
    // checksum fails before a record of it is read.
    let mut raw = raw_zip(&entries);
    raw.bytes[raw.data_at[1] + 3] ^= 0x20;
    let got = read(
        &scratch.write("stored.zip", &raw.bytes),
        &ZipInputSettings::default(),
    );
    assert!(damaged_reason(&got, "stored.log").contains("checksum"));
    assert_eq!(got.entry("stored.log").records, 0);
    assert_eq!(got.entry("a.log").skipped, None);
    assert_eq!(got.entry("z.log").skipped, None);
    assert_eq!(
        got.texts(),
        ["first", "line that repeats", "big line", "last"]
    );
    assert_eq!(got.summary.damaged().count(), 1);
    assert_eq!(got.summary.read().count(), 4);

    // A large stored entry with a changed byte fails its checksum at its end: the
    // records read from it until then are kept and counted.
    let mut raw = raw_zip(&entries);
    raw.bytes[raw.data_at[3] + 2] ^= 0x20;
    let got = read(
        &scratch.write("big.zip", &raw.bytes),
        &ZipInputSettings::default(),
    );
    let reason = damaged_reason(&got, "big.log");
    assert!(
        reason.contains("checksum") && reason.contains("10000"),
        "{reason}"
    );
    assert_eq!(
        got.entry("big.log").records,
        10_000,
        "what was read is counted"
    );
    assert_eq!(
        got.texts(),
        [
            "first",
            "stored one",
            "stored two",
            "line that repeats",
            "biG line",
            "big line",
            "last"
        ]
    );
    assert_eq!(got.summary.input.records, 10_404);

    // A deflated entry whose stream is broken.
    let mut raw = raw_zip(&entries);
    for byte in &mut raw.bytes[raw.data_at[2]..raw.data_at[2] + 4] {
        *byte = 0xff;
    }
    let got = read(
        &scratch.write("deflated.zip", &raw.bytes),
        &ZipInputSettings::default(),
    );
    damaged_reason(&got, "deflated.log");
    assert_eq!(
        got.texts(),
        ["first", "stored one", "stored two", "big line", "last"]
    );

    // An entry whose local header is not where the directory says.
    let mut raw = raw_zip(&entries);
    put_u32(&mut raw.bytes, raw.central_at[1] + 42, 3);
    let got = read(
        &scratch.write("offset.zip", &raw.bytes),
        &ZipInputSettings::default(),
    );
    damaged_reason(&got, "stored.log");
    assert_eq!(
        got.texts(),
        ["first", "line that repeats", "big line", "last"]
    );

    // An entry whose local header is said to lie beyond the archive.
    let mut raw = raw_zip(&entries);
    put_u32(&mut raw.bytes, raw.central_at[1] + 42, 0x7fff_ffff);
    let got = read(
        &scratch.write("beyond.zip", &raw.bytes),
        &ZipInputSettings::default(),
    );
    damaged_reason(&got, "stored.log");
    assert_eq!(
        got.texts(),
        ["first", "line that repeats", "big line", "last"]
    );
    assert_eq!(got.summary.input.records, 10_402);
}

#[test]
fn an_entry_that_holds_more_or_less_than_it_declares_is_damaged() {
    let scratch = Scratch::new("declared");
    let content = "0123456789\n".repeat(2_000);

    // The directory declares 100 bytes; the stream inflates to 22,000.
    let mut more = RawEntry::deflated("more.log", content.as_bytes());
    more.size = 100;
    let raw = raw_zip(&[more, RawEntry::stored("z.log", b"last\n")]);
    let got = read(
        &scratch.write("more.zip", &raw.bytes),
        &ZipInputSettings::default(),
    );
    let reason = damaged_reason(&got, "more.log");
    assert!(reason.contains("100"), "{reason}");
    assert!(
        got.entry("more.log").records <= 10,
        "reading stops where the declared size ends: {}",
        got.entry("more.log").records
    );
    assert!(got.texts().contains(&"last"));

    // The directory declares more than there is.
    let mut less = RawEntry::deflated("less.log", content.as_bytes());
    less.size = 1_000_000;
    let raw = raw_zip(&[less, RawEntry::stored("z.log", b"last\n")]);
    let got = read(
        &scratch.write("less.zip", &raw.bytes),
        &ZipInputSettings::default(),
    );
    let reason = damaged_reason(&got, "less.log");
    assert!(
        reason.contains("1000000") && reason.contains("22000"),
        "{reason}"
    );
    assert!(got.texts().contains(&"last"));

    // The data of an entry runs beyond the end of the archive.
    let mut raw = raw_zip(&[
        RawEntry::stored("a.log", b"first\n"),
        RawEntry::stored("long.log", b"abc\n"),
    ]);
    put_u32(&mut raw.bytes, raw.central_at[1] + 20, 5_000_000);
    put_u32(&mut raw.bytes, raw.central_at[1] + 24, 5_000_000);
    let got = read(
        &scratch.write("beyond.zip", &raw.bytes),
        &ZipInputSettings::default(),
    );
    damaged_reason(&got, "long.log");
    assert_eq!(got.texts(), ["first"]);
}

// --- Gzip entries and other nested archives ------------------------------------------------

#[test]
fn a_gzip_entry_is_read_through() {
    let scratch = Scratch::new("gzip");
    let rotated = gzip(b"old one\nold two\n\nold one\n");
    // Two members one after the other, as appending to a .gz file leaves them.
    let mut members = gzip(b"\xef\xbb\xbfpart one\n");
    members.extend_from_slice(&gzip(b"part two\n"));
    let archive = scratch.write(
        "gzip.zip",
        &crate_zip(&[
            ("logs/access.log", b"new one\n", Pack::Deflated),
            // Named without `.gz`: the content decides.
            ("logs/access.log.1", &rotated, Pack::Stored),
            ("logs/members.gz", &members, Pack::Deflated),
        ]),
    );
    let got = read(&archive, &ZipInputSettings::default());
    assert_eq!(
        got.texts(),
        ["new one", "old one", "old two", "part one", "part two"]
    );
    assert_eq!(got.entry("logs/access.log.1").records, 4);
    assert_eq!(got.entry("logs/access.log.1").skipped, None);
    assert_eq!(got.rows[1].occurrences, 2);
    assert_eq!(
        got.skipped(),
        [("logs/access.log.1".to_string(), 3, "empty line".to_string())]
    );
    assert_eq!(
        got.summary.locate(got.rows[2].first_position),
        Some(("logs/access.log.1", 2))
    );
}

#[test]
fn a_gzip_entry_that_is_cut_off_or_holds_no_text_is_reported() {
    let scratch = Scratch::new("gzip-bad");
    let whole = gzip("a line of the rotated log\n".repeat(500).as_bytes());
    let cut = &whole[..whole.len() - 12];
    let binary = gzip(&[0u8; 300]);
    let archive = scratch.write(
        "gzip-bad.zip",
        &crate_zip(&[
            ("cut.gz", cut, Pack::Stored),
            ("binary.gz", &binary, Pack::Stored),
            ("z.log", b"last\n", Pack::Stored),
        ]),
    );
    let got = read(&archive, &ZipInputSettings::default());
    damaged_reason(&got, "cut.gz");
    assert_eq!(got.entry("binary.gz").skipped, Some(EntrySkip::NotText));
    assert!(got.texts().contains(&"last"));
}

#[test]
fn other_nested_archives_are_skipped_and_reported() {
    let scratch = Scratch::new("nested");
    let inner_zip = crate_zip(&[("inner.log", b"inside\n", Pack::Stored)]);
    let mut tar = vec![0u8; 1024];
    tar[..9].copy_from_slice(b"inner.log");
    tar[257..262].copy_from_slice(b"ustar");
    let mut bzip2 = b"BZh91AY&SY".to_vec();
    bzip2.extend_from_slice(b"some bytes that are not checked");
    let mut xz = b"\xfd7zXZ\x00".to_vec();
    xz.extend_from_slice(&[1, 2, 3, 4]);
    let archive = scratch.write(
        "nested.zip",
        &crate_zip(&[
            ("inner.zip", &inner_zip, Pack::Stored),
            ("logs.tar", &tar, Pack::Deflated),
            ("logs.tar.gz", &gzip(&tar), Pack::Stored),
            ("twice.gz", &gzip(&gzip(b"inside\n")), Pack::Stored),
            ("old.bz2", &bzip2, Pack::Stored),
            ("old.xz", &xz, Pack::Stored),
            ("plain.log", b"outside\n", Pack::Stored),
        ]),
    );
    let got = read(&archive, &ZipInputSettings::default());
    assert_eq!(got.texts(), ["outside"]);
    for path in [
        "inner.zip",
        "logs.tar",
        "logs.tar.gz",
        "twice.gz",
        "old.bz2",
        "old.xz",
    ] {
        assert_eq!(
            got.entry(path).skipped,
            Some(EntrySkip::NestedArchive),
            "{path}"
        );
        assert_eq!(got.entry(path).records, 0, "{path}");
    }
}
