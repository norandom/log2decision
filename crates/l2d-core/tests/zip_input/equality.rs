//! Equality with the unpacked files (the reference: what the lines adapter reads from
//! them): an archive reads like them at any batch size, a single entry gives their
//! frame and summary, positions name the entry and the line, the content hash is the
//! archive file's, the reader agrees with the `zip` crate on archives it did not write,
//! and lines with U+FEFF are text.

use super::*;

// --- The unpacked files as the reference ---------------------------------------------------

/// What the lines adapter reads from the files one after another, as one input: every
/// distinct text with the file and line it was first seen at and its occurrences over
/// all files; the records; the skipped records by file and line.
struct Unpacked {
    rows: Vec<(String, usize, u64, u32)>,
    records: u64,
    skipped: Vec<(usize, u64, String)>,
}

fn unpacked(scratch: &Scratch, files: &[(&str, &[u8])]) -> Unpacked {
    let mut rows: Vec<(String, usize, u64, u32)> = Vec::new();
    let mut seen: HashMap<String, usize> = HashMap::new();
    let mut records = 0;
    let mut skipped = Vec::new();
    for (index, (name, content)) in files.iter().enumerate() {
        let path = scratch.write(
            &format!("unpacked-{index}-{}", name.replace('/', "_")),
            content,
        );
        let (logs, summary) = LinesAdapter.read(&path).unwrap();
        std::fs::remove_file(&path).unwrap();
        records += summary.records;
        for record in summary.skipped {
            skipped.push((index, record.position, record.reason));
        }
        for record in logs.records() {
            match seen.get(&record.text) {
                Some(row) => rows[*row].3 += record.occurrences,
                None => {
                    seen.insert(record.text.clone(), rows.len());
                    rows.push((
                        record.text,
                        index,
                        record.first_position,
                        record.occurrences,
                    ));
                }
            }
        }
    }
    Unpacked {
        rows,
        records,
        skipped,
    }
}

const ACCESS: &[u8] = b"GET /index.html 200\nGET /a 200\n\nGET /index.html 200\nPOST /login 302\n";
const AUTH: &[u8] =
    b"\xef\xbb\xbfsshd: accepted for alice\r\nsshd: failed for bob\r\n   \r\nGET /a 200\r\nlast line without end";
/// Text for more than the first 8 KiB (the part the text check looks at), then a line
/// that is not valid UTF-8, then lines the other files hold too.
fn mixed() -> Vec<u8> {
    let mut content = b"caf\xc3\xa9 opened\n".to_vec();
    content.extend_from_slice("GET /a 200\n".repeat(1_000).as_bytes());
    content.extend_from_slice(b"broken \xff\xfe line\nGET /index.html 200\nsshd: failed for bob\n");
    content
}

/// U+FEFF in every place: twice at the start of the file (the first is the byte-order
/// mark, the second is text), at the start of later lines, and inside a line.
const MARKS: &str = "\u{feff}\u{feff}first\nplain\n\u{feff}led\n\u{feff}led\nmid\u{feff}dle\n";

// --- Equality with the unpacked files ------------------------------------------------------

#[test]
fn an_archive_reads_like_its_unpacked_files_at_any_batch_size() {
    let scratch = Scratch::new("equal");
    let mixed = mixed();
    let files: [(&str, &[u8]); 4] = [
        ("logs/access.log", ACCESS),
        ("logs/auth.log", AUTH),
        ("mixed.txt", &mixed),
        ("logs/marks.log", MARKS.as_bytes()),
    ];
    let reference = unpacked(&scratch, &files);
    assert_eq!(reference.records, 1_019);
    assert_eq!(reference.rows.len(), 11);
    assert_eq!(reference.rows[7].0, "\u{feff}first");
    assert_eq!(reference.skipped.len(), 3);

    let archive = scratch.write(
        "equal.zip",
        &crate_zip(&[
            (files[0].0, files[0].1, Pack::Deflated),
            (files[1].0, files[1].1, Pack::Stored),
            (files[2].0, files[2].1, Pack::Deflated),
            (files[3].0, files[3].1, Pack::Stored),
        ]),
    );
    let mut first: Option<ArchiveRead> = None;
    for batch_rows in [Some(1), Some(2), Some(3), Some(5), Some(64), None] {
        let got = read_with(
            &archive,
            &ZipInputSettings::default(),
            &mut budget(None, batch_rows),
        )
        .unwrap();
        let rows: Vec<(String, usize, u64, u32)> = got
            .rows
            .iter()
            .map(|row| {
                let position = ArchivePosition::unpack(row.first_position);
                assert_eq!(row.label, Label::Unknown);
                assert_eq!(row.group, None);
                (
                    row.text.clone(),
                    position.entry as usize,
                    position.line,
                    row.occurrences,
                )
            })
            .collect();
        assert_eq!(rows, reference.rows, "batch size {batch_rows:?}");
        assert_eq!(got.summary.input.records, reference.records);
        assert_eq!(
            got.summary.input.distinct_texts,
            reference.rows.len() as u64
        );
        assert_eq!(got.summary.input.label_conflicts, 0);
        let skipped: Vec<(usize, u64, String)> = got
            .summary
            .input
            .skipped
            .iter()
            .map(|record| {
                let position = ArchivePosition::unpack(record.position);
                (
                    position.entry as usize,
                    position.line,
                    record.reason.clone(),
                )
            })
            .collect();
        assert_eq!(skipped, reference.skipped, "batch size {batch_rows:?}");
        if let Some(rows) = batch_rows {
            assert!(
                got.largest_batch as u64 <= rows,
                "batch size {batch_rows:?}"
            );
        }
        // Entry reports: every entry read, with its records.
        let entries: Vec<(&str, u64, &Option<EntrySkip>)> = got
            .summary
            .entries
            .iter()
            .map(|entry| (entry.path.as_str(), entry.records, &entry.skipped))
            .collect();
        assert_eq!(
            entries,
            [
                ("logs/access.log", 5, &None),
                ("logs/auth.log", 5, &None),
                ("mixed.txt", 1_004, &None),
                ("logs/marks.log", 5, &None),
            ]
        );
        // The summary is the same whatever the batch size.
        if let Some(first) = &first {
            assert_eq!(got.summary, first.summary, "batch size {batch_rows:?}");
        } else {
            first = Some(got);
        }
    }
}

#[test]
fn a_single_entry_archive_gives_the_frame_and_summary_of_the_unpacked_file() {
    let scratch = Scratch::new("single");
    let mut content = Vec::new();
    for index in 0..5_000u32 {
        content.extend_from_slice(format!("GET /item/{} HTTP/1.1\n", index % 700).as_bytes());
        if index % 911 == 0 {
            content.extend_from_slice(b"\n");
        }
    }
    let unpacked_path = scratch.write("single.log", &content);
    let (logs, summary) = LinesAdapter.read(&unpacked_path).unwrap();
    let archive = scratch.write(
        "single.zip",
        &crate_zip(&[("single.log", &content, Pack::Deflated)]),
    );
    for batch_rows in [Some(100), Some(1_024), None] {
        let got = read_with(
            &archive,
            &ZipInputSettings::default(),
            &mut budget(None, batch_rows),
        )
        .unwrap();
        // The first entry has index 0, so its positions are the line numbers.
        assert_eq!(got.rows, logs.to_records(), "batch size {batch_rows:?}");
        assert_eq!(got.summary.input.records, summary.records);
        assert_eq!(got.summary.input.distinct_texts, summary.distinct_texts);
        assert_eq!(got.summary.input.skipped, summary.skipped);
        assert_eq!(got.summary.input.label_conflicts, summary.label_conflicts);
        assert_eq!(got.summary.input.source_path, archive);
    }
}

#[test]
fn positions_name_the_entry_and_the_line() {
    let scratch = Scratch::new("positions");
    let archive = scratch.write(
        "positions.zip",
        &crate_zip(&[
            ("a.log", b"one\ntwo\n", Pack::Stored),
            ("deep/b.log", b"two\n\nthree\n", Pack::Deflated),
        ]),
    );
    let got = read(&archive, &ZipInputSettings::default());
    let located: Vec<(&str, &str, u64)> = got
        .rows
        .iter()
        .map(|row| {
            let (path, line) = got.summary.locate(row.first_position).unwrap();
            (row.text.as_str(), path, line)
        })
        .collect();
    assert_eq!(
        located,
        [
            ("one", "a.log", 1),
            ("two", "a.log", 2),
            ("three", "deep/b.log", 3)
        ]
    );
    assert_eq!(
        got.skipped(),
        [("deep/b.log".to_string(), 2, "empty line".to_string())]
    );
    assert_eq!(got.rows[1].occurrences, 2);

    let position = ArchivePosition {
        entry: 7,
        line: 123_456_789_012,
    };
    assert_eq!(ArchivePosition::unpack(position.pack()), position);
    assert_eq!(got.summary.locate(position.pack()), None, "no entry 7");
}

#[test]
fn the_content_hash_is_that_of_the_archive_file() {
    let scratch = Scratch::new("hash");
    let bytes = crate_zip(&[("a.log", b"one\n", Pack::Deflated)]);
    let archive = scratch.write("hash.zip", &bytes);
    let got = read(&archive, &patterns(&["nothing-matches"]));
    assert_eq!(got.summary.input.content_sha256, content_sha256(&bytes));
    assert_eq!(got.summary.input.records, 0);
}

#[test]
fn the_reader_agrees_with_the_zip_crate_on_archives_it_did_not_write() {
    // The hand-made archive is read by the crate, so the builder of these tests writes
    // the format as others read it.
    let raw = raw_zip(&[
        RawEntry::stored("a.log", b"one\ntwo\n"),
        RawEntry::deflated("b.log", b"three\nthree\nfour\n"),
    ]);
    let mut reference = zip::ZipArchive::new(std::io::Cursor::new(raw.bytes.clone())).unwrap();
    let mut lines = Vec::new();
    for index in 0..reference.len() {
        let mut content = String::new();
        std::io::Read::read_to_string(&mut reference.by_index(index).unwrap(), &mut content)
            .unwrap();
        lines.extend(content.lines().map(str::to_string));
    }
    let scratch = Scratch::new("agree");
    let got = read(
        &scratch.write("agree.zip", &raw.bytes),
        &ZipInputSettings::default(),
    );
    assert_eq!(lines, ["one", "two", "three", "three", "four"]);
    assert_eq!(got.texts(), ["one", "two", "three", "four"]);
    assert_eq!(got.summary.input.records, lines.len() as u64);
}

// --- U+FEFF --------------------------------------------------------------------------------

#[test]
fn a_line_that_starts_with_a_byte_order_mark_is_text_at_any_batch_size() {
    let scratch = Scratch::new("marks");
    let archive = scratch.write(
        "marks.zip",
        &crate_zip(&[
            ("a.log", "a\n\u{feff}b\nc\n".as_bytes(), Pack::Stored),
            ("twice.log", MARKS.as_bytes(), Pack::Deflated),
            (
                "gz.log",
                &gzip("\u{feff}once\n\u{feff}b\n".as_bytes()),
                Pack::Stored,
            ),
        ]),
    );
    let mut first: Option<ArchiveRead> = None;
    for batch_rows in [Some(1), Some(2), Some(3), None] {
        let got = read_with(
            &archive,
            &ZipInputSettings::default(),
            &mut budget(None, batch_rows),
        )
        .unwrap_or_else(|error| panic!("batch size {batch_rows:?}: {error}"));
        assert_eq!(
            got.texts(),
            [
                "a",
                "\u{feff}b",
                "c",
                "\u{feff}first",
                "plain",
                "\u{feff}led",
                "mid\u{feff}dle",
                "once"
            ],
            "batch size {batch_rows:?}"
        );
        assert_eq!(got.rows[1].occurrences, 2);
        assert_eq!(got.rows[5].occurrences, 2);
        assert!(got.summary.input.skipped.is_empty());
        assert!(
            got.summary
                .entries
                .iter()
                .all(|entry| entry.skipped.is_none())
        );
        if let Some(first) = &first {
            assert_eq!(got.rows, first.rows, "batch size {batch_rows:?}");
            assert_eq!(got.summary, first.summary, "batch size {batch_rows:?}");
        } else {
            first = Some(got);
        }
    }
}

#[test]
fn a_line_with_a_byte_order_mark_after_a_full_default_batch_is_read() {
    let scratch = Scratch::new("marks-default");
    let mut content = String::new();
    for index in 0..65_536 {
        content.push_str(&format!("line {}\n", index % 100));
    }
    content.push_str("\u{feff}after the batch\nlast\n");
    let archive = scratch.write(
        "full.zip",
        &crate_zip(&[("full.log", content.as_bytes(), Pack::Deflated)]),
    );
    let got = read(&archive, &ZipInputSettings::default());
    assert_eq!(got.rows.len(), 102);
    assert_eq!(got.texts()[100..], ["\u{feff}after the batch", "last"]);
    assert_eq!(got.summary.input.records, 65_538);
}
