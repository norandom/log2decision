//! Record boundaries inside a read or a batch: CSV records, lines and JSON lines split
//! by a read or a batch are read as one, and a missing source is reported as missing by
//! the batched read.

use super::*;

// --- Record boundaries inside a read or a batch --------------------------------------------

/// Reads `content` with every combination of a small read size and a small batch size
/// and expects the result of the default read every time.
fn assert_same_for_any_read_and_batch_size(
    adapter: &impl InputAdapter,
    name: &str,
    content: &[u8],
) -> Read {
    let path = scratch_file(name, content);
    let expected = adapter.read(&path).unwrap();
    assert_eq!(expected.1.content_sha256, content_sha256(content));
    for read_size in [1, 2, 3, 4, 5, 7, 16, 4_096] {
        for rows in [1, 2, 3, 5, 1_024] {
            let mut budget = fixed(&settings(None, Some(rows)), 8 * GIB);
            let source = Source::open(&path).unwrap().with_read_size(read_size);
            let (read, _) = split(adapter.read_from(source, &mut budget).unwrap());
            assert_eq!(
                read, expected,
                "{name}: reads of {read_size} bytes, batches of {rows} rows"
            );
        }
    }
    expected
}

#[test]
fn csv_records_split_by_a_read_or_a_batch_are_read_as_one() {
    let content = concat!(
        "\u{feff}text,label,group\r\n",
        "\"GET /a?q=1,2\",good,g1\r\n",
        "\"say \"\"hi\"\", twice\",bad,\"g,\"\"2\"\"\"\r\n",
        "\"line one\nline two\",good,g3\n",
        "\"line one\r\nline two\r\n\r\nline four\",bad,g4\r\n",
        "GET /b \"quoted\" tail,good,g5\n",
        "\"\",good,g7\n",
        "\r\n",
        "\n",
        "GET /d,good\n",
        "\"GET /a?q=1,2\",\"good\",other\r\n",
        "ünïcödé ☃ 😀,bad,gü\n",
        "\"\"\"\",good,\"\t\"\r\n",
        "\"line one\nline two\",bad,again\r\n",
        "GET /e,good,g15",
    );
    let adapter = LabelledAdapter::new(LabelledFormat::Csv).with_group_column("group");
    let (logs, summary) =
        assert_same_for_any_read_and_batch_size(&adapter, "boundaries.csv", content.as_bytes());
    assert_eq!(summary.records, 12);
    let skipped: Vec<u64> = summary.skipped.iter().map(|s| s.position).collect();
    assert_eq!(skipped, [6, 7]);
    assert_eq!(summary.label_conflicts, 1);
    let texts: Vec<String> = logs.records().map(|record| record.text).collect();
    assert_eq!(
        texts,
        [
            "GET /a?q=1,2",
            "say \"hi\", twice",
            "line one\nline two",
            "line one\r\nline two\r\n\r\nline four",
            "GET /b \"quoted\" tail",
            "ünïcödé ☃ 😀",
            "\"",
            "GET /e",
        ]
    );
}

#[test]
fn lines_split_by_a_read_or_a_batch_are_read_as_one() {
    let content = "\u{feff}first line\r\nsecond line\n\r\nünïcödé ☃ 😀\r\nfirst line\n\n   \r\nlast line without end";
    let (logs, summary) = assert_same_for_any_read_and_batch_size(
        &LinesAdapter,
        "boundaries.log",
        content.as_bytes(),
    );
    assert_eq!(summary.records, 8);
    let skipped: Vec<u64> = summary.skipped.iter().map(|s| s.position).collect();
    assert_eq!(skipped, [3, 6, 7]);
    let texts: Vec<String> = logs.records().map(|record| record.text).collect();
    assert_eq!(
        texts,
        [
            "first line",
            "second line",
            "ünïcödé ☃ 😀",
            "last line without end"
        ]
    );

    // Only a byte-order mark, only line ends, nothing at all.
    for (name, content, records) in [
        ("only-bom.log", &b"\xef\xbb\xbf"[..], 0),
        ("bom-and-end.log", &b"\xef\xbb\xbf\r\n"[..], 1),
        ("only-ends.log", &b"\n\r\n\n"[..], 3),
        ("half-a-bom.log", &b"\xef\xbb"[..], 1),
        ("empty.log", &b""[..], 0),
    ] {
        let (logs, summary) = assert_same_for_any_read_and_batch_size(&LinesAdapter, name, content);
        assert_eq!(summary.records, records, "{name}");
        assert!(logs.is_empty(), "{name}");
    }
}

#[test]
fn json_lines_split_by_a_read_or_a_batch_are_read_as_one() {
    let content = concat!(
        "\u{feff}{\"text\":\"GET /a\",\"label\":\"good\",\"group\":\"g1\"}\r\n",
        "{\"text\":\"line one\\nline two\",\"label\":\"bad\"}\n",
        "not json\n",
        "\r\n",
        "{\"text\":\"GET /a\",\"label\":\"bad\",\"group\":\"g2\"}\r\n",
        "{\"text\":\"big\",\"label\":\"good\",\"n\":123456789012345678901234567890}\n",
        "{\"text\":\"ünïcödé ☃ 😀\",\"label\":null,\"extra\":[1,2]}\n",
        "{\"text\":\"GET /z\",\"label\":\"GOOD\"}",
    );
    let adapter = LabelledAdapter::new(LabelledFormat::Jsonl).with_group_column("group");
    let (logs, summary) =
        assert_same_for_any_read_and_batch_size(&adapter, "boundaries.jsonl", content.as_bytes());
    assert_eq!(summary.records, 8);
    let skipped: Vec<u64> = summary.skipped.iter().map(|s| s.position).collect();
    assert_eq!(skipped, [3, 4, 6]);
    assert_eq!(summary.label_conflicts, 1);
    assert_eq!(logs.len(), 4);

    // A configured column that no record carries is still found after the last batch.
    let path = scratch_file(
        "no-group.jsonl",
        b"{\"text\":\"a\"}\n{\"text\":\"b\"}\n{\"text\":\"c\"}\n",
    );
    let mut budget = fixed(&settings(None, Some(1)), 8 * GIB);
    let result = adapter.read_with(&path, &mut budget);
    assert!(
        matches!(&result, Err(L2dError::InvalidInput { detail }) if detail.contains("'label'")),
        "{result:?}"
    );
}

#[test]
fn a_missing_source_is_reported_as_missing_by_the_batched_read() {
    let path = std::env::temp_dir().join("l2d-core-memory-test-no-such-file.csv");
    let mut budget = fixed(&MemorySettings::default(), 8 * GIB);
    let result = LinesAdapter.read_with(&path, &mut budget);
    match result {
        Err(L2dError::Missing { item, expected_at }) => {
            assert_eq!(item, "input file");
            assert_eq!(expected_at, path);
        }
        other => panic!("expected Missing, got {other:?}"),
    }
}
