//! Record boundaries: only records in the standard form go to Polars as they are, and
//! quotes, commas, line breaks, line ends, escapes and any bytes are read exactly by
//! the CSV, JSONL and line readers.

use super::*;

// --- Record boundaries: the validation pass and Polars must split alike -------------------

fn byte_record(fields: &[&str]) -> csv::ByteRecord {
    csv::ByteRecord::from(fields.to_vec())
}

#[test]
fn only_records_in_the_standard_form_are_passed_to_polars_as_they_are() {
    // Standard: the end of the fields is returned, the line end is left out.
    let standard: [(&[u8], &[&str]); 6] = [
        (b"a,b,c\n", &["a", "b", "c"]),
        (b"a,b,c\r\n", &["a", "b", "c"]),
        (b"a,b,c", &["a", "b", "c"]),
        (b"a,,\r", &["a", "", ""]),
        (
            b"\"a,1\",\"say \"\"hi\"\"\",\"two\r\nlines\"\n",
            &["a,1", "say \"hi\"", "two\r\nlines"],
        ),
        (b"\"\", padded ,'x'\n", &["", " padded ", "'x'"]),
    ];
    for (raw, fields) in standard {
        let end = raw
            .iter()
            .rposition(|byte| !matches!(byte, b'\r' | b'\n'))
            .map_or(0, |last| last + 1);
        assert_eq!(
            standard_record_end(raw, &byte_record(fields)),
            Some(end),
            "{:?}",
            String::from_utf8_lossy(raw)
        );
    }

    // Not standard: readers differ on these, so the record is rewritten.
    let other: [(&[u8], &[&str]); 7] = [
        // A quote inside an unquoted field.
        (b"a\"b,c\n", &["a\"b", "c"]),
        (b"say \"hi\",c\n", &["say \"hi\"", "c"]),
        // Text after the closing quote.
        (b"\"a\"x,c\n", &["ax", "c"]),
        // A quote that is never closed.
        (b"a,\"b\nc\n", &["a", "b\nc\n"]),
        // A carriage return inside an unquoted field.
        (b"a\rb,c\n", &["a\rb", "c"]),
        // The fields are not the ones in the raw bytes.
        (b"a,b\n", &["a", "c"]),
        (b"a,b\n", &["a", "b", "c"]),
    ];
    for (raw, fields) in other {
        assert_eq!(
            standard_record_end(raw, &byte_record(fields)),
            None,
            "{:?}",
            String::from_utf8_lossy(raw)
        );
    }
}

#[test]
fn csv_quotes_commas_line_breaks_and_line_ends_are_read_exactly() {
    let content = concat!(
        "\u{feff}text,label,group\r\n",
        // 1: a quoted comma, CRLF line end.
        "\"GET /a?q=1,2\",good,g1\r\n",
        // 2: doubled quotes and a comma, in the text and in the group.
        "\"say \"\"hi\"\", twice\",bad,\"g,\"\"2\"\"\"\r\n",
        // 3: a line feed inside a quoted field.
        "\"line one\nline two\",good,g3\n",
        // 4: a carriage return and line feed inside a quoted field.
        "\"line one\r\nline two\",bad,g4\r\n",
        // 5: quotes inside an unquoted field (not the standard form).
        "GET /b \"quoted\" tail,good,g5\n",
        // 6: surrounding spaces are part of the text and of the group.
        "  padded  ,GOOD, g6 \n",
        // 7: an empty quoted text.
        "\"\",good,g7\n",
        // 8: text after the closing quote (not the standard form).
        "\"GET /c\"x,bad,g8\n",
        // 9: single quotes are ordinary characters; an empty quoted group is no group.
        "'single',bad,\"\"\n",
        // 10: too few fields.
        "GET /d,good\n",
        // 11: the text of row 1 again, written without quotes around the label.
        "\"GET /a?q=1,2\",\"good\",other\n",
        // 12: not ASCII.
        "ünïcödé ☃ 😀,bad,gü\n",
        // 13: a quoted field holding only a quote, and a tab.
        "\"\"\"\",good,\"\t\"\n",
        // 14: an odd number of quotes inside an unquoted field (not the standard form).
        "5\" disk,bad,g14\n",
        // 15: the row after it is still its own record.
        "GET /e,good,g15\r\n",
    );
    let path = scratch_file("adversarial.csv", content.as_bytes());
    let (records, summary) = csv().with_group_column("group").read_records(&path);

    let expected: Vec<(&str, Label, Option<&str>, u64, u32)> = vec![
        ("GET /a?q=1,2", Label::Good, Some("g1"), 1, 2),
        ("say \"hi\", twice", Label::Bad, Some("g,\"2\""), 2, 1),
        ("line one\nline two", Label::Good, Some("g3"), 3, 1),
        ("line one\r\nline two", Label::Bad, Some("g4"), 4, 1),
        ("GET /b \"quoted\" tail", Label::Good, Some("g5"), 5, 1),
        ("  padded  ", Label::Good, Some(" g6 "), 6, 1),
        ("GET /cx", Label::Bad, Some("g8"), 8, 1),
        ("'single'", Label::Bad, None, 9, 1),
        ("ünïcödé ☃ 😀", Label::Bad, Some("gü"), 12, 1),
        ("\"", Label::Good, Some("\t"), 13, 1),
        ("5\" disk", Label::Bad, Some("g14"), 14, 1),
        ("GET /e", Label::Good, Some("g15"), 15, 1),
    ];
    let found: Vec<(&str, Label, Option<&str>, u64, u32)> = records
        .iter()
        .map(|r| {
            (
                r.text.as_str(),
                r.label,
                r.group.as_deref(),
                r.first_position,
                r.occurrences,
            )
        })
        .collect();
    assert_eq!(found, expected);

    assert_eq!(summary.records, 15);
    let skipped: Vec<u64> = summary.skipped.iter().map(|s| s.position).collect();
    assert_eq!(skipped, [7, 10]);
    assert!(summary.skipped[0].reason.contains("empty text"));
    assert!(summary.skipped[1].reason.contains("found 2"));
    assert_postconditions(&records, &summary);

    // The same as a plain pass without Polars.
    let (reference, reference_skipped) =
        reference_csv(content.as_bytes(), "text", "label", "group");
    assert_eq!(records, reference);
    assert_eq!(skipped, reference_skipped);

    // The hash covers the raw bytes, byte-order mark included.
    assert_eq!(summary.content_sha256, content_sha256(content.as_bytes()));
    assert_ne!(
        summary.content_sha256,
        content_sha256(&content.as_bytes()[3..])
    );
}

#[test]
fn an_unbalanced_quote_absorbs_the_following_rows_into_one_record() {
    // The quote opens the first field: everything up to the end of the file is one
    // field, so the record has the wrong field count and is skipped as a whole.
    let content = "text,label\nGET /a,good\n\"GET /b,bad\nGET /c,good\nGET /d,bad\n";
    let path = scratch_file("unbalanced-first.csv", content.as_bytes());
    let (records, summary) = csv().read_records(&path);
    assert_eq!(summary.records, 2);
    assert_eq!(records.len(), 1);
    assert_eq!(records[0].text, "GET /a");
    assert_eq!(summary.skipped.len(), 1);
    assert_eq!(summary.skipped[0].position, 2);
    assert!(summary.skipped[0].reason.contains("found 1"));
    assert_postconditions(&records, &summary);

    // The quote opens the label: the absorbed rows become an unknown label value.
    let content = "text,label\nGET /a,good\nGET /b,\"bad\nGET /c,good\n";
    let path = scratch_file("unbalanced-label.csv", content.as_bytes());
    let (records, summary) = csv().read_records(&path);
    assert_eq!(summary.records, 2);
    assert_eq!(records.len(), 1);
    assert_eq!(summary.skipped[0].position, 2);
    assert!(summary.skipped[0].reason.contains("label"));

    // The quote opens the text in the last column: the record has the right field
    // count and a readable label, so it is a record whose text is the rest of the file.
    // Polars reads the same text, because the record is passed on in the standard form.
    let content = "label,text\ngood,GET /a\nbad,\"GET /b\ngood,GET /c\n";
    let path = scratch_file("unbalanced-text.csv", content.as_bytes());
    let (records, summary) = csv().read_records(&path);
    assert_eq!(summary.records, 2);
    assert!(summary.skipped.is_empty());
    let found: Vec<(&str, Label, u64)> = records
        .iter()
        .map(|r| (r.text.as_str(), r.label, r.first_position))
        .collect();
    assert_eq!(
        found,
        [
            ("GET /a", Label::Good, 1),
            ("GET /b\ngood,GET /c\n", Label::Bad, 2)
        ]
    );
    assert_postconditions(&records, &summary);
}

#[test]
fn csv_line_ends_of_every_kind_and_blank_lines_give_the_same_rows() {
    let rows = [
        "text,label",
        "GET /a,good",
        "\"GET /b,1\",bad",
        "GET /a,good",
    ];
    let mut frames = Vec::new();
    for (name, line_end, blank) in [
        ("lf.csv", "\n", ""),
        ("crlf.csv", "\r\n", ""),
        ("cr.csv", "\r", ""),
        ("lf-blank.csv", "\n", "\n\n"),
        ("crlf-blank.csv", "\r\n", "\r\n"),
    ] {
        // Blank lines between rows take no position; the last row has no line end.
        let content = rows.join(&format!("{line_end}{blank}"));
        let path = scratch_file(name, content.as_bytes());
        let (logs, summary) = csv().read(&path).unwrap();
        assert_logs_frame(&logs);
        assert_eq!(summary.records, 3, "{name}");
        assert!(summary.skipped.is_empty(), "{name}");
        let found: Vec<(String, Label, u64, u32)> = logs
            .records()
            .map(|r| (r.text, r.label, r.first_position, r.occurrences))
            .collect();
        assert_eq!(
            found,
            [
                ("GET /a".to_string(), Label::Good, 1, 2),
                ("GET /b,1".to_string(), Label::Bad, 2, 1)
            ],
            "{name}"
        );
        frames.push(logs);
    }
    assert!(frames.windows(2).all(|pair| pair[0] == pair[1]));
}

#[test]
fn jsonl_escapes_extra_keys_and_line_ends_are_read_exactly() {
    let content = concat!(
        "\u{feff}",
        // 1: escapes, a surrogate pair, nested values under keys that are not read.
        r#"{"text":"line one\nline two \"quoted\" \\ café 😀\t.","label":"GOOD","group":"gü","extra":{"nested":[1,2,{"a":null}]},"n":1.5e3,"flag":true}"#,
        "\n",
        // 2: another key order, a null group, a padded label, CRLF line end.
        r#"{"group":null,"label":" bad ","text":"GET /b"}"#,
        "\r\n",
        // 3: the text of line 2 again.
        r#"{ "text" : "GET /b" , "label" : "bad" , "other" : "x" }"#,
        "\n",
        // 4: a null label.
        r#"{"text":"tab\there, comma","label":null}"#,
        "\n",
        // 5: an empty group is no group.
        r#"{"text":"GET /c","label":"unknown","group":""}"#,
        "\n",
        // 6: a blank line.
        "   \n",
        // 7: only the text key.
        r#"{"text":"GET /d"}"#,
        "\n",
        // 8: a text that looks like JSON and like a number.
        r#"{"text":"{\"text\":\"inner\"}","label":"bad","group":"42"}"#,
        "\n",
        // 9: a number as group.
        r#"{"text":"GET /e","label":"good","group":42}"#,
        "\n",
        // 10: not ASCII, written out; the last line has no line end.
        r#"{"text":"ünïcödé ☃","label":"good","group":"gü"}"#,
    );
    let path = scratch_file("adversarial.jsonl", content.as_bytes());
    let (records, summary) = jsonl().with_group_column("group").read_records(&path);

    let found: Vec<(&str, Label, Option<&str>, u64, u32)> = records
        .iter()
        .map(|r| {
            (
                r.text.as_str(),
                r.label,
                r.group.as_deref(),
                r.first_position,
                r.occurrences,
            )
        })
        .collect();
    assert_eq!(
        found,
        [
            (
                "line one\nline two \"quoted\" \\ café 😀\t.",
                Label::Good,
                Some("gü"),
                1,
                1
            ),
            ("GET /b", Label::Bad, None, 2, 2),
            ("tab\there, comma", Label::Unknown, None, 4, 1),
            ("GET /c", Label::Unknown, None, 5, 1),
            ("GET /d", Label::Unknown, None, 7, 1),
            ("{\"text\":\"inner\"}", Label::Bad, Some("42"), 8, 1),
            ("ünïcödé ☃", Label::Good, Some("gü"), 10, 1),
        ]
    );
    assert_eq!(summary.records, 10);
    let skipped: Vec<u64> = summary.skipped.iter().map(|s| s.position).collect();
    assert_eq!(skipped, [6, 9]);
    assert!(summary.skipped[1].reason.contains("group is not a string"));
    assert_postconditions(&records, &summary);
    assert_eq!(summary.content_sha256, content_sha256(content.as_bytes()));
}

#[test]
fn lines_keep_their_bytes_whatever_they_contain() {
    let lines = [
        "plain",
        "with,comma and \"quotes\" and 'single'",
        "  leading and trailing  ",
        "tab\tseparated\tfields",
        "ünïcödé ☃ 😀",
        "\"",
        "\"unbalanced",
        "#not a comment",
        "null",
        "a\rb",
        "",
        "ends with a carriage return\r",
        "{\"json\":\"like\"}",
        "plain",
    ];
    for (name, line_end, last_line_end) in [
        ("bytes-lf.log", "\n", "\n"),
        ("bytes-crlf.log", "\r\n", "\r\n"),
        ("bytes-lf-open.log", "\n", ""),
    ] {
        let content = format!("\u{feff}{}{last_line_end}", lines.join(line_end));
        let path = scratch_file(name, content.as_bytes());
        let (records, summary) = LinesAdapter.read_records(&path);

        assert_eq!(summary.records, 14, "{name}");
        let skipped: Vec<u64> = summary.skipped.iter().map(|s| s.position).collect();
        assert_eq!(skipped, [11], "{name}");
        let found: Vec<(&str, u64, u32)> = records
            .iter()
            .map(|r| (r.text.as_str(), r.first_position, r.occurrences))
            .collect();
        // With line feeds as line ends, a carriage return before the line feed is part
        // of the line end; with CRLF line ends it is the last character of the text.
        let text_of = |line: &'static str| match line_end {
            "\n" => line.strip_suffix('\r').unwrap_or(line),
            _ => line,
        };
        let mut expected: Vec<(&str, u64, u32)> = lines
            .iter()
            .enumerate()
            .filter(|(index, _)| ![10, 13].contains(index))
            .map(|(index, line)| (text_of(line), index as u64 + 1, 1))
            .collect();
        expected[0].2 = 2;
        assert_eq!(found, expected, "{name}");
        assert_postconditions(&records, &summary);
        assert_eq!(summary.content_sha256, content_sha256(content.as_bytes()));
    }
}
