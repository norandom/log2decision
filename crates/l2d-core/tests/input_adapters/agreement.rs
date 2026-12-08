//! Agreement between the validation pass and Polars (1.4: no silent drop): a parse that
//! disagrees fails, batches pushed in source order give the frame of one batch, and
//! records the two readers could read differently are skipped or passed on safely.

use super::*;

// --- Agreement between the validation pass and Polars (1.4: no silent drop) --------------

type Row = (u64, &'static str, Label, Option<&'static str>);

/// A batch as an adapter builds it: what the validation pass accepted, and the columns
/// taken from the parse.
fn batch(rows: &[Row]) -> (Accepted, Column, Column, Column) {
    let mut accepted = Accepted::new();
    for (position, text, label, group) in rows {
        accepted.record(*position, row_digest(text, *label, *group), *label);
    }
    let texts: Vec<&str> = rows.iter().map(|row| row.1).collect();
    let labels: Vec<&str> = rows.iter().map(|row| row.2.as_str()).collect();
    let groups: Vec<Option<&str>> = rows.iter().map(|row| row.3).collect();
    (
        accepted,
        Column::new("text".into(), texts),
        Column::new("label".into(), labels),
        Column::new("group".into(), groups),
    )
}

fn strings(values: &[Option<&str>]) -> Column {
    Column::new("parsed".into(), values.to_vec())
}

#[test]
fn a_parse_that_disagrees_with_the_validation_pass_fails_instead_of_returning_a_frame() {
    let rows: [Row; 3] = [
        (1, "GET /a", Label::Good, Some("g1")),
        (2, "GET /b", Label::Bad, None),
        (4, "GET /c", Label::Unknown, Some("g3")),
    ];
    let text = |values: [&'static str; 3]| strings(&values.map(Some));
    let (_, texts, labels, groups) = batch(&rows);

    // (what Polars is made to return, what the failure must mention)
    let cases: Vec<(&str, Column, Column, Column, &str)> = vec![
        (
            "a row was dropped",
            strings(&[Some("GET /a"), Some("GET /c")]),
            strings(&[Some("good"), Some("unknown")]),
            strings(&[Some("g1"), Some("g3")]),
            "2 text rows, the validation pass accepted 3",
        ),
        (
            "a row was added",
            strings(&[
                Some("GET /a"),
                Some("GET /b"),
                Some("GET /b2"),
                Some("GET /c"),
            ]),
            strings(&[Some("good"), Some("bad"), Some("bad"), Some("unknown")]),
            strings(&[Some("g1"), None, None, Some("g3")]),
            "4 text rows, the validation pass accepted 3",
        ),
        (
            "a field boundary moved",
            text(["GET /a", "GET /b,bad", "GET /c"]),
            labels.clone(),
            groups.clone(),
            "position 2",
        ),
        (
            "a text of the same length differs",
            text(["GET /a", "GET /b", "GET /d"]),
            labels.clone(),
            groups.clone(),
            "position 4",
        ),
        (
            "a text is empty",
            strings(&[Some("GET /a"), None, Some("GET /c")]),
            labels.clone(),
            groups.clone(),
            "position 2",
        ),
        (
            "a label differs",
            texts.clone(),
            text(["bad", "bad", "unknown"]),
            groups.clone(),
            "position 1",
        ),
        (
            "a label is not one of the three names",
            texts.clone(),
            text(["good", "bad", "maybe"]),
            groups.clone(),
            "position 4",
        ),
        (
            "a group differs",
            texts.clone(),
            labels.clone(),
            strings(&[Some("g1"), Some(""), Some("g3")]),
            "position 2",
        ),
        (
            "two rows changed places",
            text(["GET /b", "GET /a", "GET /c"]),
            text(["bad", "good", "unknown"]),
            strings(&[None, Some("g1"), Some("g3")]),
            "position 1",
        ),
    ];
    for (what, texts, labels, groups, mention) in cases {
        let (accepted, _, _, _) = batch(&rows);
        let mut dedup = Dedup::new();
        match dedup.push(accepted, texts, labels, groups) {
            Err(L2dError::Runtime { detail }) => {
                assert!(detail.contains("disagree"), "{what}: {detail}");
                assert!(detail.contains(mention), "{what}: {detail}");
            }
            other => panic!("{what}: expected a runtime failure, got {other:?}"),
        }
        // Nothing of the refused batch was kept.
        let (logs, summary) = dedup.finish(Path::new("refused"), b"").unwrap();
        assert!(logs.is_empty(), "{what}");
        assert_eq!(summary.records, 0, "{what}");
    }

    // The same batch with the columns the validation pass expects is accepted.
    let (accepted, texts, labels, groups) = batch(&rows);
    let mut dedup = Dedup::new();
    dedup.push(accepted, texts, labels, groups).unwrap();
    assert_eq!(dedup.label_counts(), (1, 1));
    let (logs, summary) = dedup.finish(Path::new("agreed"), b"").unwrap();
    assert_eq!(logs.len(), 3);
    assert_eq!(summary.records, 3);
}

#[test]
fn batches_pushed_in_source_order_give_the_same_frame_as_one_batch() {
    let rows: [Row; 8] = [
        (1, "GET /x", Label::Good, Some("g1")),
        (2, "GET /y", Label::Bad, None),
        (4, "GET /x", Label::Bad, Some("g9")),
        (5, "GET /z", Label::Unknown, Some("g3")),
        (6, "GET /y", Label::Bad, Some("late")),
        (8, "GET /z", Label::Good, None),
        (9, "GET /w", Label::Unknown, None),
        (10, "GET /x", Label::Unknown, Some("g1")),
    ];
    let read = |sizes: &[usize]| {
        let mut dedup = Dedup::new();
        dedup.skip(3, "unreadable");
        dedup.skip(7, "unreadable");
        let mut rest = &rows[..];
        for size in sizes {
            let (now, later) = rest.split_at(*size);
            let (accepted, texts, labels, groups) = batch(now);
            dedup.push(accepted, texts, labels, groups).unwrap();
            rest = later;
        }
        assert!(rest.is_empty());
        assert_eq!(dedup.label_counts(), (2, 3));
        dedup.finish(Path::new("batches"), b"content").unwrap()
    };

    let (logs, summary) = read(&[8]);
    assert_logs_frame(&logs);
    let expected =
        |text: &str, label, group: Option<&str>, first_position, occurrences| LogRecord {
            text: text.into(),
            label,
            group: group.map(str::to_string),
            first_position,
            occurrences,
        };
    assert_eq!(
        logs.to_records(),
        [
            // Good and bad: a conflict. The first group key is kept.
            expected("GET /x", Label::Unknown, Some("g1"), 1, 3),
            // The first occurrence had no group; a later one does not add it.
            expected("GET /y", Label::Bad, None, 2, 2),
            // An unlabelled occurrence does not conflict with a labelled one.
            expected("GET /z", Label::Good, Some("g3"), 5, 2),
            expected("GET /w", Label::Unknown, None, 9, 1),
        ]
    );
    assert_eq!(summary.records, 10);
    assert_eq!(summary.distinct_texts, 4);
    assert_eq!(summary.label_conflicts, 1);
    assert_eq!(summary.skipped.len(), 2);
    assert_eq!(summary.content_sha256, content_sha256(b"content"));

    let splits: [&[usize]; 7] = [
        &[1, 7],
        &[2, 6],
        &[3, 5],
        &[4, 4],
        &[7, 1],
        &[3, 3, 2],
        &[1, 1, 1, 1, 1, 1, 1, 1],
    ];
    for sizes in splits {
        assert_eq!(
            read(sizes),
            (logs.clone(), summary.clone()),
            "batches of {sizes:?}"
        );
    }
}

// --- Records the two readers could read differently are skipped or passed on safely -------

#[test]
fn jsonl_lines_that_json_readers_disagree_on_are_skipped_not_guessed() {
    let content = concat!(
        r#"{"text":"GET /a","label":"good","group":"g"}"#,
        "\n",
        // 2 to 4: a key that is read occurs twice. Readers differ on which value counts.
        r#"{"text":"GET /e","label":"good","text":"GET /f"}"#,
        "\n",
        r#"{"text":"GET /e","label":"good","label":"bad"}"#,
        "\n",
        r#"{"text":"GET /e","group":"a","group":"b"}"#,
        "\n",
        // 5: a key that is not read occurs twice; that changes nothing.
        r#"{"text":"GET /b","label":"bad","other":1,"other":2}"#,
        "\n",
        // 6: an integer beyond 64 bits under a key that is not read. Polars refuses the
        // line; it is reported, and the lines around it are still read.
        r#"{"text":"GET /c","label":"bad","n":123456789012345678901234567890}"#,
        "\n",
        // 7: deeply nested values under a key that is not read.
        r#"{"text":"GET /d","label":"good","n":[[[{"a":{"b":[1,"x",null,true,1e308]}}]]]}"#,
        "\n",
        // 8: a NUL character in the text.
        r#"{"text":"a\u0000b","label":"good"}"#,
        "\n",
    );
    let path = scratch_file("disagree.jsonl", content.as_bytes());
    let (records, summary) = jsonl().with_group_column("group").read_records(&path);

    let found: Vec<(&str, Label, Option<&str>, u64)> = records
        .iter()
        .map(|r| {
            (
                r.text.as_str(),
                r.label,
                r.group.as_deref(),
                r.first_position,
            )
        })
        .collect();
    assert_eq!(
        found,
        [
            ("GET /a", Label::Good, Some("g"), 1),
            ("GET /b", Label::Bad, None, 5),
            ("GET /d", Label::Good, None, 7),
            ("a\0b", Label::Good, None, 8),
        ]
    );
    assert_eq!(summary.records, 8);
    let skipped: Vec<(u64, &str)> = summary
        .skipped
        .iter()
        .map(|s| (s.position, s.reason.as_str()))
        .collect();
    assert_eq!(skipped.len(), 4, "{skipped:?}");
    assert_eq!(skipped[0], (2, "key 'text' occurs more than once"));
    assert_eq!(skipped[1], (3, "key 'label' occurs more than once"));
    assert_eq!(skipped[2], (4, "key 'group' occurs more than once"));
    assert_eq!(
        skipped[3].0, 6,
        "skipped records are reported in source order"
    );
    assert!(
        skipped[3].1.contains("cannot be read by Polars"),
        "{}",
        skipped[3].1
    );
    assert_postconditions(&records, &summary);
}

#[test]
fn csv_bytes_that_are_not_text_fail_only_the_rows_that_use_them() {
    let content: &[u8] = b"text,label,other\n\
        GET /a,good,caf\xe9\n\
        GET /b,bad,ok\n\
        bad\xfftext,good,x\n\
        GET /c,go\xffod,x\n\
        GET /d,good,\"a\x00b,\xfe\"\n\
        a\x00b,bad,\n";
    let path = scratch_file("bytes.csv", content);
    let (records, summary) = csv().read_records(&path);

    let found: Vec<(&str, Label, u64)> = records
        .iter()
        .map(|r| (r.text.as_str(), r.label, r.first_position))
        .collect();
    assert_eq!(
        found,
        [
            // Row 1 holds a byte that is not UTF-8 in a column that is not read.
            ("GET /a", Label::Good, 1),
            ("GET /b", Label::Bad, 2),
            ("GET /d", Label::Good, 5),
            ("a\0b", Label::Bad, 6),
        ]
    );
    let skipped: Vec<u64> = summary.skipped.iter().map(|s| s.position).collect();
    assert_eq!(skipped, [3, 4]);
    assert!(
        summary.skipped[0]
            .reason
            .contains("text is not valid UTF-8")
    );
    assert!(
        summary.skipped[1]
            .reason
            .contains("label is not valid UTF-8")
    );
    assert_postconditions(&records, &summary);
}

#[test]
fn one_csv_column_may_serve_as_text_and_group() {
    let path = scratch_file("same-column.csv", b"text,label\nGET /a,good\nGET /a,bad\n");
    let (records, summary) = csv().with_group_column("text").read_records(&path);
    assert_eq!(records.len(), 1);
    assert_eq!(records[0].group.as_deref(), Some("GET /a"));
    assert_eq!(records[0].label, Label::Unknown);
    assert_eq!(summary.label_conflicts, 1);
}

#[test]
fn lines_may_be_long_and_hold_control_characters() {
    let long = "x".repeat(2_000_000);
    let content = format!("{long}\na\0b\n\u{1}\u{2}\u{7f}\n{long}\nshort\n");
    let path = scratch_file("long.log", content.as_bytes());
    let (records, summary) = LinesAdapter.read_records(&path);
    assert_eq!(summary.records, 5);
    assert!(summary.skipped.is_empty());
    let found: Vec<(&str, u64, u32)> = records
        .iter()
        .map(|r| (r.text.as_str(), r.first_position, r.occurrences))
        .collect();
    assert_eq!(
        found,
        [
            (long.as_str(), 1, 2),
            ("a\0b", 2, 1),
            ("\u{1}\u{2}\u{7f}", 3, 1),
            ("short", 5, 1)
        ]
    );
}
