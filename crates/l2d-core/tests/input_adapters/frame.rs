//! The logs frame (design "Data frames"): its documented schema and first-occurrence
//! order, row views and frame converted into each other, frames that are not logs
//! frames, and repeated reads that give equal frames and summaries.

use super::*;

// --- The logs frame: schema, row order, row views (design "Data frames") -----------------

#[test]
fn fixture_frame_has_the_documented_schema_and_first_occurrence_order() {
    let path = fixture_path();
    let (logs, summary) = csv().with_group_column("group").read(&path).unwrap();
    assert_logs_frame(&logs);

    let frame = logs.frame();
    assert_eq!(frame.shape(), (169, 5));
    assert_eq!(frame.column("group").unwrap().null_count(), 0);
    assert_eq!(summary.distinct_texts, 169);

    // Counts taken from the frame itself, not from the row views.
    let occurrences = frame.column("occurrences").unwrap().u32().unwrap();
    assert_eq!(
        occurrences.into_no_null_iter().map(u64::from).sum::<u64>(),
        199
    );
    let labels = frame.column("label").unwrap().str().unwrap();
    let count = |name: &str| labels.into_no_null_iter().filter(|l| *l == name).count();
    assert_eq!((count("good"), count("bad"), count("unknown")), (96, 72, 1));
    assert_eq!(
        frame
            .column("first_position")
            .unwrap()
            .u64()
            .unwrap()
            .get(0),
        Some(1)
    );

    // Row for row what a plain pass without Polars gives, in the same order.
    let (reference, skipped) =
        reference_csv(&std::fs::read(&path).unwrap(), "text", "label", "group");
    assert_eq!(logs.to_records(), reference);
    assert_eq!(skipped, [121]);
}

#[test]
fn row_views_and_frame_convert_into_each_other() {
    let records = vec![
        LogRecord {
            text: "GET /a".into(),
            label: Label::Good,
            group: Some("/a".into()),
            first_position: 1,
            occurrences: 2,
        },
        LogRecord {
            text: "two\nlines".into(),
            label: Label::Unknown,
            group: None,
            first_position: 3,
            occurrences: 1,
        },
        LogRecord {
            text: "GET /b".into(),
            label: Label::Bad,
            group: Some("/b".into()),
            first_position: 7,
            occurrences: u32::MAX,
        },
    ];
    let logs = LogsFrame::from_records(&records).unwrap();
    assert_logs_frame(&logs);
    assert_eq!(logs.len(), 3);
    assert!(!logs.is_empty());
    assert_eq!(logs.to_records(), records);
    assert_eq!(logs.records().nth(1).unwrap(), records[1]);
    assert_eq!(logs.frame().column("group").unwrap().null_count(), 1);

    // The same rows in another order are another frame.
    let mut reordered = records.clone();
    reordered.swap(0, 2);
    assert_ne!(LogsFrame::from_records(&reordered).unwrap(), logs);

    let empty = LogsFrame::empty();
    assert_logs_frame(&empty);
    assert!(empty.is_empty());
    assert!(empty.to_records().is_empty());
    assert_eq!(LogsFrame::from_records(&[]).unwrap(), empty);
    assert_eq!(LogsFrame::new(logs.clone().into_frame()).unwrap(), logs);
}

#[test]
fn a_frame_with_another_schema_or_content_is_not_a_logs_frame() {
    let good = LogsFrame::from_records(&[LogRecord {
        text: "GET /a".into(),
        label: Label::Good,
        group: Some("/a".into()),
        first_position: 1,
        occurrences: 1,
    }])
    .unwrap()
    .into_frame();
    let replaced = |column: Column| {
        let mut frame = good.clone();
        frame.with_column(column).unwrap();
        frame
    };
    let cases: Vec<(&str, DataFrame)> = vec![
        ("a missing column", good.drop("occurrences").unwrap()),
        (
            "another column order",
            good.select(["label", "text", "group", "first_position", "occurrences"])
                .unwrap(),
        ),
        ("another column name", {
            let mut frame = good.clone();
            frame.rename("group", "endpoint".into()).unwrap();
            frame
        }),
        (
            "another type",
            replaced(Column::new("occurrences".into(), vec![1u64])),
        ),
        (
            "an extra column",
            replaced(Column::new("score".into(), vec![0.5f64])),
        ),
        (
            "a label outside good, bad and unknown",
            replaced(Column::new("label".into(), vec!["Good"])),
        ),
        (
            "a null text",
            replaced(Column::new("text".into(), vec![None::<&str>])),
        ),
        (
            "a null label",
            replaced(Column::new("label".into(), vec![None::<&str>])),
        ),
    ];
    for (what, frame) in cases {
        match LogsFrame::new(frame) {
            Err(L2dError::Runtime { detail }) => {
                assert!(detail.contains("not a logs frame"), "{what}: {detail}")
            }
            other => panic!("{what}: expected a runtime failure, got {other:?}"),
        }
    }
    // A null group is allowed.
    let no_group = replaced(Column::new("group".into(), vec![None::<&str>]));
    assert_eq!(
        LogsFrame::new(no_group).unwrap().to_records()[0].group,
        None
    );
}

// --- Determinism: repeated reads give equal frames ----------------------------------------

#[test]
fn repeated_reads_give_equal_frames_and_summaries() {
    // Enough rows and repeats for Polars to split the work over its threads.
    let mut content = String::from("text,label,group\n");
    for index in 0..20_000u32 {
        let text = index % 7_919;
        let label = if text % 3 == 0 { "bad" } else { "good" };
        content.push_str(&format!(
            "\"GET /item?id={text},{}\",{label},/group/{}\n",
            index % 5,
            text % 97
        ));
    }
    let path = scratch_file("repeat.csv", content.as_bytes());
    let adapter = csv().with_group_column("group");
    let first = adapter.read(&path).unwrap();
    assert_logs_frame(&first.0);
    assert_eq!(first.1.records, 20_000);
    let (reference, _) = reference_csv(content.as_bytes(), "text", "label", "group");
    assert_eq!(first.0.to_records(), reference);
    for _ in 0..5 {
        assert_eq!(adapter.read(&path).unwrap(), first);
    }

    let lines = scratch_file("repeat.log", content.as_bytes());
    let first = LinesAdapter.read(&lines).unwrap();
    assert_eq!(first.1.records, 20_001);
    for _ in 0..3 {
        assert_eq!(LinesAdapter.read(&lines).unwrap(), first);
    }
}
