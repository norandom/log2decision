//! Edge validation: a missing input path, an unknown or absent column, a CSV without a
//! header, and the labelled format chosen by the file extension.

use super::*;

// --- Edge validation: missing path, unknown columns ----------------------------------------

#[test]
fn a_missing_input_path_names_the_item_and_expected_location() {
    let path = std::env::temp_dir()
        .join(format!("l2d-core-input-test-{}", std::process::id()))
        .join("does-not-exist.csv");
    let adapters: Vec<Box<dyn InputAdapter>> =
        vec![Box::new(LinesAdapter), Box::new(csv()), Box::new(jsonl())];
    for adapter in &adapters {
        match adapter.read(&path) {
            Err(L2dError::Missing { item, expected_at }) => {
                assert!(item.contains("input file"), "{item}");
                assert_eq!(expected_at, path);
            }
            other => panic!("expected Missing, got {other:?}"),
        }
    }
    assert!(!path.exists(), "reading must not create the file");
}

#[test]
fn an_unknown_csv_column_is_invalid_input() {
    let path = scratch_file("columns.csv", b"text,label,group\nGET /a,good,g\n");
    let cases = [
        (csv().with_text_column("message"), "message"),
        (csv().with_label_column("verdict"), "verdict"),
        (csv().with_group_column("route"), "route"),
    ];
    for (adapter, column) in cases {
        match adapter.read(&path) {
            Err(L2dError::InvalidInput { detail }) => {
                assert!(detail.contains(column), "{detail}");
                assert!(detail.contains("column"), "{detail}");
            }
            other => panic!("expected InvalidInput for {column}, got {other:?}"),
        }
    }
}

#[test]
fn a_csv_without_a_header_is_invalid_input() {
    let path = scratch_file("no-header.csv", b"");
    assert!(matches!(
        csv().read(&path),
        Err(L2dError::InvalidInput { .. })
    ));
}

#[test]
fn a_jsonl_column_absent_from_every_record_is_invalid_input() {
    let content =
        "{\"text\":\"GET /a\",\"label\":\"good\"}\n{\"text\":\"GET /b\",\"label\":\"bad\"}\n";
    let path = scratch_file("columns.jsonl", content.as_bytes());
    let cases = [
        (jsonl().with_text_column("message"), "message"),
        (jsonl().with_label_column("verdict"), "verdict"),
        (jsonl().with_group_column("route"), "route"),
    ];
    for (adapter, column) in cases {
        match adapter.read(&path) {
            Err(L2dError::InvalidInput { detail }) => {
                assert!(detail.contains(column), "{detail}");
            }
            other => panic!("expected InvalidInput for {column}, got {other:?}"),
        }
    }
}

#[test]
fn the_labelled_format_follows_the_file_extension() {
    assert_eq!(
        LabelledFormat::from_path(Path::new("data/x.csv")).unwrap(),
        LabelledFormat::Csv
    );
    assert_eq!(
        LabelledFormat::from_path(Path::new("data/x.JSONL")).unwrap(),
        LabelledFormat::Jsonl
    );
    assert_eq!(
        LabelledFormat::from_path(Path::new("data/x.ndjson")).unwrap(),
        LabelledFormat::Jsonl
    );
    assert!(matches!(
        LabelledFormat::from_path(Path::new("data/x.txt")),
        Err(L2dError::InvalidInput { .. })
    ));
}
