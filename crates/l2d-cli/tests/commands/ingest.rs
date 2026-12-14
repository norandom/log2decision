//! Check fixture ingestion and
//! input path resolution.

use super::*;

// --- l2d ingest ----------------------------------------------------------------------------

#[test]
fn ingesting_the_fixture_displays_the_summary() {
    let project = Project::new("ingest");
    let fixture = fixture_path().to_string_lossy().into_owned();
    let args = ["ingest", "--input", &fixture, "--group-column", "group"];

    let text = project.text(&args);
    for expected in [
        "records read: 200 (1 skipped)",
        "distinct texts: 169 (96 good, 72 bad, 1 unknown)",
        "texts with conflicting labels: 1",
        "group keys: 8",
        "content SHA-256: 25156ef523229c5933659f205ec3ffe3c12c28e9500071bfd0ec32efcef8f0a6",
        "position 121:",
        "adapter: csv",
        "memory: free memory ",
        "memory limit ",
        "reserve ",
        "reading the input: 200 records in batches of at most ",
        " rows (chosen from the free memory)",
        "the batch size did not change",
    ] {
        assert!(text.contains(expected), "`{expected}` missing in:\n{text}");
    }
    assert!(!text.contains("lines"), "records are not lines:\n{text}");

    let value = project.json(&args);
    assert_eq!(value["command"], "ingest");
    let input = &value["input"];
    assert_eq!(input["adapter"], "csv");
    assert_eq!(input["records"], 200);
    assert_eq!(input["distinct_texts"], 169);
    assert_eq!(input["label_conflicts"], 1);
    assert_eq!(input["skipped_count"], 1);
    assert_eq!(input["skipped"][0]["position"], 121);
    assert!(input["skipped"][0]["reason"].is_string());
    assert_eq!(input["labels"]["good"], 96);
    assert_eq!(input["labels"]["bad"], 72);
    assert_eq!(input["labels"]["unknown"], 1);
    assert_eq!(input["group_keys"], 8);
    assert_eq!(
        input["content_sha256"],
        "25156ef523229c5933659f205ec3ffe3c12c28e9500071bfd0ec32efcef8f0a6"
    );
    assert!(
        input["source_path"]
            .as_str()
            .unwrap()
            .ends_with("mini-labelled.csv")
    );

    // Requirement 12.3 and 12.8: what was observed, applied and used.
    let memory = &value["memory"];
    let free = count(&memory["free_bytes"]);
    let limit = count(&memory["limit_bytes"]);
    assert!(free > 0 && limit > 0 && limit <= free);
    assert!(count(&memory["reserve_bytes"]) > 0);
    assert_eq!(memory["limit_set_by_analyst"], false);
    assert_eq!(memory["limit_share"], 0.5);
    assert_eq!(memory["reserve_share"], 0.25);
    let read = &memory["operations"][0];
    assert_eq!(read["operation"], "read");
    assert_eq!(read["batches"]["free_bytes"], free);
    assert_eq!(read["batches"]["limit_bytes"], limit);
    assert!(count(&read["batches"]["batch_rows"]) >= 200);
    assert!(count(&read["batches"]["min_rows_used"]) > 0);
    assert_eq!(
        read["batches"]["min_rows_used"],
        read["batches"]["max_rows_used"]
    );
    assert!(read["batches"]["changes"].as_array().unwrap().is_empty());

    // Nothing is written by reading.
    assert!(files_below(&project.project()).is_empty());
}

#[test]
fn an_input_is_read_from_the_path_given_or_from_the_data_directory() {
    let project = Project::new("data-dir");
    let data = project.project().join("data").join("mini");
    std::fs::create_dir_all(&data).unwrap();
    std::fs::copy(fixture_path(), data.join("logs.csv")).unwrap();
    let value = project.json(&["ingest", "--input", "mini/logs.csv"]);
    assert_eq!(value["input"]["records"], 200);
    assert_eq!(value["input"]["group_keys"], 0, "no group column was named");

    // A plain text file: one log per line, unlabelled, positions are line numbers.
    let lines = project.write(
        "plain.log",
        &[
            "GET /a".to_string(),
            String::new(),
            "GET /b".to_string(),
            "GET /a".to_string(),
        ],
    );
    let value = project.json(&["ingest", "--input", &lines.to_string_lossy()]);
    assert_eq!(value["input"]["adapter"], "lines");
    assert_eq!(value["input"]["records"], 4);
    assert_eq!(value["input"]["distinct_texts"], 2);
    assert_eq!(value["input"]["labels"]["unknown"], 2);
    assert_eq!(value["input"]["skipped"][0]["position"], 2);

    // Requirement 10.5: what is missing, and where it was expected.
    let line = project.fails(&["ingest", "--input", "mini/absent.csv"], 3);
    assert!(
        line.contains("mini/absent.csv") || line.contains("mini\\absent.csv"),
        "{line}"
    );
    let expected = project.project().join("data");
    assert!(
        line.contains(&*expected.file_name().unwrap().to_string_lossy())
            && line.contains("expected at"),
        "{line}"
    );
    let absolute = project.arg("absent.csv");
    let line = project.fails(&["ingest", "--input", &absolute], 3);
    assert!(line.contains(&absolute), "{line}");

    // Analyst errors: exit code 2, naming the option.
    let fixture = fixture_path().to_string_lossy().into_owned();
    for (args, named) in [
        (
            &["ingest", "--input", &fixture, "--adapter", "xml"][..],
            "--adapter",
        ),
        (&["ingest"][..], "--input"),
        (
            &[
                "ingest",
                "--input",
                &fixture,
                "--adapter",
                "lines",
                "--group-column",
                "g",
            ][..],
            "--group-column",
        ),
        (
            &["ingest", "--input", &fixture, "--group-column", "nope"][..],
            "nope",
        ),
        (
            &[
                "ingest",
                "--input",
                &fixture,
                "--no-labels",
                "--label-column",
                "label",
            ][..],
            "--no-labels",
        ),
    ] {
        let line = project.fails(args, 2);
        assert!(line.starts_with("error: invalid input: "), "{line}");
        assert!(line.contains(named), "{}: {line}", args.join(" "));
    }
    let value = project.json(&["ingest", "--input", &fixture, "--no-labels"]);
    assert_eq!(value["input"]["labels"]["unknown"], 169);

    // A project directory that does not exist is named.
    let output = Command::new(env!("CARGO_BIN_EXE_l2d"))
        .args(["--project"])
        .arg(project.root.join("no-such-project"))
        .args(["ingest", "--input", &fixture])
        .output()
        .unwrap();
    assert_eq!(output.status.code(), Some(3));
    assert!(
        stderr(&output).contains("no-such-project"),
        "{}",
        stderr(&output)
    );
}
