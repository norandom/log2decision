//! Check the scored rows and work
//! directories of archive runs.

use super::*;

#[test]
fn scoring_an_archive_writes_one_row_per_distinct_log_into_parts() {
    let scratch = Scratch::new("score");
    let path = scratch.write("sample.zip", &sample());
    let document = scratch.score(&path, "run", &[]);
    let run = scratch.path("run");

    assert_eq!(document["command"], "baseline score");
    assert_eq!(document["input"]["adapter"], "zip");
    assert_eq!(document["input"]["records"], 7);
    assert_eq!(document["input"]["distinct_texts"], 4);
    assert_eq!(document["input"]["entries_read"], 2);
    assert_eq!(document["scored"], 4);
    let parts = &document["parts"];
    assert_eq!(parts["directory"], run.to_string_lossy().as_ref());
    assert_eq!(
        parts["manifest"],
        run.join("manifest.json").to_string_lossy().as_ref()
    );
    assert_eq!(parts["rows"], 4);
    assert_eq!(parts["deduplication"]["on_disk"], false);
    assert!(document["memory"].is_object());

    // One row per distinct log, in order of first occurrence, with where it was first
    // seen and how often it occurred in the archive.
    let rows = scored(&run);
    let seen: Vec<(&str, u32, u64, u32)> = rows
        .iter()
        .map(|row| (row.text.as_str(), row.entry, row.line, row.occurrences))
        .collect();
    assert_eq!(
        seen,
        [
            ("GET /a 200", 1, 1, 3),
            ("GET /c 404", 1, 4, 1),
            ("GET /b 200", 2, 1, 1),
            ("GET /page/3?id=1%27%20OR%201=1-- 500", 2, 3, 1),
        ]
    );
    assert!(rows[3].ratio > rows[0].ratio, "{rows:?}");

    // The ratios are those the same baseline gives the same texts read from a file.
    let lines: String = rows.iter().map(|row| format!("{}\n", row.text)).collect();
    let plain = scratch.write("distinct.log", lines.as_bytes());
    let reference = scratch.json(&["baseline", "score", "--input", &plain, "--baseline", "web"]);
    let reference = reference["scores"].as_array().unwrap();
    assert_eq!(reference.len(), rows.len());
    for (row, expected) in rows.iter().zip(reference) {
        assert_eq!(expected["text"], row.text.as_str());
        assert_eq!(expected["ratio"].as_f64().unwrap() as f32, row.ratio);
        assert_eq!(expected["no_features"], row.no_features);
    }

    // The rows printed are the first rows of the parts.
    let printed = document["scores"].as_array().unwrap();
    assert_eq!(printed.len(), 4);
    for (row, shown) in rows.iter().zip(printed) {
        assert_eq!(shown["row"], row.row);
        assert_eq!(shown["text"], row.text.as_str());
        assert_eq!(
            shown["entry"],
            ["", "logs/access.log", "logs/access.log.1.gz"][row.entry as usize]
        );
        assert_eq!(shown["line"], row.line);
        assert_eq!(shown["ratio"].as_f64().unwrap() as f32, row.ratio);
    }

    // The manifest records the archive, its hash and every entry (requirement 13.13).
    let manifest = manifest(&run);
    assert_eq!(manifest["command"], "baseline score");
    assert_eq!(manifest["scorer"]["name"], "web");
    assert_eq!(manifest["input"]["source_path"], path.as_str());
    assert_eq!(
        manifest["input"]["content_sha256"],
        document["input"]["content_sha256"]
    );
    assert_eq!(manifest["input"]["records"], 7);
    assert_eq!(manifest["input"]["skipped_count"], 1);
    let entries = manifest["input"]["entries"].as_array().unwrap();
    assert_eq!(entries.len(), 4);
    assert_eq!(entries[1]["path"], "logs/access.log");
    assert_eq!(entries[1]["records"], 4);
    assert_eq!(entries[3]["skipped"], "not_text");
    assert_eq!(
        table(&manifest, "scores")["rows_sha256"],
        parts["tables"][0]["rows_sha256"]
    );

    // The text output says where the parts are.
    let text = scratch.text(&[
        "baseline",
        "score",
        "--input",
        &path,
        "--baseline",
        "web",
        "--work-dir",
        &scratch.arg("run-text"),
        "--limit",
        "2",
    ]);
    assert!(text.contains("  records read: 7 (1 skipped)\n"), "{text}");
    assert!(text.contains("  ... 2 more"), "{text}");
    assert!(
        text.contains(&format!(
            "result parts: {}\n",
            scratch.path("run-text").display()
        )),
        "{text}"
    );
    assert!(text.contains("  scores: 4 rows in 1 part"), "{text}");
    assert_eq!(scored(&scratch.path("run-text")), rows);
}

#[test]
fn without_a_work_directory_the_parts_go_below_the_projects_work_directory() {
    let scratch = Scratch::new("default");
    let path = scratch.write("sample.zip", &sample());
    let document = scratch.json(&["baseline", "score", "--input", &path, "--baseline", "web"]);
    let work = scratch.path("project").join("work");
    let runs = names(&work);
    assert_eq!(runs.len(), 1, "{runs:?}");
    let run = &runs[0];
    // baseline-score-<date>T<time>Z
    let stamp = run.strip_prefix("baseline-score-").expect(run);
    assert_eq!(stamp.len(), 16, "{run}");
    assert!(
        stamp.bytes().enumerate().all(|(at, byte)| match at {
            8 => byte == b'T',
            15 => byte == b'Z',
            _ => byte.is_ascii_digit(),
        }),
        "{run}"
    );
    let directory = document["parts"]["directory"].as_str().unwrap();
    assert!(
        Path::new(directory).ends_with(Path::new("work").join(run)),
        "{directory}"
    );
    assert_eq!(scored(&work.join(run)).len(), 4);
}

#[test]
fn a_work_directory_in_use_and_options_for_archives_on_other_inputs_are_refused() {
    let scratch = Scratch::new("refused");
    let path = scratch.write("sample.zip", &sample());
    std::fs::create_dir_all(scratch.path("used")).unwrap();
    let kept = scratch.write("used/notes.txt", b"mine");
    let line = scratch.fails(
        &[
            "baseline",
            "score",
            "--input",
            &path,
            "--baseline",
            "web",
            "--work-dir",
            &scratch.arg("used"),
        ],
        4,
    );
    assert!(line.contains("not an empty directory"), "{line}");
    assert_eq!(std::fs::read(&kept).unwrap(), b"mine");
    assert_eq!(names(&scratch.path("used")), ["notes.txt"]);

    let plain = scratch.write("plain.log", b"GET /a 200\n");
    for option in [
        &["--work-dir", "somewhere"][..],
        &["--entry", "*.log"][..],
        &["--max-record-bytes", "1KB"][..],
    ] {
        let mut args = vec!["baseline", "score", "--input", &plain, "--baseline", "web"];
        args.extend_from_slice(option);
        let line = scratch.fails(&args, 2);
        assert!(line.contains(option[0]), "{line}");
        assert!(line.contains("zip archives"), "{line}");
    }
    assert!(!scratch.path("project").join("work").exists());
    assert!(!Path::new("somewhere").exists());

    // An entry pattern selects what is scored.
    let document = scratch.score(&path, "pattern", &[]);
    assert_eq!(document["scored"], 4);
    let work = scratch.arg("pattern-2");
    let document = scratch.json(&[
        "baseline",
        "score",
        "--input",
        &path,
        "--baseline",
        "web",
        "--work-dir",
        &work,
        "--entry",
        "*.log",
    ]);
    assert_eq!(document["scored"], 2);
    assert_eq!(document["input"]["entries_not_read"]["no_pattern_match"], 3);
}

/// On request: checks the parts of a finished run against its manifest, for a run too
/// large to read into memory at once. `L2D_PARTS_DIR` names the work directory.
///
/// ```text
/// $env:L2D_PARTS_DIR = "D:\BuildArtifacts\log2decision\task-1.17\work\ait-all-512MB"
/// cargo test --release -j 4 -p l2d-cli --test archive_parts -- --ignored --nocapture
/// ```
///
/// Checked: every part has the rows, bytes and SHA-256 the manifest states; the rows
/// are numbered from 0 without a gap; no text occurs twice (by the first 128 bits of
/// its SHA-256); there is one occurrence count per row, none of them 0, and they add
/// up to the records read less the skipped ones.
#[test]
#[ignore = "on request: reads the parts of a run named by L2D_PARTS_DIR; run in release"]
fn the_parts_of_a_run_hold_one_row_per_distinct_log() {
    use sha2::{Digest, Sha256};
    use std::collections::HashSet;

    let dir = PathBuf::from(std::env::var_os("L2D_PARTS_DIR").expect("L2D_PARTS_DIR is set"));
    let manifest = manifest(&dir);
    let part_frames = |name: &str| {
        let dir = dir.clone();
        table(&manifest, name)["parts"]
            .as_array()
            .unwrap()
            .iter()
            .map(move |part| {
                let path = dir.join(part["file"].as_str().unwrap());
                let bytes = std::fs::read(&path).unwrap();
                assert_eq!(part["bytes"], bytes.len() as u64, "{}", path.display());
                let hash: String = Sha256::digest(&bytes)
                    .iter()
                    .map(|byte| format!("{byte:02x}"))
                    .collect();
                assert_eq!(part["sha256"], hash.as_str(), "{}", path.display());
                let frame = read_part(&path).unwrap();
                assert_eq!(part["rows"], frame.height() as u64, "{}", path.display());
                frame
            })
    };

    let mut seen: HashSet<[u8; 16]> = HashSet::new();
    let (mut rows, mut text_bytes) = (0u64, 0u64);
    for frame in part_frames("scores") {
        let row = frame.column("row").and_then(Column::u64).unwrap();
        let text = frame.column("text").and_then(Column::str).unwrap();
        for (row, text) in row.iter().zip(text.iter()) {
            assert_eq!(row, Some(rows));
            let text = text.expect("a row has a text");
            let mut key = [0u8; 16];
            key.copy_from_slice(&Sha256::digest(text.as_bytes())[..16]);
            assert!(seen.insert(key), "row {rows} repeats the text {text:?}");
            rows += 1;
            text_bytes += text.len() as u64;
        }
    }
    let (mut counted, mut occurrences) = (0u64, 0u64);
    for frame in part_frames("occurrences") {
        let row = frame.column("row").and_then(Column::u64).unwrap();
        let count = frame.column("occurrences").and_then(Column::u32).unwrap();
        for (row, count) in row.iter().zip(count.iter()) {
            assert_eq!(row, Some(counted));
            let count = count.expect("a row has a count");
            assert!(count > 0, "row {counted} has no occurrence");
            counted += 1;
            occurrences += u64::from(count);
        }
    }
    let input = &manifest["input"];
    eprintln!(
        "{}: {rows} rows with {text_bytes} bytes of text, all distinct; {counted} counts that \
         add up to {occurrences}; the manifest states {} rows, {} distinct texts, {} records, \
         {} skipped",
        dir.display(),
        manifest["rows"],
        input["distinct_texts"],
        input["records"],
        input["skipped_count"]
    );
    assert_eq!(manifest["rows"], rows);
    assert_eq!(input["distinct_texts"], rows);
    assert_eq!(counted, rows);
    assert_eq!(
        occurrences,
        input["records"].as_u64().unwrap() - input["skipped_count"].as_u64().unwrap()
    );
}

#[test]
fn a_damaged_entry_fails_the_command_after_the_parts_are_written() {
    let scratch = Scratch::new("damaged");
    let mut bytes = archive(&[
        ("a.log", b"first\n"),
        (
            "broken.log",
            "a line that is repeated\n".repeat(50).as_bytes(),
        ),
        ("z.log", b"last\n"),
    ]);
    // Break the deflate stream of the second entry: its data follows its name.
    let name_at = bytes
        .windows(b"broken.log".len())
        .position(|window| window == b"broken.log")
        .unwrap();
    for byte in &mut bytes[name_at + 10..name_at + 14] {
        *byte = 0xff;
    }
    let path = scratch.write("damaged.zip", &bytes);
    let work = scratch.arg("run");
    let output = scratch.run(&[
        "--json",
        "baseline",
        "score",
        "--input",
        &path,
        "--baseline",
        "web",
        "--work-dir",
        &work,
    ]);
    assert_eq!(output.status.code(), Some(2), "{}", stderr(&output));
    let out = stdout(&output);
    let lines: Vec<&str> = out.lines().collect();
    assert_eq!(lines.len(), 2, "{out}");
    let report: Value = serde_json::from_str(lines[0]).unwrap();
    assert_eq!(report["scored"], 2);
    assert_eq!(report["input"]["entries_not_read"]["damaged"], 1);
    let envelope: Value = serde_json::from_str(lines[1]).unwrap();
    assert_eq!(envelope["error"]["exit_code"], 2);

    let rows = scored(&scratch.path("run"));
    let texts: Vec<&str> = rows.iter().map(|row| row.text.as_str()).collect();
    assert_eq!(texts, ["first", "last"]);
    let manifest = manifest(&scratch.path("run"));
    assert!(manifest["input"]["entries"][1]["skipped"]["damaged"].is_string());
}
