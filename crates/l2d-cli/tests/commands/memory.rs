//! Check memory shares, limits
//! and option refusals.

use super::*;

// --- Memory options (requirement 12.2, owner decision on the shares) ------------------------

#[test]
fn the_memory_shares_and_the_limit_are_applied_and_reported() {
    let project = Project::new("memory");
    let fixture = fixture_path().to_string_lossy().into_owned();
    let ingest = |options: &[&str]| {
        let mut args = options.to_vec();
        args.extend_from_slice(&["ingest", "--input", &fixture, "--group-column", "group"]);
        project.json(&args)
    };

    let value = ingest(&["--memory-share", "0.25", "--reserve-share", "0.125"]);
    let memory = &value["memory"];
    let free = count(&memory["free_bytes"]) as f64;
    assert_eq!(memory["limit_share"], 0.25);
    assert_eq!(memory["reserve_share"], 0.125);
    assert_eq!(count(&memory["limit_bytes"]), (free * 0.25) as u64);
    assert_eq!(count(&memory["reserve_bytes"]), (free * 0.125) as u64);
    assert_eq!(memory["limit_set_by_analyst"], false);

    let value = ingest(&["--memory-limit", "64MB"]);
    assert_eq!(value["memory"]["limit_bytes"], 64 * 1024 * 1024);
    assert_eq!(value["memory"]["limit_set_by_analyst"], true);
    assert!(value["memory"]["limit_share"].is_null());

    // The analyst's batch size is used and reported, and the result is the same (12.6).
    let default = ingest(&[]);
    let small = ingest(&["--batch-rows", "16"]);
    let batches = &small["memory"]["operations"][0]["batches"];
    assert_eq!(batches["batch_rows"], 16);
    assert_eq!(batches["max_rows_used"], 16);
    assert_eq!(batches["overridden"], true);
    assert_eq!(small["input"], default["input"]);
    let text = project.text(&[
        "--batch-rows",
        "16",
        "ingest",
        "--input",
        &fixture,
        "--group-column",
        "group",
    ]);
    assert!(
        text.contains("200 records in batches of at most 16 rows (set by the analyst)"),
        "{text}"
    );
    assert_eq!(small["memory"]["operations"][0]["rows"], 200);
}

#[test]
fn shares_outside_zero_to_one_and_a_reserve_that_leaves_nothing_are_rejected() {
    let project = Project::new("shares");
    let fixture = fixture_path().to_string_lossy().into_owned();
    for option in ["--memory-share", "--reserve-share"] {
        for value in ["0", "1", "1.5", "-0.1", "abc", "NaN", "inf", "50%", ""] {
            let line = project.fails(
                &["ingest", "--input", &fixture, &format!("{option}={value}")],
                2,
            );
            assert!(line.starts_with("error: invalid input: "), "{line}");
            assert!(line.contains(option), "{option}={value}: {line}");
        }
    }
    // A reserve of nearly all the free memory leaves nothing the tool could use.
    let line = project.fails(
        &[
            "ingest",
            "--input",
            &fixture,
            "--reserve-share",
            "0.9999999",
        ],
        2,
    );
    assert!(line.contains("--reserve-share"), "{line}");
    assert!(line.contains("leaves"), "{line}");

    // A share and a limit together: the share would mean nothing.
    let line = project.fails(
        &[
            "ingest",
            "--input",
            &fixture,
            "--memory-share",
            "0.3",
            "--memory-limit",
            "1GB",
        ],
        2,
    );
    assert!(
        line.contains("--memory-share") || line.contains("--memory-limit"),
        "{line}"
    );

    // A limit the tool itself uses up, and one that leaves nothing for a batch, say so
    // before anything is read.
    let line = project.fails(
        &["ingest", "--input", &fixture, "--memory-limit", "32MB"],
        2,
    );
    assert!(
        line.contains("--memory-limit") || line.contains("memory limit"),
        "{line}"
    );
    for limit in ["33MB", "35MB", "36MB", "37000KB"] {
        let line = project.fails(&["ingest", "--input", &fixture, "--memory-limit", limit], 2);
        assert!(line.contains("nothing for a batch"), "{limit}: {line}");
        assert!(!line.contains("larger than 1 B"), "{line}");
    }
    let value = project.json(&["ingest", "--input", &fixture, "--memory-limit", "37200KB"]);
    assert_eq!(value["input"]["records"], 200);

    // The options are on every command, stubs included.
    for command in [&["shift"][..], &["store", "add"][..], &["triage"][..]] {
        let mut args = command.to_vec();
        args.push("--help");
        let help = project.text(&args);
        for option in ["--memory-share <SHARE>", "--reserve-share <SHARE>"] {
            assert!(
                help.contains(option),
                "{option} missing in l2d {command:?} --help"
            );
        }
    }
}
