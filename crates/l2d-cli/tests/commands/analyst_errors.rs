//! Check output, memory, input and saved-model
//! regressions from the first review.

use super::*;

// --- Remediation of the first review -------------------------------------------------------

/// Runs `l2d` with `args`, reads `keep` bytes of its standard output, closes the pipe
/// and returns the exit code and what was written to standard error.
fn closing_the_pipe_early(project: &Project, args: &[&str], keep: usize) -> (Option<i32>, String) {
    use std::io::Read;
    use std::process::Stdio;

    let mut child = Command::new(env!("CARGO_BIN_EXE_l2d"))
        .arg("--project")
        .arg(project.project())
        .args(args)
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("the l2d binary runs");
    let mut out = child.stdout.take().unwrap();
    let mut start = vec![0_u8; keep];
    out.read_exact(&mut start)
        .expect("the output is longer than what is kept");
    drop(out);
    let mut err = String::new();
    child
        .stderr
        .take()
        .unwrap()
        .read_to_string(&mut err)
        .unwrap();
    (child.wait().unwrap().code(), err)
}

#[test]
fn a_reader_that_closes_the_output_early_gets_exit_5_and_one_line() {
    let project = Project::new("closed-pipe");
    project.fit();
    // 20,000 logs: several megabytes of output in either form, far more than a pipe holds.
    let many: Vec<String> = (0..20_000)
        .map(|index| format!("GET /tienda1/publico/pagina.jsp?id={index:06}&q=vino+tinto"))
        .collect();
    let many = project.write("many.log", &many);
    let many = many.to_string_lossy().into_owned();
    for args in [
        &[
            "--json",
            "baseline",
            "score",
            "--input",
            &many,
            "--baseline",
            "base",
        ][..],
        &["--json", "triage", "--input", &many, "--baseline", "base"][..],
        &[
            "baseline",
            "score",
            "--input",
            &many,
            "--baseline",
            "base",
            "--limit",
            "20000",
        ][..],
        &[
            "triage",
            "--input",
            &many,
            "--baseline",
            "base",
            "--limit",
            "20000",
        ][..],
    ] {
        let (code, err) = closing_the_pipe_early(&project, args, 200);
        assert_eq!(code, Some(5), "l2d {}: {err}", args.join(" "));
        let lines: Vec<&str> = err.lines().collect();
        assert_eq!(lines.len(), 1, "l2d {}: {err:?}", args.join(" "));
        assert!(
            lines[0].starts_with("error: runtime failure: writing the output failed"),
            "{err}"
        );
        assert!(!err.contains("panicked"), "{err}");
    }
}

#[test]
fn a_typed_share_that_cannot_be_honoured_is_an_analyst_error() {
    let project = Project::new("typed-shares");
    let fixture = fixture_path().to_string_lossy().into_owned();
    // A limit share so small that the limit is below what the tool itself needs.
    let line = project.fails(
        &["ingest", "--input", &fixture, "--memory-share", "0.000001"],
        2,
    );
    assert!(line.contains("--memory-share"), "{line}");

    // Shares that add up to more than 1: the limit could never be used.
    // Both typed: an analyst error that says what to type.
    for options in [
        &["--memory-share", "0.9", "--reserve-share", "0.9"][..],
        &["--memory-share", "0.8", "--reserve-share", "0.25"][..],
    ] {
        let mut args = vec!["ingest", "--input", &fixture];
        args.extend_from_slice(options);
        let line = project.fails(&args, 2);
        assert!(
            line.contains("--memory-share") && line.contains("--reserve-share"),
            "{line}"
        );
        assert!(line.contains("more than 1"), "{line}");
        assert!(line.contains("before"), "it says why: {line}");
        assert!(line.contains("at most"), "it says what to type: {line}");
    }
    // One typed: the other is lowered to what is left of 1, and the output says so.
    let ingest = |options: &[&str]| {
        let mut args = vec!["ingest", "--input", fixture.as_str()];
        args.extend_from_slice(options);
        (project.json(&args), project.text(&args))
    };
    let (value, text) = ingest(&["--memory-share", "0.8"]);
    let memory = &value["memory"];
    assert_eq!(memory["limit_share"], 0.8);
    assert_eq!(memory["reserve_share"], 0.2);
    assert_eq!(memory["reserve_share_adjusted"], true);
    assert_eq!(memory["limit_share_adjusted"], false);
    let free = count(&memory["free_bytes"]) as f64;
    assert_eq!(
        count(&memory["reserve_bytes"]),
        (free * f64::from(0.2_f32)) as u64
    );
    assert!(
        text.contains("reserve ") && text.contains("(share 0.2, lowered from the default 0.25"),
        "{text}"
    );
    let (value, text) = ingest(&["--reserve-share", "0.6"]);
    let memory = &value["memory"];
    assert_eq!(memory["reserve_share"], 0.6);
    assert_eq!(memory["limit_share"], 0.4);
    assert_eq!(memory["limit_share_adjusted"], true);
    assert_eq!(memory["reserve_share_adjusted"], false);
    assert_eq!(
        count(&memory["limit_bytes"]),
        (free_of(memory) * f64::from(0.4_f32)) as u64
    );
    assert!(
        text.contains("(share 0.4 of the free memory, lowered from the default 0.5"),
        "{text}"
    );
    // Nothing is adjusted when the shares fit.
    let (value, text) = ingest(&["--memory-share", "0.6"]);
    assert_eq!(value["memory"]["reserve_share"], 0.25);
    assert_eq!(value["memory"]["reserve_share_adjusted"], false);
    assert!(!text.contains("lowered"), "{text}");
    // Exactly 1 is the edge that is still accepted, and a limit in bytes is not a share.
    for options in [
        &["--memory-share", "0.75"][..],
        &["--memory-share", "0.5", "--reserve-share", "0.5"][..],
        &["--memory-limit", "64MB", "--reserve-share", "0.9"][..],
    ] {
        let mut args = vec!["ingest", "--input", &fixture];
        args.extend_from_slice(options);
        assert_eq!(project.json(&args)["input"]["records"], 200);
    }
}

#[test]
fn a_directory_given_as_input_is_an_analyst_error_not_a_missing_file() {
    let project = Project::new("directory-input");
    let directory = project.root.join("in").to_string_lossy().into_owned();
    for adapter in ["auto", "lines", "csv"] {
        let line = project.fails(&["ingest", "--input", &directory, "--adapter", adapter], 2);
        assert!(line.contains("--input"), "{line}");
        assert!(line.contains("is a directory"), "{line}");
    }
    // Below the data directory too.
    std::fs::create_dir_all(project.project().join("data").join("folder")).unwrap();
    let line = project.fails(&["ingest", "--input", "folder"], 2);
    assert!(line.contains("is a directory"), "{line}");
}

#[test]
fn format_characters_in_log_text_do_not_reach_the_terminal() {
    let project = Project::new("format-characters");
    project.fit();
    let texts = [
        "GET /a?file=\u{202e}gpj.exe".to_string(),
        "GET /b?x=\u{2066}y\u{2069}\u{200b}\u{200f}\u{feff}z".to_string(),
        "GET /c?plain=1".to_string(),
    ];
    let logs = project.write("format.log", &texts);
    let logs = logs.to_string_lossy().into_owned();
    for args in [
        &["baseline", "score", "--input", &logs, "--baseline", "base"][..],
        &["triage", "--input", &logs, "--baseline", "base"][..],
    ] {
        let text = project.text(args);
        for character in [
            '\u{202e}', '\u{2066}', '\u{2069}', '\u{200b}', '\u{200f}', '\u{feff}',
        ] {
            assert!(
                !text.contains(character),
                "U+{:04X} reached the output of l2d {}",
                character as u32,
                args.join(" ")
            );
        }
        assert!(text.contains("file=\\u{202e}gpj.exe"), "{text}");
        assert!(
            text.contains("\\u{2066}y\\u{2069}\\u{200b}\\u{200f}\\u{feff}z"),
            "{text}"
        );
        assert!(text.contains("GET /c?plain=1"), "{text}");
    }
    // JSON carries the text as it is.
    let value = project.json(&["baseline", "score", "--input", &logs, "--baseline", "base"]);
    assert_eq!(value["scores"][0]["text"], texts[0].as_str());
}

#[test]
fn a_scorer_that_does_not_fit_the_memory_limit_is_refused_before_it_is_loaded() {
    let project = Project::new("load-limit");
    let fit = project.arg("fit.csv");
    // 524,288 columns: a weights file of 4 MiB.
    project.json(&[
        "baseline",
        "fit",
        "--input",
        &fit,
        "--group-column",
        "group",
        "--name",
        "wide",
        "--buckets",
        "262144",
        "--routing",
        "isolate",
        "--max-iter",
        "2",
    ]);
    let triage = project.arg("triage.csv");
    // 39 MiB leave 7 MiB beside the tool itself, of which the read holds more than 4:
    // the scorer's 4 MiB of weights do not fit.
    for command in [&["baseline", "score"][..], &["triage"][..]] {
        let mut args = command.to_vec();
        args.extend_from_slice(&[
            "--input",
            &triage,
            "--baseline",
            "wide",
            "--memory-limit",
            "39MB",
        ]);
        let line = project.fails(&args, 4);
        assert!(line.contains("loading the baseline scorer"), "{line}");
        assert!(line.contains("nothing was loaded"), "{line}");
        // The figure asked for is about the files: above the weights, below twice them.
        let asked: u64 = line
            .split("estimated ")
            .nth(1)
            .and_then(|rest| rest.split('(').nth(1))
            .and_then(|rest| rest.split(' ').next())
            .and_then(|bytes| bytes.parse().ok())
            .unwrap_or_else(|| panic!("no estimate in: {line}"));
        assert!(
            asked > 4 * 1024 * 1024 && asked < 5 * 1024 * 1024,
            "{asked}: {line}"
        );
    }
    // With 4 MiB more the scorer fits and the logs are scored.
    let value = project.json(&[
        "baseline",
        "score",
        "--input",
        &triage,
        "--baseline",
        "wide",
        "--memory-limit",
        "44MB",
    ]);
    assert_eq!(value["scored"], value["input"]["distinct_texts"]);
}

fn free_of(memory: &Value) -> f64 {
    count(&memory["free_bytes"]) as f64
}

#[test]
fn a_fit_reports_the_scorer_as_it_is_saved_after_a_merge_into_an_earlier_directory() {
    let project = Project::new("fit-merge");
    // The scorer saved by the code before task 1.11: 512 buckets, fitted on the fixture.
    let saved = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("l2d-baseline")
        .join("tests")
        .join("fixtures")
        .join("scorer-1.7")
        .join("models")
        .join("baselines")
        .join("before-1.11-53c19878ccb7");
    let target = project
        .project()
        .join("models")
        .join("baselines")
        .join("before-1.11-53c19878ccb7");
    std::fs::create_dir_all(&target).unwrap();
    for file in ["baseline.json", "weights.bin"] {
        std::fs::copy(saved.join(file), target.join(file)).unwrap();
    }

    // The same distinct texts in the same order in another file (one row repeated at
    // the end): the same model, so the fit is saved into the earlier directory.
    let fixture = std::fs::read_to_string(fixture_path()).unwrap();
    let mut lines: Vec<String> = fixture.lines().map(str::to_string).collect();
    lines.push(lines[1].clone());
    let other = project.write("other.csv", &lines);
    let other = other.to_string_lossy().into_owned();
    let args = [
        "baseline",
        "fit",
        "--input",
        &other,
        "--group-column",
        "group",
        "--name",
        "before-1.11",
        "--buckets",
        "512",
    ];
    let value = project.json(&args);
    let scorer = &value["scorer"];
    assert_eq!(
        scorer["revision"],
        "53c19878ccb777b54e64170818dec20fee792a77"
    );
    assert!(
        scorer["directory"]
            .as_str()
            .unwrap()
            .ends_with("before-1.11-53c19878ccb7")
    );
    assert_eq!(scorer["fitted_text_hashes"], 168);
    // The directory also names the earlier input, whose texts came without hashes.
    assert_eq!(scorer["fitted_text_hashes_complete"], false);
    let text = project.text(&args);
    assert!(
        text.contains("text hashes saved: 168 (incomplete"),
        "{text}"
    );

    // Calibration then says that its check per log is partial.
    let mut calibration = vec!["text,label,group".to_string()];
    for index in 0..30 {
        calibration.push(format!(
            "GET /nuevo/pagina.jsp?id={index}&q=vino,good,GET /nuevo/pagina.jsp"
        ));
        calibration.push(format!(
            "GET /nuevo/pagina.jsp?id={index}&q=%27+OR+1%3D1+--,bad,GET /nuevo/pagina.jsp"
        ));
    }
    calibration.push(lines[1].clone());
    let calibration = project.write("new.csv", &calibration);
    let calibration = calibration.to_string_lossy().into_owned();
    let value = project.json(&[
        "calibrate",
        "--input",
        &calibration,
        "--group-column",
        "group",
        "--baseline",
        "before-1.11",
        "--name",
        "cal",
    ]);
    assert_eq!(value["held_out"]["check"], "per_log_partial");
    assert_eq!(value["held_out"]["dropped"], 1);
    assert!(value["held_out"]["note"].as_str().unwrap().contains("part"));
    assert_eq!(value["scorer"]["fitted_text_hashes_complete"], false);
}
