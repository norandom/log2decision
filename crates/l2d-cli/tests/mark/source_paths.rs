//! Check saved input, archive and discovery
//! paths across working directories.

use super::*;

fn in_directory(scratch: &Scratch, cwd: &Path, args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_l2d"))
        .current_dir(cwd)
        .arg("--project")
        .arg(scratch.0.join("project"))
        .arg("--json")
        .args(args)
        .output()
        .unwrap()
}

fn successful(output: Output) -> Value {
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    serde_json::from_slice(&output.stdout).unwrap()
}

#[test]
fn saved_source_paths_survive_a_different_working_directory() {
    let s = Scratch::new("relocation");
    let elsewhere = s.0.join("elsewhere");
    fs::create_dir_all(&elsewhere).unwrap();
    fs::write(
        s.0.join("rows.csv"),
        "text,label\nhit one,bad\nhit two,bad\n",
    )
    .unwrap();
    s.zip();
    for (source, name) in [("rows.csv", "rows"), ("logs.zip", "archive")] {
        let mark = successful(in_directory(
            &s,
            &s.0,
            &["mark", "--input", source, "--phrase", "hit", "--name", name],
        ));
        let group = [
            "group",
            "--mark-set",
            name,
            "--method",
            "character-trigram",
            "--radius",
            "1",
        ];
        assert_eq!(
            successful(in_directory(&s, &s.0, &group))["selected"],
            mark["count"]
        );
        assert_eq!(
            successful(in_directory(&s, &elsewhere, &group))["selected"],
            mark["count"]
        );
        // A source replacement still fails even though the path is now anchored.
        fs::write(s.0.join(source), "different bytes").unwrap();
        assert!(!in_directory(&s, &elsewhere, &group).status.success());
    }
}

#[test]
fn saved_source_paths_pair_relative_and_absolute_marks_for_the_same_input() {
    let s = Scratch::new("paired-paths");
    let alias = s.0.join("elsewhere");
    fs::create_dir_all(&alias).unwrap();
    let source = s.0.join("rows.csv");
    let mut csv = "text,label\n".to_owned();
    for i in 0..10 {
        csv.push_str(&format!(
            "request denied endpoint {i},bad\nrequest accepted endpoint {i},good\n"
        ));
    }
    fs::write(&source, &csv).unwrap();
    let first = successful(in_directory(
        &s,
        &s.0,
        &[
            "mark",
            "--input",
            "./rows.csv",
            "--phrase",
            "denied",
            "--name",
            "bad",
        ],
    ));
    let other = alias.join("..").join("rows.csv");
    let good = successful(in_directory(
        &s,
        &alias,
        &[
            "mark",
            "--input",
            other.to_str().unwrap(),
            "--phrase",
            "accepted",
            "--label",
            "good",
            "--name",
            "good",
        ],
    ));
    let fit = [
        "score",
        "fit",
        "--mark-set",
        "bad",
        "--other-mark-set",
        "good",
        "--name",
        "score",
    ];
    assert_eq!(
        successful(in_directory(&s, &s.0, &fit))["counts"]["marked"],
        10
    );
    assert_eq!(first["source"], good["source"]);
    // Old absolute spellings retain enough context to verify the same file.
    let saved = s.0.join("project/marks/good.json");
    let mut legacy: Value = serde_json::from_slice(&fs::read(&saved).unwrap()).unwrap();
    legacy["source"]["path"] = Value::String(other.to_str().unwrap().to_owned());
    fs::write(&saved, serde_json::to_vec(&legacy).unwrap()).unwrap();
    assert_eq!(
        successful(in_directory(&s, &alias, &fit))["counts"]["marked"],
        10
    );
    // A legacy relative name does not establish which directory held the original.
    legacy["source"]["path"] = Value::String("rows.csv".into());
    fs::write(&saved, serde_json::to_vec(&legacy).unwrap()).unwrap();
    let refused = in_directory(
        &s,
        &s.0,
        &[
            "group",
            "--mark-set",
            "good",
            "--method",
            "character-trigram",
            "--radius",
            "1",
        ],
    );
    assert_eq!(refused.status.code(), Some(4));
    assert!(String::from_utf8_lossy(&refused.stderr).contains("working directory"));
    // A byte-identical copy is still a different source.
    fs::write(alias.join("copy.csv"), csv).unwrap();
    successful(in_directory(
        &s,
        &alias,
        &[
            "mark", "--input", "copy.csv", "--phrase", "accepted", "--label", "good", "--name",
            "copy",
        ],
    ));
    assert_eq!(
        in_directory(
            &s,
            &alias,
            &[
                "score",
                "fit",
                "--mark-set",
                "bad",
                "--other-mark-set",
                "copy",
                "--name",
                "different"
            ]
        )
        .status
        .code(),
        Some(4)
    );
}

#[test]
fn saved_source_paths_anchor_discovery_files_and_archives() {
    let s = Scratch::new("discovery-paths");
    let cwd = s.0.join("elsewhere");
    fs::create_dir_all(&cwd).unwrap();
    fs::write(s.0.join("rows.log"), "hit one\nhit two\n").unwrap();
    s.zip();
    for (source, name) in [("rows.log", "file"), ("logs.zip", "zip")] {
        let bundle = s.0.join(name);
        successful(in_directory(
            &s,
            &s.0,
            &[
                "discover",
                "search",
                "--input",
                source,
                "--phrase",
                "hit",
                "--out",
                bundle.to_str().unwrap(),
            ],
        ));
        let selection: Value =
            serde_json::from_slice(&fs::read(bundle.join("selection.json")).unwrap()).unwrap();
        let recorded = Path::new(selection["source"]["path"].as_str().unwrap());
        assert!(recorded.is_absolute(), "{recorded:?}");
        assert_eq!(
            recorded.canonicalize().unwrap(),
            s.0.join(source).canonicalize().unwrap()
        );
        let artifact = bundle.join("refinement.json");
        let out = cwd.join(name);
        successful(in_directory(
            &s,
            &cwd,
            &[
                "discover",
                "explore",
                "--artifact",
                artifact.to_str().unwrap(),
                "--exemplar-row",
                "0",
                "--method",
                "character-trigram",
                "--out",
                out.to_str().unwrap(),
            ],
        ));
    }
}
