//! Check explicit exploration and refusal of
//! changed archive and store sources.

use super::*;

#[test]
fn exploration_is_explicit_source_bound_unlabelled_and_replayable() {
    let s = Scratch::new();
    let file = s.path("explore.log");
    fs::write(&file,"login failed user=alice\nlogin failed user=bob\nlogin denied user=carol\nlogin succeeded user=dave\n").unwrap();
    s.json(&[
        "discover",
        "search",
        "--input",
        &file,
        "--phrase",
        "failed",
        "--out",
        &s.path("seed"),
    ]);
    s.json(&[
        "discover",
        "search",
        "--input",
        &file,
        "--glob",
        "*",
        "--out",
        &s.path("scope"),
    ]);
    let seed = s.path("seed/refinement.json");
    let scope = s.path("scope/refinement.json");
    let before = fs::read(&seed).unwrap();
    let args = [
        "discover",
        "explore",
        "--artifact",
        &seed,
        "--exemplar-row",
        "0",
        "--method",
        "character-trigram",
        "--radius",
        "1",
        "--top-k",
        "5",
        "--expand-artifact",
        &scope,
        "--out",
        &s.path("report"),
    ];
    let output = s.json(&args);
    let r = &output["exploration"];
    assert_eq!(r["method"], "direct-exemplar-character-trigram-jaccard");
    assert_eq!(r["neighbours"].as_array().unwrap().len(), 3);
    assert_eq!(r["support"]["distinct_texts"], 3);
    assert_eq!(
        r["neighbours"]
            .as_array()
            .unwrap()
            .iter()
            .filter(|h| h["outside_saved_search"] == true)
            .count(),
        2
    );
    assert!(
        r["neighbours"]
            .as_array()
            .unwrap()
            .iter()
            .all(|h| h["row"]["review"].is_null())
    );
    assert_eq!(fs::read(&seed).unwrap(), before);
    let replay = s.json(&[
        "discover",
        "explore",
        "--artifact",
        &seed,
        "--exemplar-row",
        "0",
        "--method",
        "character-trigram",
        "--radius",
        "1",
        "--top-k",
        "5",
        "--expand-artifact",
        &scope,
        "--expect-profile",
        r["profile"].as_str().unwrap(),
        "--out",
        &s.path("replay"),
    ]);
    assert_eq!(r["neighbours"], replay["exploration"]["neighbours"]);
    assert!(!s.run(&args).status.success());
    let mismatch = s.run(&[
        "discover",
        "explore",
        "--artifact",
        &seed,
        "--exemplar-row",
        "0",
        "--method",
        "character-trigram",
        "--expect-profile",
        "wrong",
        "--out",
        &s.path("mismatch"),
    ]);
    assert!(!mismatch.status.success());
    assert!(String::from_utf8_lossy(&mismatch.stderr).contains("incompatible"));
    assert!(!s.0.join("mismatch").exists());
    let npu = s.run(&[
        "discover",
        "explore",
        "--artifact",
        &seed,
        "--exemplar-row",
        "0",
        "--method",
        "npu",
        "--out",
        &s.path("no-fallback"),
    ]);
    assert!(!npu.status.success());
    assert!(!s.0.join("no-fallback").exists());
    fs::write(&file, "changed source\n").unwrap();
    assert!(
        !s.run(&[
            "discover",
            "explore",
            "--artifact",
            &seed,
            "--exemplar-row",
            "0",
            "--method",
            "character-trigram",
            "--out",
            &s.path("stale")
        ])
        .status
        .success()
    );
}
#[test]
fn archive_scope_and_store_count_changes_are_refused() {
    use l2d_core::{
        EncoderIdentity, InputAdapter, LinesAdapter, MemoryBudget, MemorySettings, ProjectPaths,
    };
    use l2d_store::{LogFlags, Store, VectorOrigin, rows_frame};
    use std::io::Write;
    let s = Scratch::new();
    let archive = s.path("logs.zip");
    let mut zip = zip::ZipWriter::new(fs::File::create(&archive).unwrap());
    for (name, text) in [
        ("a.log", "login failed user=a\nlogin failed user=b\n"),
        ("b.log", "outside ignored\n"),
    ] {
        zip.start_file(name, zip::write::SimpleFileOptions::default())
            .unwrap();
        zip.write_all(text.as_bytes()).unwrap();
    }
    zip.finish().unwrap();
    let found = s.json(&[
        "--batch-rows",
        "1",
        "discover",
        "search",
        "--input",
        &archive,
        "--entry",
        "a.log",
        "--glob",
        "*",
        "--out",
        &s.path("archive"),
    ]);
    assert_eq!(found["completeness"]["matched"], 2);
    assert_eq!(found["memory"]["operations"].as_array().unwrap().len(), 2);
    for operation in found["memory"]["operations"].as_array().unwrap() {
        assert_eq!(operation["batches"]["batch_rows"], 1);
        assert_eq!(operation["batches"]["min_rows_used"], 1);
        assert_eq!(operation["batches"]["max_rows_used"], 1);
    }
    let repeated = s.json(&[
        "discover",
        "search",
        "--input",
        &archive,
        "--entry",
        "a.log",
        "--glob",
        "*",
        "--out",
        &s.path("archive-repeat"),
    ]);
    assert_eq!(
        repeated["refinement_revision"],
        found["refinement_revision"]
    );
    assert_eq!(
        found["source"]["archive_entries"],
        serde_json::json!(["a.log"])
    );
    let archive_plan = s.json(&[
        "discover",
        "review",
        "--artifact",
        &s.path("archive/refinement.json"),
        "--selection",
        &s.path("archive/selection.json"),
        "--pattern",
        "0",
        "--state",
        "conflict",
        "--analyst",
        "fixture",
        "--action",
        "archive review",
    ]);
    let reviewed = s.json(&[
        "discover",
        "review",
        "--artifact",
        &s.path("archive/refinement.json"),
        "--selection",
        &s.path("archive/selection.json"),
        "--pattern",
        "0",
        "--state",
        "conflict",
        "--analyst",
        "fixture",
        "--action",
        "archive review",
        "--apply",
        "--expect-revision",
        archive_plan["review_revision"].as_str().unwrap(),
        "--out",
        &s.path("archive-reviewed"),
    ]);
    assert!(reviewed["revision"].is_string());
    let input = s.path("store.log");
    fs::write(&input, "login failed user=a\nlogin failed user=b\n").unwrap();
    let mut b =
        MemoryBudget::observe_with(&MemorySettings::default(), || Ok(8 * 1024 * 1024 * 1024))
            .unwrap();
    let (logs, _, _) = LinesAdapter
        .read_with(std::path::Path::new(&input), &mut b)
        .unwrap();
    let identity = EncoderIdentity {
        name: "fixture".into(),
        revision: "a".repeat(64),
        dimension: 2,
    };
    let origin = VectorOrigin::without_release(&identity);
    let mut store = Store::create(&ProjectPaths::new(&s.0), "fixture", origin).unwrap();
    let rows = rows_frame(
        &logs,
        "fixture",
        &[1.0, 0.0, 1.0, 0.0],
        2,
        &[LogFlags::default(); 2],
    )
    .unwrap();
    store.add_with(&rows, origin, &mut b).unwrap();
    let found = s.json(&[
        "--batch-rows",
        "1",
        "discover",
        "search",
        "--store",
        "fixture",
        "--phrase",
        "login",
        "--out",
        &s.path("store-found"),
    ]);
    assert_eq!(found["completeness"]["matched"], 2);
    for scan in found["store_batches"].as_array().unwrap() {
        assert_eq!(scan["batches"], 2);
        assert_eq!(scan["min_delivered_rows"], 1);
        assert_eq!(scan["max_delivered_rows"], 1);
    }
    let fts = s.json(&[
        "discover",
        "search",
        "--store",
        "fixture",
        "--fts",
        "login",
        "--out",
        &s.path("fts"),
    ]);
    assert_eq!(fts["store_batches"][0]["batches"], 0);
    assert!(
        fts["store_batches"][0]["sizing"]
            .as_str()
            .unwrap()
            .contains("no selection frame batches")
    );
    store.add_with(&rows, origin, &mut b).unwrap();
    let refused = s.run(&[
        "discover",
        "review",
        "--artifact",
        &s.path("store-found/refinement.json"),
        "--selection",
        &s.path("store-found/selection.json"),
        "--pattern",
        "0",
        "--state",
        "bad",
        "--analyst",
        "fixture",
        "--action",
        "stale counts",
        "--apply",
        "--expect-revision",
        found["refinement_revision"].as_str().unwrap(),
        "--out",
        &s.path("store-refused"),
    ]);
    assert!(!refused.status.success());
    assert!(!s.0.join("store-refused").exists());
}
