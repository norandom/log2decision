//! Check search, refinement, preview, review
//! and export in one workflow.

use super::*;

#[test]
fn broad_search_refinement_preview_review_and_export_replay() {
    let s = Scratch::new();
    let file = s.path("logs.txt");
    fs::write(&file,"login failed user=alice\nlogin failed user=bob\nlogin failed user=alice\nlogin succeeded user=carol\nrare [x].* exception\n").unwrap();
    let found = s.json(&[
        "--batch-rows",
        "2",
        "discover",
        "search",
        "--input",
        &file,
        "--glob",
        "*",
        "--out",
        &s.path("found"),
    ]);
    assert_eq!(found["completeness"]["matched"], 4);
    assert_eq!(found["patterns"][0]["counts"]["occurrences"], 3);
    assert!(found["memory"]["free_bytes"].as_u64().unwrap() > 0);
    assert_eq!(found["memory"]["operations"][0]["batches"]["batch_rows"], 2);
    assert_eq!(
        found["memory"]["operations"][0]["batches"]["max_rows_used"],
        2
    );
    let artifact = s.path("found/refinement.json");
    let selection = s.path("found/selection.json");
    let human = s.run(&["discover", "patterns", "--artifact", &artifact]);
    assert!(
        human.status.success(),
        "{}",
        String::from_utf8_lossy(&human.stderr)
    );
    assert!(String::from_utf8_lossy(&human.stdout).contains("login failed"));
    assert!(!String::from_utf8_lossy(&human.stdout).starts_with('{'));
    let replay = s.json(&["discover", "patterns", "--artifact", &artifact]);
    assert_eq!(replay["revision"], found["refinement_revision"]);
    let details = s.json(&[
        "discover",
        "details",
        "--artifact",
        &artifact,
        "--pattern",
        "0",
    ]);
    assert_eq!(details["members"].as_array().unwrap().len(), 2);
    let split = s.json(&[
        "discover",
        "split",
        "--artifact",
        &artifact,
        "--pattern",
        "0",
        "--regex",
        "alice",
        "--out",
        &s.path("split.json"),
    ]);
    let next = split["refinement"]["groups"]
        .as_array()
        .unwrap()
        .iter()
        .map(|g| g["id"].as_u64().unwrap())
        .max()
        .unwrap();
    let merged = s.json(&[
        "discover",
        "merge",
        "--artifact",
        &s.path("split.json"),
        "--patterns",
        &format!("0,{next}"),
        "--out",
        &s.path("merged.json"),
    ]);
    assert_eq!(merged["refinement"]["rows"].as_array().unwrap().len(), 4);
    let p = s.json(&[
        "discover",
        "preview",
        "--artifact",
        &artifact,
        "--pattern",
        "0",
        "--out",
        &s.path("preview.json"),
    ]);
    assert_eq!(p["member_misses"].as_array().unwrap().len(), 0);
    assert_eq!(p["background_matches"].as_array().unwrap().len(), 0);
    let broad = s.json(&[
        "discover",
        "preview",
        "--artifact",
        &artifact,
        "--pattern",
        "0",
        "--regex",
        "login",
    ]);
    assert_eq!(broad["background_matches"].as_array().unwrap().len(), 1);
    s.json(&[
        "discover",
        "save-query",
        "--artifact",
        &artifact,
        "--preview",
        &s.path("preview.json"),
        "--out",
        &s.path("query.json"),
    ]);
    let promoted = s.json(&[
        "discover",
        "priority",
        "--artifact",
        &artifact,
        "--pattern",
        "0",
        "--priority",
        "promoted",
        "--out",
        &s.path("promoted.json"),
    ]);
    assert_eq!(promoted["labels"], "unchanged");
    let stale = s.run(&[
        "discover",
        "save-query",
        "--artifact",
        &s.path("promoted.json"),
        "--preview",
        &s.path("preview.json"),
        "--out",
        &s.path("stale.json"),
    ]);
    assert!(!stale.status.success());
    assert!(!s.0.join("stale.json").exists());
    let plan = s.json(&[
        "discover",
        "review",
        "--artifact",
        &artifact,
        "--selection",
        &selection,
        "--pattern",
        "0",
        "--state",
        "bad",
        "--analyst",
        "fixture",
        "--action",
        "inspect failed logins",
    ]);
    assert_eq!(plan["affected_members"].as_array().unwrap().len(), 2);
    let altered = s.run(&[
        "discover",
        "review",
        "--artifact",
        &artifact,
        "--selection",
        &selection,
        "--pattern",
        "0",
        "--state",
        "good",
        "--analyst",
        "fixture",
        "--action",
        "inspect failed logins",
        "--apply",
        "--expect-revision",
        plan["review_revision"].as_str().unwrap(),
        "--out",
        &s.path("altered-review"),
    ]);
    assert!(!altered.status.success());
    assert!(!s.0.join("altered-review").exists());
    s.json(&[
        "discover",
        "review",
        "--artifact",
        &artifact,
        "--selection",
        &selection,
        "--pattern",
        "0",
        "--state",
        "bad",
        "--analyst",
        "fixture",
        "--action",
        "inspect failed logins",
        "--apply",
        "--expect-revision",
        plan["review_revision"].as_str().unwrap(),
        "--out",
        &s.path("review1"),
    ]);
    let r1 = s.path("review1/refinement.json");
    let sel1 = s.path("review1/selection.json");
    let plan = s.json(&[
        "discover",
        "review",
        "--artifact",
        &r1,
        "--selection",
        &sel1,
        "--pattern",
        "1",
        "--state",
        "good",
        "--analyst",
        "fixture",
        "--action",
        "inspect successes",
    ]);
    s.json(&[
        "discover",
        "review",
        "--artifact",
        &r1,
        "--selection",
        &sel1,
        "--pattern",
        "1",
        "--state",
        "good",
        "--analyst",
        "fixture",
        "--action",
        "inspect successes",
        "--apply",
        "--expect-revision",
        plan["review_revision"].as_str().unwrap(),
        "--out",
        &s.path("review2"),
    ]);
    let r2 = s.path("review2/refinement.json");
    let sel2 = s.path("review2/selection.json");
    let exported = s.json(&[
        "discover",
        "export",
        "--artifact",
        &r2,
        "--selection",
        &sel2,
        "--label",
        "bad",
        "--name",
        "failed",
        "--out",
        &s.path("export"),
    ]);
    assert_eq!(exported["selected"], 2);
    assert_eq!(exported["excluded_unresolved_or_conflict"], 1);
    assert!(s.0.join("export/selection.json").exists());
    assert!(s.0.join("export/marks/failed.json").exists());
    let saved: Value =
        serde_json::from_slice(&fs::read(s.0.join("export/marks/failed.json")).unwrap()).unwrap();
    assert_eq!(saved["format"], 3);
    let refused = s.run(&[
        "discover",
        "review",
        "--artifact",
        &r2,
        "--selection",
        &sel2,
        "--pattern",
        "1",
        "--state",
        "conflict",
        "--analyst",
        "fixture",
        "--action",
        "stale",
        "--apply",
        "--expect-revision",
        "wrong",
        "--out",
        &s.path("refused"),
    ]);
    assert!(!refused.status.success());
    assert!(!s.0.join("refused").exists());
    let bad = s.run(&[
        "discover",
        "preview",
        "--artifact",
        &artifact,
        "--pattern",
        "0",
        "--regex",
        "[",
    ]);
    assert_eq!(bad.status.code(), Some(2));
    let tiny = s.run(&[
        "--memory-limit",
        "33MB",
        "discover",
        "search",
        "--input",
        &file,
        "--glob",
        "*",
        "--out",
        &s.path("tiny"),
    ]);
    assert!(!tiny.status.success());
    assert!(!s.0.join("tiny").exists());
    fs::write(&file, "changed source\n").unwrap();
    let changed = s.run(&[
        "discover",
        "export",
        "--artifact",
        &r2,
        "--selection",
        &sel2,
        "--label",
        "bad",
        "--name",
        "changed",
        "--out",
        &s.path("changed"),
    ]);
    assert!(!changed.status.success());
    assert!(!s.0.join("changed").exists());
}
