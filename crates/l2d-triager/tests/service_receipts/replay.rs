//! The recipe of a receipt replays on the same and on a changed source, and a late job
//! completes under its original parent.

use super::*;

/// Runs the recipe of `receipt` in `host` and returns the result of its save.
fn replay(host: &Host, receipt: &str) -> Value {
    let mut output = Vec::new();
    l2d_triager::mcp::run_recipe(&host.service, receipt, &mut output).unwrap();
    let last = String::from_utf8(output).unwrap();
    let last: Value = serde_json::from_str(last.lines().last().unwrap()).unwrap();
    assert_eq!(last["tool"], "triager_save", "{last}");
    last["result"].clone()
}

#[test]
fn a_recipe_replays_to_the_same_content_and_to_a_new_revision_on_a_changed_source() {
    let entries = auth_entries();
    let universe = oracle(&entries, ".log");
    let options = options(&universe);
    let host = Host::new(&entries, options.clone());
    let sets = reduce(&host);
    let f = allocate(&host, &sets.snapshot, &sets.d, &sets.c);
    let saved = host.ok("triager_save", json!({"v": 1, "handle": f["set"]}));
    let receipt = saved["receipt"].as_str().unwrap().to_string();
    assert_eq!(saved["recipe"]["replayable"], true);
    assert_eq!(saved["lineage"]["parent_receipt"], Value::Null);

    // On the same source another server makes the same content, with this receipt as
    // its parent.
    let same = second(&host, &options);
    let replayed = replay(&same, &receipt);
    {
        let read = |receipt: &Value| -> Vec<String> {
            let path = host
                .dir
                .path()
                .join("receipts")
                .join(format!("{}.receipt", receipt.as_str().unwrap()));
            std::fs::read_to_string(path)
                .unwrap()
                .lines()
                .map(str::to_string)
                .collect()
        };
        let (old, new) = (read(&saved["receipt"]), read(&replayed["receipt"]));
        let mut old_header: Value = serde_json::from_str(&old[1]).unwrap();
        let mut new_header: Value = serde_json::from_str(&new[1]).unwrap();
        old_header["lineage"] = Value::Null;
        new_header["lineage"] = Value::Null;
        assert_eq!(new_header, old_header, "the headers but their lineage");
        assert_eq!(new[2..new.len() - 1], old[2..old.len() - 1]);
    }
    assert_eq!(replayed["content_sha256"], saved["content_sha256"]);
    assert_eq!(replayed["rows_sha256"], saved["rows_sha256"]);
    assert_eq!(replayed["lineage"]["parent_receipt"], receipt);
    assert_ne!(replayed["receipt"], saved["receipt"]);
    assert_eq!(
        replayed["set"], f["set"],
        "the same inputs give the same handles"
    );

    // The source changes: the replay is a new revision with the same lineage.
    let mut changed = entries.clone();
    changed[0]
        .1
        .extend((0..40).map(|index| format!("login failed user=x{index:02} late")));
    write_archive(&host.dir.path().join("private.zip"), &changed);
    let revised = second(&host, &options);
    let replayed = replay(&revised, &receipt);
    assert_ne!(replayed["content_sha256"], saved["content_sha256"]);
    assert_ne!(replayed["snapshot"], saved["snapshot"]);
    assert_eq!(replayed["lineage"]["parent_receipt"], receipt);
    assert_eq!(replayed["recipe"]["replayable"], true);
    let header = |receipt: &Value| -> Value {
        let path = host
            .dir
            .path()
            .join("receipts")
            .join(format!("{}.receipt", receipt.as_str().unwrap()));
        let text = std::fs::read_to_string(path).unwrap();
        serde_json::from_str(text.lines().nth(1).unwrap()).unwrap()
    };
    let old = header(&saved["receipt"]);
    let new = header(&replayed["receipt"]);
    assert_ne!(
        old["source"]["content_sha256"],
        new["source"]["content_sha256"]
    );
    assert_eq!(new["lineage"]["parent_receipt"], receipt);

    // A recipe is not run from a receipt whose bytes are not those of its handle: a
    // step changed on disk (a wider top-k) is refused before any call is made.
    let path = host
        .dir
        .path()
        .join("receipts")
        .join(format!("{receipt}.receipt"));
    let original = std::fs::read_to_string(&path).unwrap();
    assert!(original.contains("\"top_k\":40"));
    std::fs::write(&path, original.replacen("\"top_k\":40", "\"top_k\":41", 1)).unwrap();
    let tampered = second(&host, &options);
    let mut output = Vec::new();
    let refused = l2d_triager::mcp::run_recipe(&tampered.service, &receipt, &mut output)
        .expect_err("a tampered recipe is refused");
    assert!(refused.to_string().contains("damaged"), "{refused}");
    assert!(output.is_empty(), "no call of the recipe was made");
    std::fs::write(&path, original).unwrap();
    let mut output = Vec::new();
    l2d_triager::mcp::run_recipe(&tampered.service, &receipt, &mut output).unwrap();
}

/// A job keeps the parent it was started under: the client moves to another branch
/// while it runs, and the late result names its own parent and leaves the branch the
/// client is on unchanged.
#[test]
fn a_late_job_completes_under_its_original_parent() {
    let entries = auth_entries();
    let universe = oracle(&entries, ".log");
    let options = HostOptions {
        delay: Duration::from_millis(40),
        batch_rows: Some(8),
        inline_wait: Some(Duration::from_millis(1)),
        ..options(&universe)
    };
    let host = Host::new(&entries, options);
    let snapshot = host.open("private")["snapshot"]
        .as_str()
        .unwrap()
        .to_string();
    let b = host.select_filter(&snapshot, "glob", "*login*")["set"]
        .as_str()
        .unwrap()
        .to_string();
    let c = host.ok(
        "triager_select",
        json!({"v": 1, "scope": snapshot, "producer": {"kind": "membership", "ref": "c"}}),
    )["set"]
        .as_str()
        .unwrap()
        .to_string();
    let view = |expr: Value| -> String {
        host.ok(
            "triager_compose",
            json!({"v": 1, "mode": "view", "snapshot": snapshot,
                   "sets": {"b": b, "c": c}, "expr": expr}),
        )["view"]
            .as_str()
            .unwrap()
            .to_string()
    };
    let left = view(json!({"difference": ["b", "c"]}));
    let right = view(json!({"intersection": ["b", "c"]}));
    let right_before = host.all_records(&right, json!({"c": c}), 50);
    // A score inside the left branch reads the source, slowly.
    let started = host.reply(
        "triager_select",
        json!({"v": 1, "scope": left, "producer": {"kind": "score", "model": "sum",
               "top_k": 4, "ties": "record_id_ascending"}}),
    );
    let started: Value = serde_json::from_str(&started.json).unwrap();
    assert_eq!(started["status"], "running", "{started}");
    let job = started["job"].as_str().unwrap().to_string();
    // The client is on the right branch meanwhile.
    let right_during = host.all_records(&right, json!({"c": c}), 50);
    assert_eq!(right_during, right_before);
    let status = host.job(&job, "status");
    assert!(
        ["running", "waiting"].contains(&status["status"].as_str().unwrap()),
        "{status}"
    );
    let late = host.wait(&job);
    assert_eq!(late["scope"], left);
    assert_eq!(late["counts"]["parent"], {
        let overview = host.ok(
            "triager_inspect",
            json!({"v": 1, "handle": left, "view": "overview"}),
        );
        overview["members"]["distinct_originals"].clone()
    });
    // The late result is that of its branch: within the left view, and every member
    // of it is a member of the left view.
    let members = host.all_records(
        late["set"].as_str().unwrap(),
        json!({"l": left, "r": right}),
        50,
    );
    assert_eq!(members.len(), 4);
    assert!(members.iter().all(|row| row["membership"]["l"] == "in"));
    assert!(members.iter().all(|row| row["membership"]["r"] == "out"));
    assert_eq!(host.all_records(&right, json!({"c": c}), 50), right_before);
    let _ = record_id(0);
}
