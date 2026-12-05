//! Finding 4 and review round 2: a Venn selection states its dependency whatever was
//! selected before it, and its dependencies are counted.

use super::*;

/// Finding 4: what a Venn selection states does not depend on what was selected
/// before it. The scorer it depends on is part of its producer; the score sets of
/// that scorer are found when the selection is read.
#[test]
fn c_selected_before_a_states_its_dependency_when_it_is_read() {
    let entries = auth_entries();
    let universe = oracle(&entries, ".log");
    let options = HostOptions {
        policies: vec!["v1".into()],
        ..HostOptions::default()
    };
    let host = Host::new(&entries, options);
    let opened = host.open("private");
    let snapshot = opened["snapshot"].as_str().unwrap().to_string();
    let decided: Vec<&Orig> = universe.iter().step_by(7).collect();
    let path = host.dir.path().join("private.zip");
    std::fs::write(
        host.dir.path().join("policy-v1.json"),
        policy_report(
            &path.to_string_lossy(),
            &opened["source"]["content_sha256"],
            &["*.log".to_string()],
            &decided,
        )
        .to_string(),
    )
    .unwrap();
    let overview = |handle: &str| {
        host.ok(
            "triager_inspect",
            json!({"v": 1, "handle": handle, "view": "overview"}),
        )
    };
    let c = host.ok("triager_select", venn_args(&snapshot, "v1"));
    let c_set = c["set"].as_str().unwrap();
    assert_eq!(c["producer"]["depends_on"][0]["revision"], "rev-1");
    assert!(c.get("depends_on").is_none(), "{c}");
    assert_eq!(overview(c_set)["dependencies"], json!([]));
    let a = host.select_top(&snapshot, 40);
    // Asked again after A exists, C is what it was.
    assert_eq!(host.ok("triager_select", venn_args(&snapshot, "v1")), c);
    let read = overview(c_set);
    assert_eq!(read["artifact"], c);
    assert_eq!(read["dependencies"].as_array().unwrap().len(), 1, "{read}");
    assert_eq!(read["dependencies"][0]["set"], a["set"]);
    assert_eq!(read["dependencies"][0]["model"], "sum");
    assert_eq!(read["dependencies"][0]["scorer_revision"], "rev-1");
    // The other order gives the same C and the same dependency.
    let other = Host::new(
        &entries,
        HostOptions {
            policies: vec!["v1".into()],
            ..HostOptions::default()
        },
    );
    let opened = other.open("private");
    let snapshot = opened["snapshot"].as_str().unwrap().to_string();
    let path = other.dir.path().join("private.zip");
    std::fs::write(
        other.dir.path().join("policy-v1.json"),
        policy_report(
            &path.to_string_lossy(),
            &opened["source"]["content_sha256"],
            &["*.log".to_string()],
            &decided,
        )
        .to_string(),
    )
    .unwrap();
    let a = other.select_top(&snapshot, 40);
    let c_after = other.ok("triager_select", venn_args(&snapshot, "v1"));
    for field in ["counts", "revision", "policy", "coverage"] {
        assert_eq!(c_after[field], c[field], "{field}");
    }
    assert!(c_after.get("depends_on").is_none());
    let read = other.ok(
        "triager_inspect",
        json!({"v": 1, "handle": c_after["set"], "view": "overview"}),
    );
    assert_eq!(read["dependencies"][0]["set"], a["set"]);
}

/// Review round 2: the overview of a Venn selection lists at most eight of the score
/// sets it depends on, states how many there are, and says so when it lists fewer.
#[test]
fn the_dependencies_of_a_venn_selection_are_counted_and_a_cut_list_says_so() {
    let entries = auth_entries();
    let universe = oracle(&entries, ".log");
    let options = HostOptions {
        policies: vec!["v1".into()],
        ..HostOptions::default()
    };
    let host = Host::new(&entries, options);
    let opened = host.open("private");
    let snapshot = opened["snapshot"].as_str().unwrap().to_string();
    let decided: Vec<&Orig> = universe.iter().step_by(7).collect();
    let path = host.dir.path().join("private.zip");
    std::fs::write(
        host.dir.path().join("policy-v1.json"),
        policy_report(
            &path.to_string_lossy(),
            &opened["source"]["content_sha256"],
            &["*.log".to_string()],
            &decided,
        )
        .to_string(),
    )
    .unwrap();
    let c = host.ok("triager_select", venn_args(&snapshot, "v1"));
    let c_set = c["set"].as_str().unwrap();
    let overview = || {
        host.ok(
            "triager_inspect",
            json!({"v": 1, "handle": c_set, "view": "overview"}),
        )
    };
    let listed = |read: &Value| -> Vec<String> {
        read["dependencies"]
            .as_array()
            .unwrap()
            .iter()
            .map(|entry| entry["set"].as_str().unwrap().to_string())
            .collect()
    };
    let none = overview();
    assert_eq!(none["dependencies_total"], 0);
    assert_eq!(none["clipping"]["clipped"], false);
    // Score sets of the policy's scorer revision, one after the other; a filter set
    // between them is no dependency.
    let mut handles: Vec<String> = Vec::new();
    host.select_filter(&snapshot, "literal", "login");
    for k in 1..=11u64 {
        handles.push(
            host.select_top(&snapshot, k)["set"]
                .as_str()
                .unwrap()
                .to_string(),
        );
        handles.sort();
        let read = overview();
        assert_eq!(read["dependencies_total"], k, "{read}");
        let expected: Vec<String> = handles.iter().take(8).cloned().collect();
        assert_eq!(listed(&read), expected, "after {k} score sets");
        assert_eq!(read["clipping"]["clipped"], k > 8, "after {k} score sets");
        if k > 8 {
            assert_eq!(read["clipping"]["fields"], json!(["dependencies"]));
        }
        assert!(
            read["dependencies"]
                .as_array()
                .unwrap()
                .iter()
                .all(|entry| entry["model"] == "sum" && entry["scorer_revision"] == "rev-1")
        );
    }
}
