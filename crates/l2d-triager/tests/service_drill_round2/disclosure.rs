//! Finding 3: no text or path of a host file, nor the work directory, reaches a
//! development client.

use super::*;

const MARK: &str = "PRIVATEDIR-MARK";
const SECRET: &str = "PRIVATE-HOST-SECRET-STRING";

struct BrokenEncoders;

impl EncoderSource for BrokenEncoders {
    fn session_bytes(&self) -> u64 {
        64 * 1024
    }

    fn profile(&self) -> &str {
        "test-broken-v1"
    }

    fn open(&self, _budget: &mut MemoryBudget) -> Result<Box<dyn ExplorationEncoder>, L2dError> {
        Err(L2dError::Missing {
            item: "pinned encoder artifact byte.int8.onnx".into(),
            expected_at: PathBuf::from(format!(r"D:\{MARK}\profile\byte.int8.onnx")),
        })
    }
}

/// Finding 3: under the public-development profile no text of a registered policy
/// file, no path of it, of the work directory or of the encoder's profile reaches a
/// response, whatever goes wrong with them.
#[test]
fn no_text_or_path_of_a_host_file_reaches_a_development_client() {
    let entries = auth_entries();
    let universe = oracle(&entries, ".log");
    let options = HostOptions {
        profile: DisclosureProfile::PublicDevelopment,
        policies: vec!["v1".into(), "v2".into(), "v3".into(), "v4".into()],
        encoder: Some(Encoders(Arc::new(BrokenEncoders))),
        ..HostOptions::default()
    };
    let host = host_with(&entries, options, |config, dir| {
        let private = dir.join(MARK);
        std::fs::create_dir_all(&private).unwrap();
        for policy in &mut config.policies {
            policy.path = private.join(format!("{}.json", policy.name));
        }
    });
    let private = host.dir.path().join(MARK);
    let opened = host.open("public-fixture");
    let snapshot = opened["snapshot"].as_str().unwrap().to_string();
    let sha = &opened["source"]["content_sha256"];
    let entry_filter = vec!["*.log".to_string()];
    let decided: Vec<&Orig> = universe.iter().step_by(9).collect();
    let here = host.dir.path().join("public.zip");
    let valid = policy_report(&here.to_string_lossy(), sha, &entry_filter, &decided);
    // v1: no report at all, with a string where the policy is expected. v2: a report
    // that does not validate. v3: a report whose IDs come from another path. v4: no
    // file.
    std::fs::write(
        private.join("v1.json"),
        json!({"format": 1, "policy": format!("{SECRET} login failed user=u00")}).to_string(),
    )
    .unwrap();
    let mut tampered = valid.clone();
    tampered["deferred"] = json!(decided.len());
    tampered["policy"]["selection_provenance"] = json!(SECRET);
    std::fs::write(private.join("v2.json"), tampered.to_string()).unwrap();
    let elsewhere = format!(r"X:\{MARK}\{SECRET}\other.zip");
    std::fs::write(
        private.join("v3.json"),
        policy_report(&elsewhere, sha, &entry_filter, &decided).to_string(),
    )
    .unwrap();
    let work = host.work().to_string_lossy().into_owned();
    let root = host.dir.path().to_string_lossy().into_owned();
    let clean = |what: &str, message: &str| {
        for hidden in [
            MARK,
            SECRET,
            work.as_str(),
            root.as_str(),
            ".json",
            "public.zip",
        ] {
            assert!(
                !message.contains(hidden),
                "{what} shows `{hidden}`: {message}"
            );
        }
    };
    for (policy, needle) in [
        ("v1", "line 1"),
        ("v2", "validation"),
        ("v3", "another source path"),
        ("v4", "NotFound"),
    ] {
        let (code, message) = host.err("triager_select", venn_args(&snapshot, policy));
        assert_eq!(code, "refused", "{policy}: {message}");
        assert!(message.contains(needle), "{policy}: {message}");
        clean(policy, &message);
    }
    // The encoder's profile path stays on the host as well.
    let b = host.select_filter(&snapshot, "literal", "login failed");
    let p = host.ok(
        "triager_refine",
        json!({"v": 1, "set": b["set"], "action": {"kind": "patterns"}}),
    );
    let exemplar = ids_of(&host, b["set"].as_str().unwrap()).remove(0);
    let (code, message) = host.err(
        "triager_refine",
        json!({"v": 1, "refinement": p["refinement"], "action": {
            "kind": "neighbours", "exemplar": exemplar, "method": "vector",
            "top_k": 3, "radius": 0.5}}),
    );
    assert_eq!(code, "refused", "{message}");
    assert!(message.contains("encoder"), "{message}");
    clean("the encoder", &message);
    // A report that is one: read, and nothing of the host's paths in its result.
    std::fs::write(private.join("v4.json"), valid.to_string()).unwrap();
    let c = host.ok("triager_select", venn_args(&snapshot, "v4"));
    assert_eq!(count(&c, "counts", "in"), decided.len() as u64);
    clean("the selection", &c.to_string());
    clean("the refinement", &p.to_string());
}

/// Finding 3, the work directory: a refusal of a refine job for disk space names the
/// figures and "the work directory", not where the host keeps it.
#[test]
fn a_disk_refusal_of_a_refine_job_does_not_show_the_work_directory() {
    let entries = auth_entries();
    let host = host_with(&entries, HostOptions::default(), |config, _| {
        config.free_disk_bytes = Some(1024 * 1024);
    });
    let snapshot = host.open("private")["snapshot"]
        .as_str()
        .unwrap()
        .to_string();
    let b = host.select_filter(&snapshot, "literal", "login failed");
    let (code, message) = host.err(
        "triager_refine",
        json!({"v": 1, "set": b["set"], "action": {"kind": "patterns"}}),
    );
    assert_eq!(code, "refused", "{message}");
    assert!(message.contains("1048576"), "{message}");
    assert!(message.contains("<work directory>"), "{message}");
    let root = host.dir.path().to_string_lossy().into_owned();
    assert!(!message.contains(&root), "{message}");
}
