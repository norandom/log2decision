//! Registered memberships: a refusal names the membership and never the host's path,
//! and a selection inside a population is the same derived or read directly.

use super::*;

/// A refusal about a registered membership names it as the client did. Where the
/// host keeps the file is the host's: under the public-development profile the
/// client is a hosted agent, and no message shows it the path.
#[test]
fn a_membership_refusal_names_the_membership_and_never_the_hosts_path() {
    let entries = auth_entries();
    let universe = oracle(&entries, ".log");
    // Refused alike whether the selection's tables are in memory or spooled to disk,
    // where a conflict is found only when the spool is placed.
    for tables in [TablePlacement::MemoryWhenAdmitted, TablePlacement::Disk] {
        let host = Host::new(
            &entries,
            HostOptions {
                profile: l2d_triager::service::DisclosureProfile::PublicDevelopment,
                tables,
                ..options(&universe)
            },
        );
        let opened = host.open("public-fixture");
        let directory = host.dir.path().to_string_lossy().into_owned();
        // The last one after its file is gone: the host removed it while the server ran.
        std::fs::remove_file(host.dir.path().join("membership-fixture-c.jsonl")).unwrap();
        for (reference, needle) in [
            (
                "foreign",
                "line 2 of the membership `foreign` names the record",
            ),
            ("conflict", "line 3 of the membership `conflict`"),
            (
                "malformed",
                "line 1 of the membership `malformed` is no membership line",
            ),
            (
                "tab-separated",
                "line 1 of the membership `tab-separated` is no membership line",
            ),
            (
                "too-long",
                "line 2 of the membership `too-long` is longer than 128 bytes",
            ),
            ("fixture-c", "registered as the membership `fixture-c`"),
        ] {
            let (code, message) = host.err(
                "triager_select",
                json!({"v": 1, "scope": opened["snapshot"],
                       "producer": {"kind": "membership", "ref": reference}}),
            );
            assert_eq!(code, "refused", "{tables:?} {reference}: {message}");
            assert!(
                message.contains(needle),
                "{tables:?} {reference}: {message}"
            );
            if reference != "fixture-c" && reference != "foreign" && reference != "conflict" {
                assert!(message.contains("JSON lines"), "{reference}: {message}");
            }
            for hidden in [directory.as_str(), "membership-", ".jsonl", "\\", "/"] {
                assert!(
                    !message.contains(hidden),
                    "{reference} shows `{hidden}`: {message}"
                );
            }
            // No file text is shown either.
            assert!(!message.contains("maybe"), "{reference}: {message}");
        }
        // Nothing was committed: the snapshot holds no set.
        let overview = host.ok(
            "triager_inspect",
            json!({"v": 1, "handle": opened["snapshot"], "view": "overview"}),
        );
        assert_eq!(overview["activity"]["membership_reads"], 5, "{overview}");
    }
}

/// A selection inside a population is one result, whether it is read directly or
/// derived from the prepared set over the whole snapshot (review round 1 of task
/// 1.3: the same request under the same handle gave another `coverage`). Everything
/// but the cost is equal for a membership, a filter and a score rule.
#[test]
fn a_selection_inside_a_population_is_the_same_derived_or_read_directly() {
    let entries = auth_entries();
    let universe = oracle(&entries, ".log");
    let dir = tempfile::tempdir().unwrap();
    support::write_archive(&dir.path().join("private.zip"), &entries);
    support::write_archive(&dir.path().join("public.zip"), &entries);
    let producers = [
        json!({"kind": "membership", "ref": "fixture-c"}),
        json!({"kind": "filter", "syntax": "glob", "query": "*login*"}),
        json!({"kind": "score", "model": "sum", "top_k": 7, "ties": "record_id_ascending"}),
    ];
    let run = |prepared: bool| -> Vec<Value> {
        let service = support::start(dir.path(), "project-one", &options(&universe)).unwrap();
        let call = |tool: &str, args: Value| -> Value {
            let reply = service.call(tool, &args);
            let value: Value = serde_json::from_str(&reply.json).unwrap();
            assert!(!reply.is_error, "{tool} {args}: {value}");
            value
        };
        let opened = call(
            "triager_open",
            json!({"v": 1, "source": {"ref": "private", "entries": ["*.log"]}}),
        );
        let snapshot = opened["snapshot"].clone();
        let population = call(
            "triager_select",
            json!({"v": 1, "scope": snapshot,
                   "producer": {"kind": "filter", "syntax": "literal", "query": "user=u0"}}),
        );
        assert!(population["counts"]["in"].as_u64().unwrap() > 10);
        producers
            .iter()
            .map(|producer| {
                if prepared {
                    call(
                        "triager_select",
                        json!({"v": 1, "scope": snapshot, "producer": producer}),
                    );
                }
                let mut within = call(
                    "triager_select",
                    json!({"v": 1, "scope": population["set"], "producer": producer}),
                );
                let cost = within.as_object_mut().unwrap().remove("cost").unwrap();
                assert_eq!(cost["reused"].is_object(), prepared, "{producer}: {cost}");
                assert_eq!(
                    cost["archive_scans"] == 0,
                    prepared || producer["kind"] == "membership"
                );
                within
            })
            .collect()
    };
    let (direct, derived) = (run(false), run(true));
    for ((direct, derived), producer) in direct.iter().zip(&derived).zip(&producers) {
        assert!(
            direct["outside_scope"]["distinct_originals"]
                .as_u64()
                .unwrap()
                > 0
        );
        assert_eq!(difference(derived, direct, "derived"), None, "{producer}");
    }
}
