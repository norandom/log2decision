//! Receipts are published whole, checked when reopened and bound to the host.

use super::*;

#[test]
fn receipts_are_published_whole_checked_when_reopened_and_bound_to_the_host() {
    let entries = auth_entries();
    let universe = oracle(&entries, ".log");
    let options = options(&universe);
    let host = Host::new(&entries, options.clone());
    let sets = reduce(&host);
    let saved = host.ok("triager_save", json!({"v": 1, "handle": sets.d}));
    let receipt = saved["receipt"].as_str().unwrap().to_string();
    let receipts = host.dir.path().join("receipts");
    let path = receipts.join(format!("{receipt}.receipt"));
    let bytes = std::fs::read(&path).unwrap();
    // A staging file a crash left behind is never read, and saving goes on.
    std::fs::write(receipts.join(".saving-1-1.tmp"), &bytes[..bytes.len() / 2]).unwrap();

    // A changed byte, a cut file and a file under another receipt's name: refused.
    let session = second(&host, &options);
    let mut changed = bytes.clone();
    let at = changed.len() - 300;
    changed[at] = if changed[at] == b'0' { b'1' } else { b'0' };
    for (case, content) in [
        ("changed", changed),
        ("cut", bytes[..bytes.len() - 40].to_vec()),
    ] {
        std::fs::write(&path, &content).unwrap();
        let (code, message) = session.err("triager_open", json!({"v": 1, "receipt": receipt}));
        assert_eq!(code, "refused", "{case}: {message}");
        assert!(message.contains("damaged"), "{case}: {message}");
        assert!(!message.contains(&host.dir.path().to_string_lossy().to_string()));
    }
    let renamed = format!("rcpt-{}", "f".repeat(32));
    std::fs::write(receipts.join(format!("{renamed}.receipt")), &bytes).unwrap();
    let (code, message) = session.err("triager_open", json!({"v": 1, "receipt": renamed}));
    assert_eq!(code, "refused", "{message}");
    assert!(message.contains("digests"), "{message}");
    std::fs::write(&path, &bytes).unwrap();
    let opened = session.ok("triager_open", json!({"v": 1, "receipt": receipt}));
    assert_eq!(opened["receipt"], receipt);
    // Reopened twice, one snapshot.
    let again = session.ok("triager_open", json!({"v": 1, "receipt": receipt}));
    assert_eq!(again["snapshot"], opened["snapshot"]);

    // Another project does not reopen it; the public-development profile does not
    // reopen a private source.
    let elsewhere = {
        let work = tempfile::tempdir().unwrap();
        let mut config = config(host.dir.path(), "project-two", &options);
        config.work_root = work.path().join("work");
        let service = Service::start(
            config,
            budget(&options),
            Box::new(support::TestScorers {
                delay: Duration::ZERO,
            }),
        )
        .unwrap();
        Host { dir: work, service }
    };
    let (code, _) = elsewhere.err("triager_open", json!({"v": 1, "receipt": receipt}));
    assert_eq!(code, "wrong_project");
    let public = second(
        &host,
        &HostOptions {
            profile: l2d_triager::service::DisclosureProfile::PublicDevelopment,
            ..options.clone()
        },
    );
    let (code, _) = public.err("triager_open", json!({"v": 1, "receipt": receipt}));
    assert_eq!(code, "disclosure_refused");

    // A save the disk does not admit is refused before anything is written.
    let full = {
        let work = tempfile::tempdir().unwrap();
        let mut config = config(host.dir.path(), "project-one", &options);
        config.work_root = work.path().join("work");
        config.receipts = Some(work.path().join("receipts"));
        // Enough for the scope's relation, written a chunk of 44 KiB at a time, and
        // less than a receipt of the view needs at most.
        config.free_disk_bytes = Some(80_000);
        let service = Service::start(
            config,
            budget(&options),
            Box::new(support::TestScorers {
                delay: Duration::ZERO,
            }),
        )
        .unwrap();
        Host { dir: work, service }
    };
    let sets_full = reduce(&full);
    let (code, message) = full.err("triager_save", json!({"v": 1, "handle": sets_full.d}));
    assert_eq!(code, "refused", "{message}");
    let left = std::fs::read_dir(full.dir.path().join("receipts"))
        .map(|entries| entries.count())
        .unwrap_or(0);
    assert_eq!(left, 0, "a refused save leaves nothing");
    // A host without a receipt directory saves nothing.
    let none = {
        let work = tempfile::tempdir().unwrap();
        let mut config = config(host.dir.path(), "project-one", &options);
        config.work_root = work.path().join("work");
        config.receipts = None;
        let service = Service::start(
            config,
            budget(&options),
            Box::new(support::TestScorers {
                delay: Duration::ZERO,
            }),
        )
        .unwrap();
        Host { dir: work, service }
    };
    let (code, _) = none.err("triager_save", json!({"v": 1, "handle": "view-x"}));
    assert_eq!(code, "receipts_not_configured");
}
