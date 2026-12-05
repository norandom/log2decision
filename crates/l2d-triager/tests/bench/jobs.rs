//! Jobs of the workbench: a cancelled or dropped pane loads again, a view that ends
//! after the analyst moved on does not take over, and Esc cancels a running job and
//! commits nothing.

use super::*;

#[test]
fn a_cancelled_or_dropped_pane_loads_again() {
    let options = HostOptions {
        inline_wait: Some(Duration::from_millis(20)),
        // Every scored batch takes this long: the slow job of another client.
        delay: Duration::from_millis(1500),
        ..HostOptions::default()
    };
    let (_dir, service, bound) = timed(&options);
    let mut bench = Workbench::new(service, Start::from_bindings(&bound).unwrap(), None).unwrap();
    bench.settle();
    let other = call(
        bench.service(),
        "triager_open",
        json!({"v": 1, "source": {"ref": "public-fixture", "entries": ["*.log"]}}),
    );
    // A − B opens; its records and regions are inline reads, its fields and histogram
    // jobs. Another client then holds the worker, so the fields job waits.
    press(&mut bench, KeyCode::Char('1'));
    let root = bench.active_handle().to_string();
    while bench.active_handle() == root {
        bench.tick();
    }
    let slow = bench.service().call(
        "triager_select",
        &json!({"v": 1, "scope": other["snapshot"], "producer": {"kind": "score",
               "model": "sum", "top_k": 5, "ties": "record_id_ascending"}}),
    );
    assert!(slow.json.contains("\"running\""), "{}", slow.json);
    for _ in 0..20 {
        if bench.render_text(120, 36).contains("Running fields") {
            break;
        }
        bench.tick();
    }
    assert!(bench.render_text(120, 36).contains("Running fields"));
    press(&mut bench, KeyCode::Esc);
    bench.settle();
    let cancelled = bench.render_text(120, 36);
    assert!(cancelled.contains("Cancelled fields"), "{cancelled}");
    assert!(
        cancelled.contains("cancelled · r loads it"),
        "a cancelled pane says so:\n{cancelled}"
    );
    // Nothing of the view is stuck: `r` loads what was cancelled or dropped.
    press(&mut bench, KeyCode::Char('r'));
    bench.settle();
    let screen = bench.render_text(120, 36);
    assert!(!screen.contains("loading…"), "{screen}");
    assert!(screen.contains(" s buckets"), "{screen}");
    assert!(screen.contains("host"), "{screen}");
}

/// Starts a slow job of another client on the public snapshot, so jobs of the
/// workbench wait behind it.
fn hold_the_worker(bench: &Workbench, source: Value) -> Value {
    let other = call(
        bench.service(),
        "triager_open",
        json!({"v": 1, "source": source}),
    );
    let slow = bench.service().call(
        "triager_select",
        &json!({"v": 1, "scope": other["snapshot"], "producer": {"kind": "score",
               "model": "sum", "top_k": 5, "ties": "record_id_ascending"}}),
    );
    let slow: Value = serde_json::from_str(&slow.json).unwrap();
    assert_eq!(slow["status"], "running", "{slow}");
    slow
}

#[test]
fn a_view_that_ends_after_the_analyst_moved_on_does_not_take_over() {
    let options = HostOptions {
        inline_wait: Some(Duration::from_millis(20)),
        delay: Duration::from_millis(1500),
        ..HostOptions::default()
    };
    let (dir, service, bound) = timed(&options);
    let mut bench = Workbench::new(service, Start::from_bindings(&bound).unwrap(), None).unwrap();
    bench.settle();
    press(&mut bench, KeyCode::Char('1'));
    bench.settle();
    let d = bench.active_handle().to_string();

    // A drill that waits behind another client's job; the analyst goes back meanwhile.
    hold_the_worker(
        &bench,
        json!({"ref": "public-fixture", "entries": ["*.log"]}),
    );
    press(&mut bench, KeyCode::Char('2'));
    bench.tick();
    assert!(bench.render_text(120, 36).contains("Running"));
    press(&mut bench, KeyCode::Char('b'));
    let root = bench.active_handle().to_string();
    assert_ne!(root, d);
    bench.settle();
    assert_eq!(
        bench.active_handle(),
        root,
        "the finished drill does not pull the analyst"
    );
    let notice = bench.summary()["notice"].as_str().unwrap().to_string();
    assert!(
        notice.contains("ready") && notice.contains("v lists"),
        "{notice}"
    );
    // The view is kept: `v` lists it.
    press(&mut bench, KeyCode::Char('v'));
    let views = bench.render_text(120, 36);
    assert!(views.contains("a in · b in"), "{views}");
    press(&mut bench, KeyCode::Esc);

    // A drill that ends while the analyst types a search: the draft and the mode stay.
    press(&mut bench, KeyCode::Char('1'));
    bench.settle();
    hold_the_worker(
        &bench,
        json!({"path": dir.path().join("allowed").join("mine.zip"), "entries": ["*.log"]}),
    );
    press(&mut bench, KeyCode::Char('3'));
    bench.tick();
    press(&mut bench, KeyCode::Char('/'));
    type_text(&mut bench, "q1sb");
    bench.settle();
    let screen = bench.render_text(120, 36);
    assert!(
        screen.contains("Enter runs"),
        "still editing the search:\n{screen}"
    );
    assert!(screen.contains("q1sb"), "{screen}");
    assert_eq!(
        bench.active_handle(),
        d,
        "the finished drill did not switch views"
    );
    press(&mut bench, KeyCode::Esc);
    assert!(
        !bench.summary()["notice"]
            .as_str()
            .unwrap()
            .contains("Saved")
    );
}

#[test]
fn esc_cancels_a_running_job_and_nothing_is_committed() {
    let entries = auth_entries();
    let universe = oracle(&entries, ".log");
    let mut options = options(&universe);
    // Every scored batch takes this long: the slow job another client starts.
    options.delay = Duration::from_millis(1500);
    let dir = tempfile::tempdir().unwrap();
    write_archive(&dir.path().join("private.zip"), &entries);
    write_archive(&dir.path().join("public.zip"), &entries);
    let (service, bound) = opened(dir.path(), &options);
    let mut bench = Workbench::new(service, Start::from_bindings(&bound).unwrap(), None).unwrap();
    bench.settle();
    let at = bench.active_handle().to_string();
    let views_before = bench.render_text(120, 32);
    // Another client of the session holds the worker: it scores another snapshot. The
    // workbench's search job waits behind it, and Esc cancels the search.
    let other = call(
        bench.service(),
        "triager_open",
        json!({"v": 1, "source": {"ref": "public-fixture", "entries": ["*.log"]}}),
    );
    let slow = bench.service().call(
        "triager_select",
        &json!({"v": 1, "scope": other["snapshot"], "producer": {"kind": "score",
               "model": "sum", "top_k": 5, "ties": "record_id_ascending"}}),
    );
    let slow: Value = serde_json::from_str(&slow.json).unwrap();
    assert_eq!(slow["status"], "running", "{slow}");
    press(&mut bench, KeyCode::Char('/'));
    type_text(&mut bench, "*rejected*");
    press(&mut bench, KeyCode::Enter);
    bench.tick();
    let running = bench.render_text(120, 32);
    assert!(running.contains("Running search"), "{running}");
    press(&mut bench, KeyCode::Esc);
    assert!(bench.render_text(120, 32).contains("cancel requested"));
    bench.settle();
    let summary = bench.summary();
    let notice = summary["notice"].as_str().unwrap();
    assert!(notice.contains("Cancelled search"), "{notice}");
    assert_eq!(
        bench.active_handle(),
        at,
        "a cancelled search opens no view"
    );
    let _ = views_before;
    // The slow job of the other client is not affected, and the next search works.
    let other_done = loop {
        let status = call(
            bench.service(),
            "triager_job",
            json!({"v": 1, "job": slow["job"], "action": "status"}),
        );
        if !matches!(status["status"].as_str(), Some("waiting" | "running")) {
            break status;
        }
        std::thread::sleep(Duration::from_millis(20));
    };
    assert_eq!(other_done["status"], "completed", "{other_done}");
    // On the service's side the cancelled search committed nothing: the same search
    // made now as an MCP client reads the archive again and reuses no result.
    let again = call(
        bench.service(),
        "triager_select",
        json!({"v": 1, "scope": at, "producer": {"kind": "filter", "syntax": "glob",
               "query": "*rejected*"}}),
    );
    assert_eq!(again["cost"]["archive_scans"], 1, "{again}");
    assert!(again["cost"]["reused"].is_null(), "{again}");
    press(&mut bench, KeyCode::Char('/'));
    press(&mut bench, KeyCode::Enter);
    bench.settle();
    assert_ne!(
        bench.active_handle(),
        at,
        "the same search, not cancelled, opens a view"
    );
}
