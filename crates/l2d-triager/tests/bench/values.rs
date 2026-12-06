//! A values page that ends after the analyst moved on (task 3.5) is kept for its view:
//! Enter on the field then shows it without another call; Enter on another field of
//! the view asks for that field's page and leaves the kept one kept.

use super::*;

/// The events of the workbench's trace so far.
fn events(trace: &std::path::Path) -> Vec<Value> {
    std::fs::read_to_string(trace)
        .unwrap()
        .lines()
        .map(|line| serde_json::from_str(line).unwrap())
        .collect()
}

/// The `fields` calls of the trace: a values page, or the fields of a view.
fn fields_calls(trace: &std::path::Path) -> usize {
    events(trace)
        .iter()
        .filter(|event| {
            event["event"] == "call"
                && event["tool"] == "triager_inspect"
                && event["view"] == "fields"
        })
        .count()
}

/// The values pages that ended, in order: `values of FIELD`.
fn values_ended(trace: &std::path::Path) -> Vec<String> {
    events(trace)
        .iter()
        .filter_map(|event| event["op"].as_str())
        .filter(|op| op.starts_with("values of "))
        .map(str::to_string)
        .collect()
}

#[test]
fn enter_on_another_field_asks_for_its_page_and_the_kept_page_stays_kept() {
    let (dir, service, bound) = timed(&slow_options());
    let trace = dir.path().join("trace.jsonl");
    let mut bench =
        Workbench::new(service, Start::from_bindings(&bound).unwrap(), Some(&trace)).unwrap();
    bench.settle();
    press(&mut bench, KeyCode::Char('1'));
    bench.settle();
    let d = bench.active_handle().to_string();
    bench.render_text(120, 36);
    press(&mut bench, KeyCode::Tab);
    press(&mut bench, KeyCode::Tab);
    press(&mut bench, KeyCode::Down);

    // The page of the field waits behind another client's job and ends after the
    // analyst went back to the parent view: it is kept for A − B.
    hold_the_worker(
        &bench,
        json!({"ref": "public-fixture", "entries": ["*.log"]}),
    );
    press(&mut bench, KeyCode::Enter);
    bench.tick();
    press(&mut bench, KeyCode::Char('b'));
    bench.settle();
    let notice = bench.summary()["notice"].as_str().unwrap().to_string();
    let kept = notice
        .strip_prefix("The values of ")
        .and_then(|rest| rest.split_once(" are ready"))
        .map(|(field, _)| field.to_string())
        .unwrap_or_else(|| panic!("the page is announced: {notice}"));
    press(&mut bench, KeyCode::Char('v'));
    press(&mut bench, KeyCode::Down);
    press(&mut bench, KeyCode::Enter);
    assert_eq!(bench.active_handle(), d);
    assert!(!bench.busy());
    assert_eq!(values_ended(&trace), [format!("values of {kept}")]);

    // Enter on the next field: its page is asked for with one call, made while the
    // worker is held again, and shown when it ends.
    press(&mut bench, KeyCode::Down);
    hold_the_worker(
        &bench,
        json!({"path": dir.path().join("allowed").join("mine.zip"), "entries": ["*.log"]}),
    );
    let before = fields_calls(&trace);
    press(&mut bench, KeyCode::Enter);
    assert!(bench.busy(), "Enter on another field asks the service");
    bench.tick();
    let running = bench.render_text(120, 36);
    assert!(
        running.contains("Running values of") && !running.contains(&format!("values of {kept}")),
        "{running}"
    );
    assert_eq!(
        fields_calls(&trace),
        before + 1,
        "one call for the other field"
    );
    bench.settle();
    let ended = values_ended(&trace);
    assert_eq!(ended.len(), 2, "{ended:?}");
    assert_ne!(ended[1], ended[0], "the other field's page");
    let other = ended[1].strip_prefix("values of ").unwrap();
    let shown = bench.render_text(120, 36);
    assert!(
        shown.contains(&format!("{other} · ")) && shown.contains("values by occurrences"),
        "the other field's page is shown:\n{shown}"
    );

    // The page kept for the first field is still kept: back on that field, Enter shows
    // it without a call.
    press(&mut bench, KeyCode::Esc);
    press(&mut bench, KeyCode::Up);
    press(&mut bench, KeyCode::Enter);
    assert!(!bench.busy(), "the kept page made no call");
    let menu = bench.render_text(120, 36);
    assert!(
        menu.contains(&format!("{kept} · ")) && menu.contains("values by occurrences"),
        "{menu}"
    );
    assert_eq!(fields_calls(&trace), before + 1);
    assert_eq!(values_ended(&trace).len(), 2);
}

#[test]
fn a_values_page_that_ends_after_the_analyst_moved_on_is_kept_and_shown_without_a_call() {
    let (_dir, service, bound) = timed(&slow_options());
    let s = bound
        .iter()
        .find(|(name, _)| name == "S")
        .and_then(|(_, handle)| handle.as_str())
        .unwrap()
        .to_string();
    let mut bench = Workbench::new(service, Start::from_bindings(&bound).unwrap(), None).unwrap();
    bench.settle();
    press(&mut bench, KeyCode::Char('1'));
    bench.settle();
    let d = bench.active_handle().to_string();
    // The second field of the sidebar (the built-in `source` is the first); Tab reaches
    // the sidebar once it has been drawn.
    bench.render_text(120, 36);
    press(&mut bench, KeyCode::Tab);
    press(&mut bench, KeyCode::Tab);
    press(&mut bench, KeyCode::Down);

    // The values page waits behind another client's job; the analyst goes back to the
    // parent view meanwhile.
    hold_the_worker(
        &bench,
        json!({"ref": "public-fixture", "entries": ["*.log"]}),
    );
    press(&mut bench, KeyCode::Enter);
    bench.tick();
    let running = bench.render_text(120, 36);
    assert!(running.contains("Running values of"), "{running}");
    press(&mut bench, KeyCode::Char('b'));
    assert_ne!(bench.active_handle(), d);
    bench.settle();
    assert_ne!(
        bench.active_handle(),
        d,
        "the page did not pull the analyst back"
    );
    let notice = bench.summary()["notice"].as_str().unwrap().to_string();
    let field = notice
        .strip_prefix("The values of ")
        .and_then(|rest| rest.split_once(" are ready"))
        .map(|(field, _)| field.to_string())
        .unwrap_or_else(|| panic!("the page is announced: {notice}"));

    // Back to A − B from the list of views: the view is loaded, so that makes no call.
    press(&mut bench, KeyCode::Char('v'));
    press(&mut bench, KeyCode::Down);
    press(&mut bench, KeyCode::Enter);
    assert_eq!(bench.active_handle(), d);
    assert!(!bench.busy());

    // Enter on the field shows the kept page: an overview read reports the calls before
    // itself, so between two reads the session counts only the first of them, and no
    // `triager_inspect` (and no other call) was made.
    let (activity_before, calls_before) = work(bench.service(), &s);
    press(&mut bench, KeyCode::Enter);
    assert!(!bench.busy(), "Enter on the field asks the service again");
    let menu = bench.render_text(120, 36);
    let (activity_after, calls_after) = work(bench.service(), &s);
    assert_eq!(calls_after, calls_before + 1, "the kept page made no call");
    assert_eq!(activity_after, activity_before);
    assert!(
        menu.contains(&format!("{field} · ")) && menu.contains("values by occurrences"),
        "{menu}"
    );
    // It is the page an MCP client reads.
    let page = call(
        bench.service(),
        "triager_inspect",
        json!({"v": 1, "handle": d, "view": "fields", "field": field, "limit": 50}),
    );
    let total = page["page"]["values_total"].as_u64().unwrap();
    assert!(menu.contains(&format!(" of {total} values")), "{menu}");
    let first = page["field"]["values"][0]["value"].as_str().unwrap();
    assert!(menu.contains(first), "{first} in\n{menu}");

    // A value of the kept page drills as one of a fresh page does.
    press(&mut bench, KeyCode::Enter);
    bench.settle();
    let drilled = bench.summary();
    assert_eq!(
        drilled["view"]["title"],
        format!("{field} = {first}"),
        "{drilled}"
    );
    let refined = call(
        bench.service(),
        "triager_refine",
        json!({"v": 1, "set": d, "action": {"kind": "field", "field": field,
               "value": first}}),
    );
    assert_eq!(drilled["view"]["handle"], refined["view"], "{refined}");
}
