//! A values page that ends after the analyst moved on (task 3.5) is kept for its view:
//! Enter on the field then shows it without another call.

use super::*;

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
