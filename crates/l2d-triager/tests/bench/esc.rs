//! Esc while a job runs (task 3.5): in an input (search, budget) the first Esc leaves
//! the input and the job keeps running, the second cancels it; no typed text becomes a
//! command. Without an input, or without a job, Esc keeps its meaning.

use super::*;

/// The workbench on the timed fixture with slow scoring, at A − B (frame 1).
fn at_a_minus_b() -> (tempfile::TempDir, Workbench, String) {
    let (dir, service, bound) = timed(&slow_options());
    let mut bench = Workbench::new(service, Start::from_bindings(&bound).unwrap(), None).unwrap();
    bench.settle();
    press(&mut bench, KeyCode::Char('1'));
    bench.settle();
    let d = bench.active_handle().to_string();
    (dir, bench, d)
}

/// Starts the drill of `key` from the active view; it waits behind the other client's
/// job, so it is still running when this returns.
fn drill_waits(bench: &mut Workbench, key: char) {
    press(bench, KeyCode::Char(key));
    bench.tick();
    let screen = bench.render_text(120, 36);
    assert!(
        screen.contains("Running") && screen.contains("· job ·"),
        "{screen}"
    );
}

fn notice(bench: &mut Workbench) -> String {
    bench.summary()["notice"].as_str().unwrap().to_string()
}

/// The titles of the views of this session, as `v` lists them.
fn views(bench: &mut Workbench) -> String {
    press(bench, KeyCode::Char('v'));
    let views = bench.render_text(120, 36);
    press(bench, KeyCode::Esc);
    views
}

#[test]
fn esc_in_an_input_leaves_it_first_and_a_second_esc_cancels_the_job() {
    let (dir, mut bench, d) = at_a_minus_b();

    // The search input: letters that are commands in browse mode are typed as text.
    hold_the_worker(
        &bench,
        json!({"ref": "public-fixture", "entries": ["*.log"]}),
    );
    drill_waits(&mut bench, '2');
    press(&mut bench, KeyCode::Char('/'));
    type_text(&mut bench, "q1sb");
    press(&mut bench, KeyCode::Esc);
    let left = bench.render_text(120, 36);
    assert!(
        !left.contains("Enter runs"),
        "the first Esc leaves the search:\n{left}"
    );
    assert!(
        left.contains("Running") && left.contains("· job ·") && !left.contains("cancel requested"),
        "the job keeps running:\n{left}"
    );
    assert!(left.contains("q1sb"), "the draft is kept, not run:\n{left}");
    assert!(bench.busy());
    press(&mut bench, KeyCode::Esc);
    assert!(
        bench.render_text(120, 36).contains("cancel requested"),
        "the second Esc cancels the job"
    );
    bench.settle();
    let cancelled = notice(&mut bench);
    assert!(cancelled.contains("Cancelled a in · b in"), "{cancelled}");
    assert_eq!(bench.active_handle(), d, "neither Esc went back or drilled");
    // The views listed are the snapshot and A − B: none was opened from A − B (#1).
    let listed = views(&mut bench);
    assert!(
        listed.contains("1 a in · b out") && !listed.contains("(from #1)"),
        "no view was opened:\n{listed}"
    );

    // The budget input: its text is never allocated.
    hold_the_worker(
        &bench,
        json!({"path": dir.path().join("allowed").join("mine.zip"), "entries": ["*.log"]}),
    );
    drill_waits(&mut bench, '3');
    press(&mut bench, KeyCode::Char('f'));
    type_text(&mut bench, "q1sb");
    assert!(
        bench
            .render_text(120, 36)
            .contains("Allocate final work set")
    );
    press(&mut bench, KeyCode::Esc);
    let left = bench.render_text(120, 36);
    assert!(
        !left.contains("Allocate final work set"),
        "the first Esc leaves the budget:\n{left}"
    );
    assert!(
        left.contains("· job ·") && !left.contains("cancel requested"),
        "the job keeps running:\n{left}"
    );
    press(&mut bench, KeyCode::Esc);
    assert!(bench.render_text(120, 36).contains("cancel requested"));
    bench.settle();
    let cancelled = notice(&mut bench);
    assert!(cancelled.contains("Cancelled a out · b in"), "{cancelled}");
    assert_eq!(bench.active_handle(), d, "nothing was allocated");
    let listed = views(&mut bench);
    assert!(
        listed.contains("1 a in · b out") && !listed.contains("(from #1)"),
        "no allocation or drill was opened:\n{listed}"
    );
    assert!(!notice(&mut bench).contains("Saved"));
}

/// With a cancel already requested, an input opened meanwhile does not say that a
/// second Esc cancels, nor that Esc cancels: there Esc leaves the input, and once it is
/// left the status line says what it says of a pending cancel.
#[test]
fn an_input_opened_while_a_cancel_is_pending_does_not_offer_to_cancel_again() {
    let (_dir, mut bench, d) = at_a_minus_b();
    hold_the_worker(
        &bench,
        json!({"ref": "public-fixture", "entries": ["*.log"]}),
    );
    drill_waits(&mut bench, '2');
    press(&mut bench, KeyCode::Esc);
    assert!(bench.render_text(120, 36).contains("cancel requested"));
    press(&mut bench, KeyCode::Char('/'));
    type_text(&mut bench, "x");
    let screen = bench.render_text(120, 36);
    assert!(
        screen.contains("Enter runs"),
        "the search is open:\n{screen}"
    );
    assert!(
        screen.contains("· cancel requested · Esc leaves the input")
            && !screen.contains("Esc cancels")
            && !screen.contains("second Esc"),
        "the pending cancel is shown, and what Esc does in the input:\n{screen}"
    );
    press(&mut bench, KeyCode::Esc);
    let screen = bench.render_text(120, 36);
    assert!(
        !screen.contains("Enter runs") && screen.contains("· cancel requested · Esc cancels"),
        "the input is left and the pending cancel is shown as before:\n{screen}"
    );
    bench.settle();
    assert!(notice(&mut bench).contains("Cancelled a in · b in"));
    assert_eq!(bench.active_handle(), d, "nothing was drilled");
}

#[test]
fn esc_without_an_input_or_without_a_job_keeps_its_meaning() {
    let (_dir, mut bench, d) = at_a_minus_b();

    // A job runs and no input is open: Esc cancels it and stays on the view.
    hold_the_worker(
        &bench,
        json!({"ref": "public-fixture", "entries": ["*.log"]}),
    );
    drill_waits(&mut bench, '2');
    press(&mut bench, KeyCode::Esc);
    assert!(bench.render_text(120, 36).contains("cancel requested"));
    bench.settle();
    assert!(notice(&mut bench).contains("Cancelled a in · b in"));
    assert_eq!(
        bench.active_handle(),
        d,
        "Esc cancelled and did not go back"
    );

    // No job: Esc leaves an input, a menu, the help or a dialog, and in browse mode it
    // goes back to the parent view.
    assert!(!bench.busy());
    press(&mut bench, KeyCode::Char('/'));
    type_text(&mut bench, "x");
    press(&mut bench, KeyCode::Esc);
    assert!(!bench.render_text(120, 36).contains("Enter runs"));
    assert_eq!(
        bench.active_handle(),
        d,
        "leaving the search stays on the view"
    );
    for (key, shown) in [
        ('f', "Allocate final work set"),
        ('?', "Keys · any other key closes"),
        ('v', "Views of this session"),
    ] {
        press(&mut bench, KeyCode::Char(key));
        assert!(
            bench.render_text(120, 36).contains(shown),
            "{key} opens {shown}"
        );
        press(&mut bench, KeyCode::Esc);
        let screen = bench.render_text(120, 36);
        assert!(!screen.contains(shown), "Esc closes {shown}:\n{screen}");
        assert_eq!(bench.active_handle(), d);
    }
    assert!(!bench.busy(), "no Esc made a call");
    press(&mut bench, KeyCode::Esc);
    assert_ne!(bench.active_handle(), d, "Esc in browse mode goes back");
    assert_eq!(bench.summary()["view"]["kind"], "snapshot", "to the parent");
}
