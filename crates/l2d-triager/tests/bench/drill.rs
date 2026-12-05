//! A time-bucket drill in the workbench is the refine an MCP client makes.

use super::*;

#[test]
fn a_time_bucket_drill_is_the_refine_an_mcp_client_makes() {
    let options = HostOptions {
        inline_wait: Some(Duration::from_millis(20)),
        ..HostOptions::default()
    };
    let (_dir, service, bound) = timed(&options);
    let mut bench = Workbench::new(service, Start::from_bindings(&bound).unwrap(), None).unwrap();
    bench.settle();
    press(&mut bench, KeyCode::Char('1'));
    bench.settle();
    let d = bench.active_handle().to_string();
    let screen = bench.render_text(120, 36);
    let histogram = call(
        bench.service(),
        "triager_inspect",
        json!({"v": 1, "handle": d, "view": "histogram"}),
    );
    let first = &histogram["time"]["buckets"][0];
    let width = histogram["time"]["bucket_seconds"].as_u64().unwrap();
    assert!(
        screen.contains(&format!("Time UTC · {width} s buckets")),
        "{screen}"
    );
    press(&mut bench, KeyCode::Char('t'));
    let menu = bench.render_text(120, 36);
    assert!(
        menu.contains(&format!("Time buckets of {width} s (UTC)")),
        "{menu}"
    );
    press(&mut bench, KeyCode::Enter);
    bench.settle();
    let start_text = first["start"].as_str().unwrap();
    let refined = call(
        bench.service(),
        "triager_refine",
        json!({"v": 1, "set": d, "action": {"kind": "time", "start": start_text,
               "end": plus_seconds(start_text, width)}}),
    );
    assert_eq!(bench.active_handle(), refined["view"], "{refined}");
    let summary = bench.summary();
    assert_eq!(
        summary["members"]["distinct_originals"],
        refined["counts"]["in"]
    );
    assert_eq!(
        summary["members"]["distinct_originals"], first["distinct_originals"],
        "a bucket's originals are the drilled view's"
    );
    assert!(
        bench.render_text(120, 36).contains("matching occ."),
        "the drilled view states its matching occurrences apart"
    );
}
