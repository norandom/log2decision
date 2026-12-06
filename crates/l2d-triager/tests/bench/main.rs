//! Triager task 3.2, requirements 4.1, 5.1, 5.3, 5.4 and 6.3: the terminal workbench
//! over the service. Driven by keys in-process, it makes the tool calls an MCP client
//! makes and gets the same counts, ordered IDs and receipts; drawing at any size
//! makes no call; a running job is cancelled with Esc and commits nothing. Task 3.5:
//! Esc leaves an input before it cancels a job, and a values page that ends after the
//! analyst moved on is kept for its view and shown without another call.

#[path = "../support/mod.rs"]
mod support;

use std::time::Duration;

use crossterm::event::{KeyCode, KeyEvent, KeyModifiers};
use l2d_triager::bench::{Start, Workbench};
use l2d_triager::mcp;
use l2d_triager::service::Service;
use serde_json::{Value, json};
use support::{HostOptions, Orig, auth_entries, membership_line, oracle, start, write_archive};

mod drill;
mod esc;
mod jobs;
mod values;
mod walk;

fn c_file(universe: &[Orig]) -> String {
    universe
        .iter()
        .enumerate()
        .filter_map(|(index, original)| {
            let state = match index % 4 {
                0 => "in",
                1 => "out",
                2 => "abstain",
                _ => return None,
            };
            Some(membership_line(&original.id(), state))
        })
        .collect()
}

fn options(universe: &[Orig]) -> HostOptions {
    HostOptions {
        memberships: vec![("c".into(), c_file(universe))],
        inline_wait: Some(Duration::from_millis(20)),
        ..HostOptions::default()
    }
}

const RECIPE: &str = r#"{"tool":"triager_open","args":{"v":1,"source":{"ref":"private","entries":["*.log"]},"projections":{"fields":[{"name":"user","from":"kv"}]}},"bind":{"S":"snapshot"}}
{"tool":"triager_select","args":{"v":1,"scope":"$S","producer":{"kind":"score","model":"sum","top_k":40,"ties":"record_id_ascending"}},"bind":{"A":"set"}}
{"tool":"triager_select","args":{"v":1,"scope":"$S","producer":{"kind":"filter","syntax":"glob","query":"*login*"}},"bind":{"B":"set"}}
{"tool":"triager_select","args":{"v":1,"scope":"$S","producer":{"kind":"membership","ref":"c"}},"bind":{"C":"set"}}
"#;

/// Calls the service as an MCP client does and waits for a job to end.
fn call(service: &Service, tool: &str, args: Value) -> Value {
    let reply = mcp::settle(service, service.call(tool, &args));
    let value: Value = serde_json::from_str(&reply.json).unwrap();
    assert!(!reply.is_error, "{tool} {args}: {value}");
    value
}

/// Starts a slow job of another client on the snapshot of `source`, so jobs of the
/// workbench wait behind it. Each call needs a source not scored before in the session,
/// or the score is reused and nothing waits.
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

/// Options whose every scored batch takes 1.5 s: a job of another client holds the
/// worker that long, and the workbench's jobs wait behind it.
fn slow_options() -> HostOptions {
    HostOptions {
        inline_wait: Some(Duration::from_millis(20)),
        delay: Duration::from_millis(1500),
        ..HostOptions::default()
    }
}

fn press(bench: &mut Workbench, code: KeyCode) {
    assert!(!bench.press(KeyEvent::new(code, KeyModifiers::NONE)));
}

fn type_text(bench: &mut Workbench, text: &str) {
    for ch in text.chars() {
        press(bench, KeyCode::Char(ch));
    }
}

/// Every ID of a view, page by page, as an MCP client reads them.
fn ids(service: &Service, handle: &str) -> Vec<String> {
    let mut found = Vec::new();
    let mut cursor: Option<String> = None;
    loop {
        let mut args = json!({"v": 1, "handle": handle, "view": "records", "limit": 100});
        if let Some(cursor) = &cursor {
            args["cursor"] = json!(cursor);
        }
        let page = call(service, "triager_inspect", args);
        found.extend(
            page["rows"]
                .as_array()
                .unwrap()
                .iter()
                .map(|row| row["id"].as_str().unwrap().to_string()),
        );
        match page["page"]["next_cursor"].as_str() {
            Some(next) => cursor = Some(next.to_string()),
            None => return found,
        }
    }
}

fn work(service: &Service, snapshot: &str) -> (Value, u64) {
    let overview = call(
        service,
        "triager_inspect",
        json!({"v": 1, "handle": snapshot, "view": "overview"}),
    );
    (
        overview["activity"].clone(),
        overview["session"]["calls"].as_u64().unwrap(),
    )
}

fn opened(dir: &std::path::Path, options: &HostOptions) -> (Service, Vec<(String, Value)>) {
    let service = start(dir, "project-one", options).unwrap();
    let bound = mcp::run_requests_bound(&service, RECIPE.as_bytes(), std::io::sink()).unwrap();
    (service, bound)
}

/// Lines with a leading UTC timestamp, a host and a user, repeated across two entries,
/// so the projection has fields and time buckets.
fn timed_entries() -> Vec<(String, Vec<String>)> {
    let mut first = Vec::new();
    let mut second = Vec::new();
    for index in 0..300u32 {
        let line = format!(
            "2026-01-01T{:02}:{:02}:00Z host=h{} user=u{:02} {}",
            index % 6,
            index % 60,
            index % 4,
            index % 25,
            if index % 3 == 0 {
                "login failed"
            } else {
                "page served"
            }
        );
        if index % 2 == 0 {
            first.push(line);
        } else {
            second.push(line.clone());
            second.push(line);
        }
    }
    vec![("app/a.log".into(), first), ("app/b.log".into(), second)]
}

const TIMED_RECIPE: &str = r#"{"tool":"triager_open","args":{"v":1,"source":{"ref":"private","entries":["*.log"]},"projections":{"fields":[{"name":"host","from":"kv"},{"name":"user","from":"kv"}],"time":{"from":"text"}}},"bind":{"S":"snapshot"}}
{"tool":"triager_select","args":{"v":1,"scope":"$S","producer":{"kind":"score","model":"sum","top_k":60,"ties":"record_id_ascending"}},"bind":{"A":"set"}}
{"tool":"triager_select","args":{"v":1,"scope":"$S","producer":{"kind":"filter","syntax":"glob","query":"*login*"}},"bind":{"B":"set"}}
"#;

fn timed(options: &HostOptions) -> (tempfile::TempDir, Service, Vec<(String, Value)>) {
    let entries = timed_entries();
    let dir = tempfile::tempdir().unwrap();
    write_archive(&dir.path().join("private.zip"), &entries);
    write_archive(&dir.path().join("public.zip"), &entries);
    std::fs::create_dir_all(dir.path().join("allowed")).unwrap();
    write_archive(&dir.path().join("allowed").join("mine.zip"), &entries);
    let service = start(dir.path(), "project-one", options).unwrap();
    let bound =
        mcp::run_requests_bound(&service, TIMED_RECIPE.as_bytes(), std::io::sink()).unwrap();
    (dir, service, bound)
}

/// `start` (`2026-01-01THH:MM:SSZ`, within the fixture's one day) plus `seconds`.
fn plus_seconds(start: &str, seconds: u64) -> String {
    let at = |from: usize| start[from..from + 2].parse::<u64>().unwrap();
    let total = at(11) * 3600 + at(14) * 60 + at(17) + seconds;
    format!(
        "2026-01-01T{:02}:{:02}:{:02}Z",
        total / 3600,
        total % 3600 / 60,
        total % 60
    )
}
