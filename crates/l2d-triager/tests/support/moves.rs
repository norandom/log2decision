//! The setup the tests of task 3.4 share (service_move.rs, service_move_memory.rs):
//! two snapshots of one archive, a score selection A, a filter selection B, the view
//! A - B and four occurrence projections of the first snapshot, every table in memory,
//! and the re-scan that does not fit beside them.

use l2d_triager::service::Service;
use serde_json::{Value, json};

use super::{HostOptions, MIB, config, start, write_archive};

/// Lines of each of the two entries; half of the second entry's lines repeat the
/// first's, so an original is read on two hosts and two days.
pub const LINES: usize = 125_000;
/// What the last job of the setup takes beyond what it keeps, and the most the
/// trigger may find left beside the committed tables: its dictionaries alone ask for
/// more than this.
pub const ROOM: u64 = 3 * MIB / 2;

pub fn entries() -> Vec<(String, Vec<String>)> {
    (0..2)
        .map(|entry| {
            let lines = (0..LINES)
                .map(|line| {
                    let key = if entry == 1 && line % 2 == 0 {
                        line
                    } else {
                        line + entry * LINES
                    };
                    format!(
                        "2026-01-0{}T{:02}:{:02}:00Z login user=u{:03} src=10.{}.{} svc=s{:02} n={key}",
                        1 + key % 3,
                        key % 24,
                        key % 60,
                        key % 400,
                        key % 250,
                        key % 199,
                        key % 40
                    )
                })
                .collect();
            (
                format!("logs/host-{entry}/2026-01-0{}.log", entry + 1),
                lines,
            )
        })
        .collect()
}

/// The fields every re-scan of the first snapshot adds, one at a time: four
/// projections of growing width, each placed in memory, the first three superseded.
/// All are read from the text: a capture over entry paths holds a compiled expression
/// through the read, which the setup's last read would have to find room for.
pub const FIELDS: [&str; 4] = ["user", "src", "svc", "n"];

pub fn field(name: &str) -> Value {
    json!({"name": name, "from": "kv"})
}

/// What one host made, by name.
pub struct Made {
    pub snapshot: String,
    pub other: String,
    pub sets: Value,
    pub view: String,
    pub a: String,
    pub projections: Vec<Value>,
}

pub fn call(service: &Service, tool: &str, args: Value) -> Value {
    let reply = service.call(tool, &args);
    let mut value: Value = serde_json::from_str(&reply.json).unwrap();
    if value["status"] == "running" {
        let job = value["job"].as_str().unwrap().to_string();
        let started = std::time::Instant::now();
        loop {
            let reply = service.call(
                "triager_job",
                &json!({"v": 1, "job": job, "action": "status"}),
            );
            let status: Value = serde_json::from_str(&reply.json).unwrap();
            match status["status"].as_str().unwrap() {
                "waiting" | "running" | "cancel_requested" => {}
                "completed" => {
                    value = status["result"].clone();
                    break;
                }
                _ => {
                    value = json!({"status": "error", "error": status["error"].clone()});
                    break;
                }
            }
            assert!(started.elapsed() < std::time::Duration::from_secs(300));
            std::thread::sleep(std::time::Duration::from_millis(2));
        }
    }
    value
}

pub fn ok(service: &Service, tool: &str, args: Value) -> Value {
    let value = call(service, tool, args.clone());
    assert!(
        matches!(value["status"].as_str(), Some("ready" | "time_unavailable")),
        "{tool} {args}: {value}"
    );
    value
}

/// The two snapshots, A, B, A - B and four projections of the first snapshot, the
/// widest last.
pub fn setup(service: &Service) -> Made {
    let opened = ok(
        service,
        "triager_open",
        json!({"v": 1, "source": {"ref": "private"}, "projections": {
            "fields": [field(FIELDS[0])], "time": {"from": "text"}, "max_values": 64}}),
    );
    let snapshot = opened["snapshot"].as_str().unwrap().to_string();
    let other = ok(
        service,
        "triager_open",
        json!({"v": 1, "source": {"ref": "private", "entries": ["logs/host-0/*"]}}),
    )["snapshot"]
        .as_str()
        .unwrap()
        .to_string();
    let a = ok(
        service,
        "triager_select",
        json!({"v": 1, "scope": snapshot, "producer": {
            "kind": "score", "model": "sum", "top_k": 5_000, "ties": "record_id_ascending"}}),
    );
    let b = ok(
        service,
        "triager_select",
        json!({"v": 1, "scope": snapshot, "producer": {
            "kind": "filter", "syntax": "regex", "query": "user=u0[0-4][0-9] "}}),
    );
    let sets = json!({"a": a["set"], "b": b["set"]});
    let view = ok(
        service,
        "triager_compose",
        json!({"v": 1, "mode": "view", "snapshot": snapshot, "sets": sets,
               "expr": {"difference": ["a", "b"]}}),
    )["view"]
        .as_str()
        .unwrap()
        .to_string();
    let named = |made: &Value| {
        json!({"projection": made["projection"], "revision": made["revision"],
               "table": made["table"]})
    };
    let mut projections = vec![named(&opened["projection"])];
    for added in &FIELDS[1..] {
        let rescanned = ok(
            service,
            "triager_open",
            json!({"v": 1, "snapshot": snapshot, "projections": {
                "fields": [field(added)], "max_values": 64}}),
        );
        projections.push(named(&rescanned));
    }
    Made {
        snapshot,
        other,
        sets,
        view,
        a: a["set"].as_str().unwrap().to_string(),
        projections,
    }
}

/// The trigger: a re-scan of the second snapshot whose dictionaries, of `max_values`
/// values for each of `fields`, are asked for whole before it reads.
pub fn rescan_other(service: &Service, made: &Made, fields: &[&str], max_values: u64) -> Value {
    call(
        service,
        "triager_open",
        json!({"v": 1, "snapshot": made.other, "projections": {
            "fields": fields.iter().map(|name| field(name)).collect::<Vec<_>>(),
            "max_values": max_values}}),
    )
}

/// A re-scan that fits once the committed tables are on disk: its dictionaries ask for
/// 2.6 MiB, more than [`ROOM`].
pub fn trigger(service: &Service, made: &Made) -> Value {
    rescan_other(service, made, &FIELDS, 1_000)
}

/// A re-scan whose dictionaries ask for 124.1 MiB under [`ROOMY`]: 26.6 MiB more than is
/// left beside the committed tables, which take 33.1 MiB, so a move covers what it asks
/// for first. Its read then finds too little beside the dictionaries.
pub fn short_after_moving(service: &Service, made: &Made) -> Value {
    rescan_other(service, made, &FIELDS, 100_000)
}

/// A re-scan whose dictionaries ask for about 248 MiB: more than [`ROOMY`] leaves with
/// every table on disk. Fields the records do not have take their share as well.
pub fn too_large(service: &Service, made: &Made) -> Value {
    rescan_other(
        service,
        made,
        &["user", "src", "svc", "n", "w", "x", "y", "z"],
        100_000,
    )
}

/// Drops what depends on when and how a result was computed: costs, the server's
/// counters, and where tables are.
pub fn stable(mut value: Value) -> Value {
    fn strip(value: &mut Value) {
        match value {
            Value::Object(fields) => {
                for volatile in ["cost", "activity", "session", "tables", "disclosure"] {
                    fields.remove(volatile);
                }
                fields.values_mut().for_each(strip);
            }
            Value::Array(items) => items.iter_mut().for_each(strip),
            _ => {}
        }
    }
    strip(&mut value);
    value
}

/// Every page of records of `handle`, `limit` at a time.
pub fn records(service: &Service, handle: &str, sets: &Value, limit: u64) -> Vec<Value> {
    let mut rows = Vec::new();
    let mut cursor: Option<String> = None;
    loop {
        let mut args =
            json!({"v": 1, "handle": handle, "view": "records", "limit": limit, "sets": sets});
        if let Some(cursor) = &cursor {
            args["cursor"] = json!(cursor);
        }
        let page = ok(service, "triager_inspect", args);
        rows.extend(page["rows"].as_array().unwrap().iter().cloned());
        match page["page"]["next_cursor"].as_str() {
            Some(next) => cursor = Some(next.to_string()),
            None => return rows,
        }
    }
}

/// What the inline reads give: regions, pages and overviews. They run on the calling
/// thread, beside a job.
pub fn inline_reads(service: &Service, made: &Made) -> Value {
    let inspect = |args: Value| stable(ok(service, "triager_inspect", args));
    let overview = |handle: &str| inspect(json!({"v": 1, "handle": handle, "view": "overview"}));
    json!({
        "regions": inspect(json!({"v": 1, "handle": made.snapshot, "view": "regions",
                                  "sets": made.sets})),
        "view": overview(&made.view),
        "a": overview(&made.a),
        "view_rows": records(service, &made.view, &made.sets, 100),
        "a_rows": records(service, &made.a, &made.sets, 97),
    })
}

/// Everything read from the committed tables: the inline reads, and the fields,
/// histogram and evidence views of the projection.
pub fn reads(service: &Service, made: &Made) -> Value {
    let mut all = inline_reads(service, made);
    let view = |handle: &str, view: &str, extra: Value| {
        let mut args = json!({"v": 1, "handle": handle, "view": view});
        for (key, value) in extra.as_object().unwrap() {
            args[key] = value.clone();
        }
        stable(ok(service, "triager_inspect", args))
    };
    all["fields"] = view(&made.snapshot, "fields", json!({}));
    all["users"] = view(
        &made.snapshot,
        "fields",
        json!({"field": "user", "limit": 100}),
    );
    all["services"] = view(&made.view, "fields", json!({"field": "svc"}));
    all["histogram"] = view(
        &made.snapshot,
        "histogram",
        json!({"bucket_seconds": 3_600}),
    );
    all["view_histogram"] = view(&made.view, "histogram", json!({}));
    let first = all["view_rows"][0]["id"].clone();
    all["evidence"] = view(
        &made.view,
        "evidence",
        json!({"record": first, "sets": made.sets}),
    );
    all
}

pub fn moved_tables(service: &Service, made: &Made) -> u64 {
    ok(
        service,
        "triager_inspect",
        json!({"v": 1, "handle": made.snapshot, "view": "overview"}),
    )["activity"]["tables_moved_to_disk"]
        .as_u64()
        .unwrap_or(0)
}

/// What the setup holds under a generous limit, the adapter's share included.
pub fn held_by_setup(dir: &std::path::Path, options: &HostOptions) -> u64 {
    let service = start(dir, "move", options).unwrap();
    setup(&service);
    let held = service.held_bytes();
    drop(service);
    let _ = std::fs::remove_dir_all(dir.join("work"));
    held
}

pub fn fixture() -> tempfile::TempDir {
    let dir = tempfile::tempdir().unwrap();
    let entries = entries();
    write_archive(&dir.path().join("private.zip"), &entries);
    write_archive(&dir.path().join("public.zip"), &entries);
    std::fs::create_dir_all(dir.path().join("allowed")).unwrap();
    dir
}

/// A service under `options` that states `free_disk` as the free disk, set up, with
/// every table in memory and nothing moved.
pub fn serve(
    dir: &std::path::Path,
    options: &HostOptions,
    free_disk: Option<u64>,
) -> (Service, Made) {
    let mut config = config(dir, "move", options);
    config.free_disk_bytes = free_disk;
    let service = Service::start(
        config,
        super::budget(options),
        Box::new(super::TestScorers {
            delay: std::time::Duration::ZERO,
        }),
    )
    .unwrap();
    let made = setup(&service);
    assert_eq!(moved_tables(&service, &made), 0);
    for projection in &made.projections {
        assert_eq!(projection["table"]["on_disk"], false, "{projection}");
    }
    (service, made)
}

/// A service whose limit leaves [`ROOM`] beside what the setup holds, set up.
pub fn tight(dir: &std::path::Path, batch_rows: Option<u64>) -> (Service, Made) {
    let generous = HostOptions {
        usable: 512 * MIB,
        batch_rows,
        ..HostOptions::default()
    };
    let held = held_by_setup(dir, &generous);
    let (service, made) = serve(
        dir,
        &HostOptions {
            usable: held + ROOM,
            ..generous
        },
        None,
    );
    // Every table was placed in memory as under the generous limit; only the lengths
    // of the figures in the results differ.
    assert!(
        service.held_bytes().abs_diff(held) < 16 * 1024,
        "the setup holds {} bytes, and {held} under the generous limit",
        service.held_bytes()
    );
    (service, made)
}

/// A limit that admits the setup without spilling its reads, and not [`too_large`].
pub const ROOMY: u64 = 160 * MIB;
