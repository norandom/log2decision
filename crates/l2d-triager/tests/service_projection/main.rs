//! Triager task 3.1: occurrence-aware field, time and record views (requirements 1.3,
//! 2.4, 4.3, 5.2, 6.1, 6.3 and 6.4), driven through `Service::call` and compared with
//! an oracle computed from the archive's lines without the product's extraction.
//!
//! One original is read from several hosts and on several days; records miss a
//! field, carry an overlong value, an unreadable or a missing timestamp; a field has
//! more values than it retains; and a field or time view drills back to every
//! occurrence of an original in the wider scope.

#[path = "../support/mod.rs"]
mod support;

use std::collections::{BTreeMap, BTreeSet};

use l2d_core::ArchivePosition;
use l2d_triager::scope::IndexPlacement;
use l2d_triager::service::{DisclosureProfile, TablePlacement};
use serde_json::{Value, json};
use support::{Host, HostOptions, write_archive};

mod fields;
mod hosts;
mod timestamps;

/// The archive of the hosts: `logs/HOST/DAY.log`, the same text on several hosts and
/// days, an entry whose name is no date and one whose date does not exist.
fn hosts() -> Vec<(String, Vec<String>)> {
    let repeated = "login ok user=u1 status=200".to_string();
    vec![
        (
            "logs/alpha/2026-01-01.log".into(),
            vec![
                repeated.clone(),
                "login failed user=u2 status=500".into(),
                "cron run status=ok".into(),
                repeated.clone(),
            ],
        ),
        (
            "logs/beta/2026-01-01.log".into(),
            vec![repeated.clone(), "disk warn free=3".into()],
        ),
        (
            "logs/alpha/2026-01-02.log".into(),
            vec![
                repeated.clone(),
                "login failed user=u3 status=500".into(),
                format!("login ok user={} status=200", "x".repeat(300)),
            ],
        ),
        (
            "logs/gamma/undated.log".into(),
            vec![repeated.clone(), "cron run status=ok".into()],
        ),
        ("logs/beta/2026-02-30.log".into(), vec![repeated]),
        ("notes.txt".into(), vec!["ignored user=zz status=1".into()]),
    ]
}

/// One occurrence as the oracle reads it.
#[derive(Debug, Clone)]
struct Occ {
    original: u64,
    entry: String,
    host: Option<String>,
    day: Option<Result<i64, ()>>,
    text: String,
}

/// The value of `key` in a record of space-separated `key=value` tokens.
fn token(text: &str, key: &str) -> Option<String> {
    text.split(' ')
        .find_map(|part| part.strip_prefix(&format!("{key}=")))
        .map(str::to_string)
}

fn days(year: i64, month: i64, day: i64) -> Option<i64> {
    let lengths = [31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31];
    if !(1..=12).contains(&month) || day < 1 || day > lengths[month as usize - 1] {
        return None;
    }
    // Days since 1970-01-01, for the years of the fixture.
    let mut total = 0;
    for y in 1970..year {
        total += if y % 4 == 0 { 366 } else { 365 };
    }
    for m in 1..month {
        total += lengths[m as usize - 1] + i64::from(m == 2 && year % 4 == 0);
    }
    Some(total + day - 1)
}

fn occurrences(entries: &[(String, Vec<String>)]) -> Vec<Occ> {
    let mut first: BTreeMap<&str, u64> = BTreeMap::new();
    let mut found = Vec::new();
    for (index, (name, lines)) in entries.iter().enumerate() {
        if !name.ends_with(".log") {
            continue;
        }
        for (line, text) in lines.iter().enumerate() {
            let position = ArchivePosition {
                entry: index as u32,
                line: line as u64 + 1,
            }
            .pack();
            let original = *first.entry(text.as_str()).or_insert(position);
            let file = name.rsplit('/').next().unwrap();
            let day = file.strip_suffix(".log").and_then(|stem| {
                let parts: Vec<&str> = stem.split('-').collect();
                (parts.len() == 3 && parts[0].len() == 4).then(|| {
                    let number = |part: &str| part.parse::<i64>().unwrap();
                    days(number(parts[0]), number(parts[1]), number(parts[2]))
                        .map(|day| day * 86_400)
                        .ok_or(())
                })
            });
            found.push(Occ {
                original,
                entry: name.clone(),
                host: name.split('/').nth(1).map(str::to_string),
                day,
                text: text.clone(),
            });
        }
    }
    found
}

/// Occurrences and distinct originals of `occurrences` that `keep`.
fn counted(occurrences: &[Occ], keep: impl Fn(&Occ) -> bool) -> (u64, u64) {
    let kept: Vec<&Occ> = occurrences.iter().filter(|occ| keep(occ)).collect();
    let originals: BTreeSet<u64> = kept.iter().map(|occ| occ.original).collect();
    (originals.len() as u64, kept.len() as u64)
}

fn pair(value: &Value) -> (u64, u64) {
    (
        value["distinct_originals"]
            .as_u64()
            .unwrap_or_else(|| panic!("{value}")),
        value["occurrences"]
            .as_u64()
            .unwrap_or_else(|| panic!("{value}")),
    )
}

const HOSTS_PROJECTION: &str = r#"{
    "fields": [{"name": "host", "from": "entry", "capture": "^logs/([^/]+)/"},
               {"name": "user", "from": "kv"}],
    "time": {"from": "entry", "capture": "(\\d{4}-\\d{2}-\\d{2})\\.log$", "format": "date"}
}"#;

fn open_projected(host: &Host, projections: &Value) -> Value {
    host.ok(
        "triager_open",
        json!({"v": 1, "source": {"ref": "private", "entries": ["*.log"]},
               "projections": projections}),
    )
}

fn inspect(host: &Host, handle: &str, view: &str, extra: Value) -> Value {
    let mut args = json!({"v": 1, "handle": handle, "view": view});
    for (key, value) in extra.as_object().unwrap() {
        args[key] = value.clone();
    }
    host.ok("triager_inspect", args)
}

fn field<'v>(summary: &'v Value, name: &str) -> &'v Value {
    summary["fields"]
        .as_array()
        .unwrap()
        .iter()
        .find(|field| field["field"] == name)
        .unwrap_or_else(|| panic!("{name} in {summary}"))
}

fn values(page: &Value) -> BTreeMap<String, (u64, u64)> {
    page["field"]["values"]
        .as_array()
        .unwrap()
        .iter()
        .map(|row| (row["value"].as_str().unwrap().to_string(), pair(row)))
        .collect()
}

fn drill(host: &Host, set: &str, action: Value) -> Value {
    host.ok(
        "triager_refine",
        json!({"v": 1, "set": set, "action": action}),
    )
}
