//! Timestamps: missing and unreadable values counted apart, a declared timestamp
//! without a valid value, and the scan an undeclared one states.

use super::*;

#[test]
fn timestamps_of_the_text_count_missing_and_unreadable_values_apart() {
    let lines: Vec<String> = [
        "2026-01-01T00:10:00Z login ok user=a",
        "2026-01-01T00:50:00Z login ok user=b",
        "2026-01-01T02:05:00+01:00 login failed user=a",
        "2026-01-01 00:20:00 login ok user=c",
        "login without time user=d",
        "2026-01-01T00:10:00Z login ok user=a",
        "[2026-01-01 00:59:59Z] bracketed user=e",
    ]
    .iter()
    .map(|line| line.to_string())
    .collect();
    let entries = vec![("app/text.log".to_string(), lines)];
    let host = Host::new(&entries, HostOptions::default());
    let opened = open_projected(
        &host,
        &json!({"fields": [{"name": "user", "from": "kv"}], "time": {"from": "text"}}),
    );
    let snapshot = opened["snapshot"].as_str().unwrap();
    let histogram = inspect(
        &host,
        snapshot,
        "histogram",
        json!({"bucket_seconds": 3_600}),
    );
    let time = &histogram["time"];
    let buckets = time["buckets"].as_array().unwrap();
    assert_eq!(buckets.len(), 2, "{histogram}");
    assert_eq!(buckets[0]["start"], "2026-01-01T00:00:00Z");
    // a at 00:10 twice (one original), b at 00:50 and e at 00:59:59.
    assert_eq!(pair(&buckets[0]), (3, 4));
    assert_eq!(pair(&buckets[1]), (1, 1));
    assert_eq!(pair(&time["missing_time"]), (1, 1));
    assert_eq!(pair(&time["invalid_time"]), (1, 1));
    assert_eq!(time["observed"]["earliest"], "2026-01-01T00:10:00Z");
    assert_eq!(time["observed"]["latest"], "2026-01-01T01:05:00Z");
    // Automatic width: the smallest of the widths that draws the range in 100 buckets.
    let automatic = inspect(&host, snapshot, "histogram", json!({}));
    assert_eq!(automatic["time"]["bucket_seconds"], 60);
    assert_eq!(automatic["time"]["buckets"].as_array().unwrap().len(), 56);
    // A width that draws more than 100 buckets is refused with the one that fits.
    let (code, message) = host.err(
        "triager_inspect",
        json!({"v": 1, "handle": snapshot, "view": "histogram", "bucket_seconds": 1}),
    );
    assert_eq!(code, "too_many_buckets");
    assert!(message.contains("60 s"), "{message}");
    // A bucket of the histogram as a child view.
    let first = drill(
        &host,
        snapshot,
        json!({"kind": "time", "start": "2026-01-01T00:00:00Z", "end": "2026-01-01T01:00:00Z"}),
    );
    assert_eq!(first["counts"]["in"], 3);
    assert_eq!(first["matching_occurrences"]["in"], 4);
    let (code, _) = host.err(
        "triager_refine",
        json!({"v": 1, "set": snapshot,
               "action": {"kind": "time", "start": "2026-01-01T00:00:00", "end": "2026-01-01T01:00:00Z"}}),
    );
    assert_eq!(
        code, "invalid_arguments",
        "a time without a zone is no bucket boundary"
    );
}

#[test]
fn a_declared_timestamp_without_a_valid_value_offers_the_entries_as_a_labelled_alternative() {
    let entries = hosts();
    let oracle = occurrences(&entries);
    let host = Host::new(&entries, HostOptions::default());
    // The records of the hosts archive have no leading timestamp: the declared one is
    // missing on every occurrence.
    let opened = open_projected(
        &host,
        &json!({"fields": [{"name": "user", "from": "kv"}], "time": {"from": "text"}}),
    );
    let snapshot = opened["snapshot"].as_str().unwrap();
    let histogram = inspect(&host, snapshot, "histogram", json!({"limit": 2}));
    assert_eq!(histogram["status"], "time_unavailable", "{histogram}");
    assert_eq!(histogram["time"]["available"], false);
    assert_eq!(histogram["time"]["declared"]["from"], "text");
    assert_eq!(
        histogram["time"]["reason"],
        "no counted occurrence has a valid timestamp"
    );
    assert_eq!(
        pair(&histogram["time"]["missing_time"]),
        counted(&oracle, |_| true)
    );
    assert_eq!(pair(&histogram["time"]["with_time"]), (0, 0));
    let alternative = &histogram["alternative"];
    assert_eq!(alternative["kind"], "entry_order");
    assert!(alternative["label"].as_str().unwrap().contains("not time"));
    let mut rows: Vec<Value> = alternative["rows"].as_array().unwrap().clone();
    let mut cursor = histogram["page"]["next_cursor"]
        .as_str()
        .map(str::to_string);
    while let Some(next) = cursor {
        let page = inspect(
            &host,
            snapshot,
            "histogram",
            json!({"limit": 2, "cursor": next}),
        );
        rows.extend(
            page["alternative"]["rows"]
                .as_array()
                .unwrap()
                .iter()
                .cloned(),
        );
        cursor = page["page"]["next_cursor"].as_str().map(str::to_string);
    }
    let names: Vec<&str> = rows
        .iter()
        .map(|row| row["entry"].as_str().unwrap())
        .collect();
    assert_eq!(
        names,
        [
            "logs/alpha/2026-01-01.log",
            "logs/beta/2026-01-01.log",
            "logs/alpha/2026-01-02.log",
            "logs/gamma/undated.log",
            "logs/beta/2026-02-30.log"
        ]
    );
    for row in &rows {
        let name = row["entry"].as_str().unwrap();
        assert_eq!(pair(row), counted(&oracle, |occ| occ.entry == name));
    }
}

#[test]
fn a_timestamp_no_projection_declares_states_the_scan_that_provides_it() {
    let entries = hosts();
    let host = Host::new(&entries, HostOptions::default());
    let opened = open_projected(&host, &json!({"fields": [{"name": "user", "from": "kv"}]}));
    let snapshot = opened["snapshot"].as_str().unwrap().to_string();
    let before = host.activity(&snapshot);
    // A projection that declares no timestamp has no time to draw: what is missing,
    // the scan and the request that provides it, and nothing scheduled.
    let histogram = inspect(&host, &snapshot, "histogram", json!({}));
    assert_eq!(histogram["status"], "projection_missing", "{histogram}");
    assert_eq!(histogram["missing"]["time"], true);
    assert_eq!(histogram["missing"]["fields"], json!([]));
    assert_eq!(histogram["estimate"]["archive_scans"], 1);
    assert_eq!(
        histogram["projections"]["projection"],
        opened["projection"]["projection"]
    );
    let args = histogram["rescan"]["args"].clone();
    assert_eq!(histogram["rescan"]["tool"], "triager_open");
    assert_eq!(args["snapshot"], snapshot);
    assert_eq!(args["projections"]["time"]["from"], "text");
    assert_eq!(args["projections"]["fields"][0]["name"], "user");
    assert_eq!(
        host.activity(&snapshot)["archive_scans"],
        before["archive_scans"]
    );
    // A time drill is refused the same way, by name.
    let (code, _) = host.err(
        "triager_refine",
        json!({"v": 1, "set": snapshot, "action": {"kind": "time", "no_time": true}}),
    );
    assert_eq!(code, "projection_missing");
    // The named request declares it; the archive's records have no timestamp, so the
    // declared one is then missing everywhere.
    let rescanned = host.ok("triager_open", args);
    assert_eq!(rescanned["cost"]["archive_scans"], 1);
    let after = inspect(&host, &snapshot, "histogram", json!({}));
    assert_eq!(after["status"], "time_unavailable", "{after}");
    assert_eq!(after["time"]["declared"]["from"], "text");
}
