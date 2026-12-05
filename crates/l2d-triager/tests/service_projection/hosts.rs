//! The views of the hosts archive against the oracle, the same whatever the batches,
//! spill and placement.

use super::*;

/// What a run gives that must not depend on batch sizes, spill or placement: every
/// count and revision of every view, without costs and placements. Handles bind the
/// archive's path, which is another temporary directory in every run, and so does the
/// relation's revision and a native ID.
fn canonical(value: &Value) -> Value {
    match value {
        Value::Object(fields) => Value::Object(
            fields
                .iter()
                // The revision of a snapshot is its relation's.
                .filter(|(key, _)| {
                    !(*key == "revision" && fields.get("kind") == Some(&json!("snapshot")))
                })
                .filter(|(key, _)| {
                    !matches!(
                        key.as_str(),
                        "cost"
                            | "table"
                            | "disclosure"
                            | "tables"
                            | "activity"
                            | "session"
                            | "native_id"
                            | "artifact"
                    )
                })
                .map(|(key, value)| (key.clone(), canonical(value)))
                .collect(),
        ),
        Value::Array(items) => Value::Array(items.iter().map(canonical).collect()),
        Value::String(text)
            if ["snap-", "set-", "view-", "proj-", "c1."]
                .iter()
                .any(|prefix| text.starts_with(prefix)) =>
        {
            json!("<handle>")
        }
        other => other.clone(),
    }
}

/// The views of the hosts archive under `options`, checked against the oracle, and
/// their canonical form.
fn hosts_run(options: HostOptions) -> Vec<Value> {
    let entries = hosts();
    let oracle = occurrences(&entries);
    let host = Host::new(&entries, options);
    let projections: Value = serde_json::from_str(HOSTS_PROJECTION).unwrap();
    let opened = open_projected(&host, &projections);
    let snapshot = opened["snapshot"].as_str().unwrap().to_string();
    assert_eq!(
        opened["counts"]["occurrences"],
        oracle.len() as u64,
        "{opened}"
    );
    let projection = &opened["projection"];
    assert_eq!(projection["occurrences"], oracle.len() as u64, "{opened}");
    assert_eq!(projection["cost"]["archive_scans"], 1, "{opened}");
    let mut seen = vec![
        opened["counts"].clone(),
        projection["revision"].clone(),
        projection["declared"].clone(),
    ];
    let before = host.activity(&snapshot);

    // The fields of the snapshot: typed counts, missing and invalid values.
    let summary = inspect(&host, &snapshot, "fields", json!({}));
    assert_eq!(summary["status"], "ready", "{summary}");
    assert_eq!(
        pair(&summary["population"]["counted"]),
        counted(&oracle, |_| true)
    );
    let user = field(&summary, "user");
    let overlong = |occ: &Occ| token(&occ.text, "user").is_some_and(|user| user.len() > 256);
    assert_eq!(
        pair(&user["missing"]),
        counted(&oracle, |occ| token(&occ.text, "user").is_none())
    );
    assert_eq!(pair(&user["invalid"]), counted(&oracle, overlong));
    assert_eq!(
        pair(&user["with_value"]),
        counted(&oracle, |occ| token(&occ.text, "user").is_some()
            && !overlong(occ))
    );
    assert_eq!(user["per_occurrence"], false);
    assert_eq!(user["distinct_values"]["count"], 3);
    assert_eq!(user["distinct_values"]["exact"], true);
    let host_field = field(&summary, "host");
    assert_eq!(host_field["per_occurrence"], true);
    assert_eq!(pair(&host_field["with_value"]), counted(&oracle, |_| true));
    assert_eq!(field(&summary, "source")["distinct_values"]["count"], 5);
    seen.push(canonical(&summary));

    // One original on several hosts: counted once in each host it was read on.
    let by_host = inspect(&host, &snapshot, "fields", json!({"field": "host"}));
    let expected: BTreeMap<String, (u64, u64)> = ["alpha", "beta", "gamma"]
        .iter()
        .map(|name| {
            (
                name.to_string(),
                counted(&oracle, |occ| occ.host.as_deref() == Some(name)),
            )
        })
        .collect();
    assert_eq!(values(&by_host), expected);
    let sum: u64 = expected.values().map(|(originals, _)| originals).sum();
    assert!(
        sum > counted(&oracle, |_| true).0,
        "a repeated original counts on each host"
    );
    assert_eq!(
        by_host["field"]["order"],
        "occurrences descending, then value ascending"
    );
    seen.push(canonical(&by_host));

    // The histogram: two days, the day that does not exist and the undated entry
    // counted apart.
    // The smallest width that draws the two days in at most 100 buckets: 15 minutes.
    let automatic = inspect(&host, &snapshot, "histogram", json!({}));
    assert_eq!(automatic["time"]["bucket_seconds"], 900, "{automatic}");
    assert_eq!(automatic["time"]["buckets"].as_array().unwrap().len(), 97);
    let histogram = inspect(
        &host,
        &snapshot,
        "histogram",
        json!({"bucket_seconds": 86_400}),
    );
    assert_eq!(histogram["status"], "ready", "{histogram}");
    let time = &histogram["time"];
    assert_eq!(time["field"], "_time");
    assert_eq!(time["timezone"], "UTC");
    assert_eq!(time["bucket_seconds"], 86_400);
    assert_eq!(time["range"]["start"], "2026-01-01T00:00:00Z");
    assert_eq!(time["range"]["end"], "2026-01-03T00:00:00Z");
    let day1 = days(2026, 1, 1).unwrap() * 86_400;
    let buckets = time["buckets"].as_array().unwrap();
    assert_eq!(buckets.len(), 2);
    for (at, bucket) in buckets.iter().enumerate() {
        let start = day1 + at as i64 * 86_400;
        assert_eq!(
            pair(bucket),
            counted(&oracle, |occ| occ.day == Some(Ok(start))),
            "{bucket}"
        );
    }
    assert_eq!(
        pair(&time["missing_time"]),
        counted(&oracle, |occ| occ.day.is_none())
    );
    assert_eq!(
        pair(&time["invalid_time"]),
        counted(&oracle, |occ| occ.day == Some(Err(())))
    );
    let bucketed: u64 = buckets.iter().map(|bucket| pair(bucket).1).sum();
    assert_eq!(
        bucketed + pair(&time["missing_time"]).1 + pair(&time["invalid_time"]).1,
        oracle.len() as u64
    );
    seen.push(canonical(&histogram));

    // Drill into one host: the members with an occurrence there; their matching
    // occurrences apart from all their occurrences.
    let beta = drill(
        &host,
        &snapshot,
        json!({"kind": "field", "field": "host", "value": "beta"}),
    );
    let on_beta = |occ: &Occ| occ.host.as_deref() == Some("beta");
    let (beta_originals, beta_occurrences) = counted(&oracle, on_beta);
    assert_eq!(beta["counts"]["in"], beta_originals, "{beta}");
    assert_eq!(beta["counts"]["parent"], counted(&oracle, |_| true).0);
    assert_eq!(beta["matching_occurrences"]["in"], beta_occurrences);
    assert_eq!(beta["matching_occurrences"]["parent"], oracle.len() as u64);
    let beta_members: BTreeSet<u64> = oracle
        .iter()
        .filter(|occ| on_beta(occ))
        .map(|occ| occ.original)
        .collect();
    assert_eq!(
        beta["occurrence_counts"]["in"],
        oracle
            .iter()
            .filter(|occ| beta_members.contains(&occ.original))
            .count() as u64
    );
    let beta_view = beta["view"].as_str().unwrap().to_string();
    seen.push(canonical(&beta));
    // Its histogram counts only the occurrences on beta.
    let beta_time = inspect(
        &host,
        &beta_view,
        "histogram",
        json!({"bucket_seconds": 86_400}),
    );
    assert_eq!(beta_time["time"]["buckets"].as_array().unwrap().len(), 1);
    assert_eq!(
        pair(&beta_time["time"]["buckets"][0]),
        counted(&oracle, |occ| on_beta(occ) && occ.day == Some(Ok(day1)))
    );
    assert_eq!(
        pair(&beta_time["time"]["invalid_time"]),
        counted(&oracle, |occ| on_beta(occ) && occ.day == Some(Err(())))
    );
    assert_eq!(
        pair(&beta_time["population"]["counted"]),
        (beta_originals, beta_occurrences)
    );
    seen.push(canonical(&beta_time));

    // And a time bucket below it: the second level of the filter.
    let beta_day1 = drill(
        &host,
        &beta_view,
        json!({"kind": "time", "start": "2026-01-01T00:00:00Z", "end": "2026-01-02T00:00:00Z"}),
    );
    let both = |occ: &Occ| on_beta(occ) && occ.day == Some(Ok(day1));
    assert_eq!(beta_day1["counts"]["in"], counted(&oracle, both).0);
    assert_eq!(beta_day1["counts"]["parent"], beta_originals);
    assert_eq!(
        beta_day1["matching_occurrences"]["in"],
        counted(&oracle, both).1
    );
    assert_eq!(
        beta_day1["matching_occurrences"]["parent"],
        beta_occurrences
    );
    assert_eq!(beta_day1["occurrence_filter"].as_array().unwrap().len(), 2);
    seen.push(canonical(&beta_day1));
    // Occurrences without a valid time, across the snapshot.
    let undated = drill(&host, &snapshot, json!({"kind": "time", "no_time": true}));
    assert_eq!(
        undated["matching_occurrences"]["in"],
        counted(&oracle, |occ| !matches!(occ.day, Some(Ok(_)))).1
    );
    seen.push(canonical(&undated));
    // Records without a user, and a value no record has.
    let anonymous = drill(
        &host,
        &snapshot,
        json!({"kind": "field", "field": "user", "missing": true}),
    );
    assert_eq!(
        anonymous["counts"]["in"],
        counted(&oracle, |occ| token(&occ.text, "user").is_none()).0
    );
    let nobody = drill(
        &host,
        &snapshot,
        json!({"kind": "field", "field": "user", "value": "u9"}),
    );
    assert_eq!(nobody["counts"]["in"], 0);
    // The entry distribution as a field.
    let entry = drill(
        &host,
        &snapshot,
        json!({"kind": "field", "field": "source", "value": "logs/alpha/2026-01-02.log"}),
    );
    assert_eq!(
        entry["matching_occurrences"]["in"],
        counted(&oracle, |occ| occ.entry == "logs/alpha/2026-01-02.log").1
    );
    seen.push(canonical(&entry));

    // Drill back from the view to the original in the wider scope: every occurrence,
    // which of them are on beta.
    let repeated = oracle
        .iter()
        .find(|occ| occ.text == "login ok user=u1 status=200")
        .unwrap()
        .original;
    let evidence = host.ok(
        "triager_inspect",
        json!({"v": 1, "handle": beta_view, "view": "evidence",
               "record": format!("r-{repeated:016x}")}),
    );
    let listed = &evidence["record"]["occurrence_list"];
    assert_eq!(evidence["record"]["occurrence_locators"], "projected");
    let all_of = |keep: &dyn Fn(&Occ) -> bool| {
        oracle
            .iter()
            .filter(|occ| occ.original == repeated && keep(occ))
            .count() as u64
    };
    assert_eq!(listed["total"], all_of(&|_| true), "{evidence}");
    assert_eq!(listed["in_view"], all_of(&on_beta));
    let rows = listed["rows"].as_array().unwrap();
    assert_eq!(rows.len() as u64, all_of(&|_| true));
    let hosts_listed: Vec<&str> = rows
        .iter()
        .map(|row| row["fields"]["host"].as_str().unwrap())
        .collect();
    assert_eq!(
        hosts_listed,
        ["alpha", "alpha", "beta", "alpha", "gamma", "beta"]
    );
    assert_eq!(
        rows.iter().filter(|row| row["in_view"] == true).count() as u64,
        all_of(&on_beta)
    );
    assert_eq!(rows[4]["time_state"], "missing");
    assert_eq!(rows[5]["time_state"], "invalid");
    assert_eq!(rows[0]["time"], "2026-01-01T00:00:00Z");
    seen.push(canonical(&evidence["record"]));
    // The overview of the view states both units.
    let overview = inspect(&host, &beta_view, "overview", json!({}));
    assert_eq!(
        overview["occurrences"]["matching_occurrences"]["in"],
        beta_occurrences
    );

    // Nothing above read the source, scored or encoded.
    let after = host.activity(&snapshot);
    for counter in [
        "archive_scans",
        "bytes_unpacked",
        "rows_scored",
        "rows_encoded",
    ] {
        assert_eq!(after[counter], before[counter], "{counter}");
    }
    seen
}

#[test]
fn field_time_and_record_views_count_every_occurrence_and_drill_back() {
    hosts_run(HostOptions::default());
}

#[test]
fn views_are_the_same_whatever_the_batches_spill_and_placement() {
    let reference = hosts_run(HostOptions::default());
    for options in [
        HostOptions {
            batch_rows: Some(2),
            dedup_set_texts: Some(2),
            ..HostOptions::default()
        },
        HostOptions {
            tables: TablePlacement::Disk,
            index: IndexPlacement::Disk,
            ..HostOptions::default()
        },
        HostOptions {
            batch_rows: Some(3),
            dedup_set_texts: Some(1),
            tables: TablePlacement::Disk,
            index: IndexPlacement::Disk,
            ..HostOptions::default()
        },
    ] {
        assert_eq!(hosts_run(options), reference);
    }
}
