//! Fields: overflow beyond the retained values, the scan an undeclared field states,
//! changed sources, overlong values, the development allowance, and a saved field view.

use super::*;

#[test]
fn a_field_with_more_values_than_it_retains_counts_the_rest_as_overflow() {
    let lines: Vec<String> = (0..30)
        .map(|at| format!("request user=u{at:02} status={}", 200 + at % 3))
        .collect();
    let entries = vec![("app/many.log".to_string(), lines)];
    let host = Host::new(&entries, HostOptions::default());
    let opened = open_projected(
        &host,
        &json!({"fields": [{"name": "user", "from": "kv"}, {"name": "status", "from": "kv"}],
                "max_values": 10}),
    );
    let snapshot = opened["snapshot"].as_str().unwrap();
    let summary = inspect(&host, snapshot, "fields", json!({}));
    let user = field(&summary, "user");
    assert_eq!(pair(&user["with_value"]), (30, 30));
    assert_eq!(pair(&user["overflow"]), (20, 20));
    assert_eq!(user["distinct_values"]["count"], 10);
    assert_eq!(user["distinct_values"]["exact"], false);
    assert_eq!(user["value_counts_exact"], false);
    let status = field(&summary, "status");
    assert_eq!(status["distinct_values"]["exact"], true);
    assert_eq!(pair(&status["types"]["number"]), (30, 30));
    // The values of a field, a page at a time, with the overflow counted apart.
    let first = inspect(
        &host,
        snapshot,
        "fields",
        json!({"field": "user", "limit": 4}),
    );
    assert_eq!(first["field"]["values"].as_array().unwrap().len(), 4);
    assert_eq!(pair(&first["field"]["overflow"]), (20, 20));
    assert_eq!(first["field"]["distinct_values"]["exact"], false);
    // With values beyond the limit the order is among the retained ones only.
    assert_eq!(first["field"]["ranking_exact"], false);
    assert!(
        first["field"]["ranking"]
            .as_str()
            .unwrap()
            .contains("among retained values"),
        "{first}"
    );
    let statuses = inspect(&host, snapshot, "fields", json!({"field": "status"}));
    assert_eq!(statuses["field"]["ranking_exact"], true);
    let mut listed: Vec<String> = values(&first).into_keys().collect();
    let mut cursor = first["page"]["next_cursor"].as_str().unwrap().to_string();
    loop {
        let next = inspect(
            &host,
            snapshot,
            "fields",
            json!({"field": "user", "limit": 4, "cursor": cursor}),
        );
        listed.extend(values(&next).into_keys());
        match next["page"]["next_cursor"].as_str() {
            Some(more) => cursor = more.to_string(),
            None => break,
        }
    }
    listed.sort();
    assert_eq!(
        listed,
        (0..10).map(|at| format!("u{at:02}")).collect::<Vec<_>>()
    );
    // A cursor of another field is refused.
    let (code, _) = host.err(
        "triager_inspect",
        json!({"v": 1, "handle": snapshot, "view": "fields", "field": "status",
               "cursor": first["page"]["next_cursor"]}),
    );
    assert_eq!(code, "stale_cursor");
    // A retained value drills exactly; one beyond the limit is refused by name.
    let retained = drill(
        &host,
        snapshot,
        json!({"kind": "field", "field": "user", "value": "u03"}),
    );
    assert_eq!(retained["counts"]["in"], 1);
    let (code, message) = host.err(
        "triager_refine",
        json!({"v": 1, "set": snapshot,
               "action": {"kind": "field", "field": "user", "value": "u25"}}),
    );
    assert_eq!(code, "value_not_retained");
    assert!(message.contains("first 10 values"), "{message}");
}

#[test]
fn a_field_no_projection_declares_states_the_scan_and_an_explicit_rescan_provides_it() {
    let entries = hosts();
    let oracle = occurrences(&entries);
    let host = Host::new(&entries, HostOptions::default());
    // Before any projection: what is missing, and what a scan would take.
    let opened = host.open("private");
    let snapshot = opened["snapshot"].as_str().unwrap().to_string();
    let missing = inspect(&host, &snapshot, "histogram", json!({}));
    assert_eq!(missing["status"], "projection_missing", "{missing}");
    assert_eq!(missing["missing"]["time"], true);
    assert_eq!(missing["estimate"]["archive_scans"], 1);
    assert_eq!(
        missing["estimate"]["records_to_scan"],
        opened["completeness"]["records_scanned"]
    );
    assert_eq!(missing["estimate"]["rows_scored"], 0);
    let (code, _) = host.err(
        "triager_refine",
        json!({"v": 1, "set": snapshot,
               "action": {"kind": "field", "field": "user", "value": "u1"}}),
    );
    assert_eq!(code, "projection_missing");
    // A first projection, then a field it does not declare.
    let projections: Value = serde_json::from_str(HOSTS_PROJECTION).unwrap();
    let first = host.ok(
        "triager_open",
        json!({"v": 1, "snapshot": snapshot, "projections": projections}),
    );
    assert_eq!(first["status"], "ready", "{first}");
    let before = host.activity(&snapshot);
    let wanted = inspect(&host, &snapshot, "fields", json!({"field": "status"}));
    assert_eq!(wanted["status"], "projection_missing", "{wanted}");
    assert_eq!(wanted["missing"]["fields"], json!(["status"]));
    assert_eq!(
        wanted["missing"]["coverage"]["not_projected"],
        oracle.len() as u64
    );
    assert_eq!(wanted["projections"]["projection"], first["projection"]);
    assert_eq!(
        wanted["estimate"]["bytes_unpacked"],
        opened["cost"]["bytes_unpacked"]
    );
    // Asking scheduled nothing.
    assert_eq!(
        host.activity(&snapshot)["archive_scans"],
        before["archive_scans"]
    );
    // The request the estimate names runs the scan, keeping what was declared.
    let rescan = wanted["rescan"].clone();
    assert_eq!(rescan["tool"], "triager_open");
    let second = host.ok("triager_open", rescan["args"].clone());
    assert_eq!(second["status"], "ready", "{second}");
    assert_eq!(second["previous"], first["projection"]);
    assert_eq!(second["cost"]["archive_scans"], 1);
    let names: Vec<&str> = second["declared"]["fields"]
        .as_array()
        .unwrap()
        .iter()
        .map(|field| field["name"].as_str().unwrap())
        .collect();
    assert_eq!(names, ["host", "status", "user"]);
    assert_eq!(
        host.activity(&snapshot)["archive_scans"],
        before["archive_scans"].as_u64().unwrap() + 1
    );
    // The same request again is the same projection, with no scan.
    let again = host.ok("triager_open", rescan["args"].clone());
    assert_eq!(again["projection"], second["projection"]);
    assert_eq!(
        host.activity(&snapshot)["archive_scans"],
        before["archive_scans"].as_u64().unwrap() + 1
    );
    // Reconciled with the oracle.
    let status = inspect(&host, &snapshot, "fields", json!({"field": "status"}));
    let expected: BTreeMap<String, (u64, u64)> = ["200", "500", "ok"]
        .iter()
        .map(|value| {
            (
                value.to_string(),
                counted(&oracle, |occ| {
                    token(&occ.text, "status").as_deref() == Some(value)
                }),
            )
        })
        .collect();
    assert_eq!(values(&status), expected);
    // Another declaration under a declared name is refused by name.
    let (code, _) = host.err(
        "triager_open",
        json!({"v": 1, "snapshot": snapshot,
               "projections": {"fields": [{"name": "user", "from": "entry", "capture": "x"}]}}),
    );
    assert_eq!(code, "field_defined");
}

#[test]
fn a_changed_source_or_reading_never_supplies_a_projection_silently() {
    let entries = hosts();
    let host = Host::new(&entries, HostOptions::default());
    let projections: Value = serde_json::from_str(HOSTS_PROJECTION).unwrap();
    let opened = open_projected(&host, &projections);
    let snapshot = opened["snapshot"].as_str().unwrap().to_string();
    // Another reader setting is another snapshot, with no projection.
    let other = host.ok(
        "triager_open",
        json!({"v": 1, "source": {"ref": "private", "entries": ["*.log"], "max_record_bytes": 4000}}),
    );
    let other_snapshot = other["snapshot"].as_str().unwrap();
    assert_ne!(other_snapshot, snapshot);
    let missing = inspect(&host, other_snapshot, "fields", json!({}));
    assert_eq!(missing["status"], "projection_missing", "{missing}");
    assert_eq!(
        missing["missing"]["coverage"]["reason"],
        "the snapshot has no occurrence projection"
    );
    // A changed archive is not read for a projection of the snapshot it was.
    let mut changed = entries.clone();
    changed[0].1.push("login ok user=u7 status=200".into());
    write_archive(&host.dir.path().join("private.zip"), &changed);
    let (code, message) = host.err(
        "triager_open",
        json!({"v": 1, "snapshot": snapshot,
               "projections": {"fields": [{"name": "status", "from": "kv"}]}}),
    );
    assert_eq!(code, "refused", "{message}");
    assert!(message.contains("changed"), "{message}");
    // The committed projection stays usable, and its views read no source.
    let summary = inspect(&host, &snapshot, "fields", json!({}));
    assert_eq!(summary["status"], "ready");
}

#[test]
fn a_drill_into_a_value_longer_than_a_field_keeps_is_refused_by_name() {
    let entries = hosts();
    let host = Host::new(&entries, HostOptions::default());
    let projections: Value = serde_json::from_str(HOSTS_PROJECTION).unwrap();
    let opened = open_projected(&host, &projections);
    let snapshot = opened["snapshot"].as_str().unwrap();
    // The fixture has one: counted as invalid, never as a value.
    let (code, message) = host.err(
        "triager_refine",
        json!({"v": 1, "set": snapshot,
               "action": {"kind": "field", "field": "user", "value": "x".repeat(300)}}),
    );
    assert_eq!(code, "value_too_long", "{message}");
    assert!(message.contains("256"), "{message}");
}

#[test]
fn values_from_record_text_count_against_the_public_development_allowance() {
    let entries = hosts();
    let options = HostOptions {
        profile: DisclosureProfile::PublicDevelopment,
        evidence_allowance_bytes: 1_000,
        ..HostOptions::default()
    };
    let host = Host::new(&entries, options);
    let projections: Value = serde_json::from_str(HOSTS_PROJECTION).unwrap();
    let opened = host.ok(
        "triager_open",
        json!({"v": 1, "source": {"ref": "public-fixture", "entries": ["*.log"]},
               "projections": projections}),
    );
    let snapshot = opened["snapshot"].as_str().unwrap();
    // Entry names are shown as locators are: they cost nothing.
    let by_host = inspect(&host, snapshot, "fields", json!({"field": "host"}));
    assert_eq!(by_host["disclosure"]["remaining_evidence_bytes"], 1_000);
    // A value read from the record's text is evidence.
    let users = inspect(&host, snapshot, "fields", json!({"field": "user"}));
    let shown: u64 = values(&users).keys().map(|value| value.len() as u64).sum();
    assert_eq!(
        users["disclosure"]["remaining_evidence_bytes"],
        1_000 - shown
    );
    // A private source is not opened under this profile, with or without projections.
    let (code, _) = host.err(
        "triager_open",
        json!({"v": 1, "source": {"ref": "private"}, "projections": projections}),
    );
    assert_eq!(code, "disclosure_refused");
}

#[test]
fn a_field_view_saves_and_reopens_without_its_projection() {
    let entries = hosts();
    let host = Host::new(&entries, HostOptions::default());
    let projections: Value = serde_json::from_str(HOSTS_PROJECTION).unwrap();
    let opened = open_projected(&host, &projections);
    let snapshot = opened["snapshot"].as_str().unwrap();
    let alpha = drill(
        &host,
        snapshot,
        json!({"kind": "field", "field": "host", "value": "alpha"}),
    );
    let saved = host.ok(
        "triager_save",
        json!({"v": 1, "handle": alpha["view"], "idempotency_key": "alpha"}),
    );
    assert_eq!(saved["status"], "ready", "{saved}");
    let reopened = host.ok("triager_open", json!({"v": 1, "receipt": saved["receipt"]}));
    let set = reopened["set"].as_str().unwrap();
    let overview = inspect(&host, set, "overview", json!({}));
    assert_eq!(
        overview["members"]["distinct_originals"],
        alpha["counts"]["in"]
    );
    // A reopened receipt retains no source and so no occurrences.
    let (code, _) = host.err(
        "triager_inspect",
        json!({"v": 1, "handle": set, "view": "fields"}),
    );
    assert_eq!(code, "source_not_retained");
}
