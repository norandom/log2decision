//! The estimate, sizes and report (12.1, 12.2, 12.3): bytes per row from the sample,
//! memory sizes, the plan's one-line form and run-record settings; and the real
//! free-memory reader of the host.

use super::*;

// --- Estimate, sizes, report (12.1, 12.2, 12.3) --------------------------------------------

#[test]
fn bytes_per_row_come_from_the_sample_and_the_expansion_factor() {
    // 256 sampled rows in 51,200 bytes: 200 bytes per row in the source.
    assert_eq!(
        estimate_rows(2_000_000, 51_200, 256, 4.0),
        RowEstimate {
            total_rows: 10_000,
            bytes_per_row: 800,
        }
    );
    // Rounded up, never down: 10 bytes in 3 rows are 4 bytes per row.
    assert_eq!(
        estimate_rows(100, 10, 3, 1.5),
        RowEstimate {
            total_rows: 25,
            bytes_per_row: 6,
        }
    );
    // The whole source was sampled: the row count is exact.
    assert_eq!(estimate_rows(10, 10, 3, 1.0).total_rows, 3);
    // Nothing sampled.
    assert_eq!(
        estimate_rows(0, 0, 0, 4.0),
        RowEstimate {
            total_rows: 0,
            bytes_per_row: 0,
        }
    );
    // Parsing never needs less than the source.
    const { assert!(PARSE_EXPANSION >= 1.0) };
}

#[test]
fn memory_sizes_are_plain_bytes_or_carry_a_binary_suffix() {
    let accepted = [
        ("1", 1),
        ("1048576", MIB),
        ("512MB", 512 * MIB),
        ("2GB", 2 * GIB),
        ("2gb", 2 * GIB),
        ("2G", 2 * GIB),
        ("2GiB", 2 * GIB),
        ("64k", 64 * KIB),
        ("64KB", 64 * KIB),
        ("100b", 100),
        ("1TB", 1024 * GIB),
        (" 3 MB ", 3 * MIB),
    ];
    for (text, bytes) in accepted {
        assert_eq!(parse_memory_size(text).unwrap(), bytes, "{text:?}");
    }
    for text in [
        "",
        " ",
        "0",
        "0MB",
        "MB",
        "lots",
        "12XB",
        "-1",
        "+1",
        "1.5GB",
        "1e9",
        "0x10",
        "99999999999999999999",
        "99999999999GB",
        "2 G B",
    ] {
        let result = parse_memory_size(text);
        match result {
            Err(L2dError::InvalidInput { detail }) => {
                assert!(detail.contains(text.trim()), "{text:?}: {detail}");
            }
            other => panic!("{text:?} must be invalid input, got {other:?}"),
        }
    }
}

#[test]
fn the_plan_has_a_one_line_form_and_goes_into_the_run_record_settings() {
    let mut budget = scripted(&settings(None, Some(4_096)), &[8 * GIB, 8 * GIB, GIB]);
    let mut plan = budget.plan(1_000_000, 2_000).unwrap();
    budget.next_batch_rows(&mut plan, 0).unwrap();
    budget.next_batch_rows(&mut plan, 4_096).unwrap();

    let line = plan.to_string();
    assert!(!line.contains('\n'), "{line}");
    for part in [
        "8.0 GiB",    // free memory observed
        "4.0 GiB",    // limit
        "2.0 GiB",    // reserve
        "2000 bytes", // per row
        "4096 rows",  // first batch
        "set by the analyst",
        "1 change",
        "at row 4096",
        "4096 to 2048",
        "1.0 GiB", // the free memory that caused the change
        "smallest 2048",
        "largest 4096",
    ] {
        assert!(line.contains(part), "`{part}` missing in: {line}");
    }
    let unchanged = fixed(&MemorySettings::default(), 8 * GIB)
        .plan(10, 100)
        .unwrap()
        .to_string();
    assert!(
        unchanged.contains("chosen from the free memory"),
        "{unchanged}"
    );
    assert!(unchanged.contains("no change"), "{unchanged}");

    let mut record = RunRecord {
        kind: RunKind::Evaluate,
        started_utc: "2026-11-11T10:00:00Z".into(),
        duration_ms: 1,
        inputs: vec![],
        settings: serde_json::json!({ "folds": 5 }),
        seed: None,
        encoder: None,
        device: None,
        driver_version: None,
        logs_per_second: None,
        placement: None,
    };
    record.record_batch_plan(&plan).unwrap();
    assert_eq!(record.settings["folds"], 5, "other settings are kept");
    let stored = &record.settings["batch_plan"];
    assert_eq!(stored["free_bytes"], 8 * GIB);
    assert_eq!(stored["limit_bytes"], 4 * GIB);
    assert_eq!(stored["reserve_bytes"], 2 * GIB);
    assert_eq!(stored["bytes_per_row"], 2_000);
    assert_eq!(stored["batch_rows"], 4_096);
    assert_eq!(stored["overridden"], true);
    assert_eq!(stored["changes"][0]["at_row"], 4_096);
    assert_eq!(stored["changes"][0]["from_rows"], 4_096);
    assert_eq!(stored["changes"][0]["to_rows"], 2_048);
    assert_eq!(stored["changes"][0]["free_bytes"], GIB);
    assert_eq!(stored["min_rows_used"], 2_048);
    assert_eq!(stored["max_rows_used"], 4_096);

    // Through the JSON form of the record and back.
    let again = RunRecord::from_json(&record.to_json().unwrap()).unwrap();
    assert_eq!(again, record);
    let restored: BatchPlan = serde_json::from_value(again.settings["batch_plan"].clone()).unwrap();
    assert_eq!(restored, plan);

    // Empty settings become an object; settings of another shape are not overwritten.
    record.settings = serde_json::Value::Null;
    record.record_batch_plan(&plan).unwrap();
    assert_eq!(record.settings["batch_plan"]["batch_rows"], 4_096);
    record.settings = serde_json::json!([1, 2]);
    assert!(matches!(
        record.record_batch_plan(&plan),
        Err(L2dError::Runtime { .. })
    ));
}

// --- The real reader (12.1, 12.3) ----------------------------------------------------------

#[test]
fn the_host_reports_a_plausible_amount_of_free_memory() {
    let free = free_physical_memory().unwrap();
    assert!(free > 64 * MIB, "free physical memory: {free} bytes");
    assert!(free < 16 * 1024 * GIB, "free physical memory: {free} bytes");

    let budget = MemoryBudget::observe(&MemorySettings::default()).unwrap();
    let plan = budget.plan(61_065, 2_000).unwrap();
    assert!(plan.free_bytes > 64 * MIB);
    // Two readings a moment apart differ by less than a factor of two.
    assert!(plan.free_bytes / 2 < free && free / 2 < plan.free_bytes);
    let half = plan.free_bytes / 2;
    assert!(
        plan.limit_bytes.abs_diff(half) <= 1,
        "limit {} against half of {}",
        plan.limit_bytes,
        plan.free_bytes
    );
    assert!(plan.reserve_bytes.abs_diff(plan.free_bytes / 4) <= 1);
    assert!(!plan.overridden);
    eprintln!("host plan: {plan}");
}
