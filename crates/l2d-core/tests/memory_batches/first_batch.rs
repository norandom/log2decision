//! Defaults and overrides of the batch plan (12.1, 12.2) and its refusals (12.4, 12.5):
//! the first batch, the analyst's limit and batch size, unusable settings, and a
//! minimum batch or a whole dataset that does not fit.

use super::*;

// --- Defaults and overrides (12.1, 12.2) ---------------------------------------------------

#[test]
fn default_settings_are_half_of_free_memory_with_a_quarter_in_reserve() {
    let defaults = MemorySettings::default();
    assert_eq!(defaults.memory_limit_bytes, None);
    assert_eq!(defaults.max_batch_rows, None);
    assert_eq!(defaults.free_share, 0.5);
    assert_eq!(defaults.reserve_share, 0.25);
    assert_eq!(DEFAULT_MAX_BATCH_ROWS, 65_536);
    assert_eq!(MIN_BATCH_ROWS, 1_024);

    let budget = fixed(&defaults, 8 * GIB);
    assert_eq!(budget.free_bytes(), 8 * GIB);
    assert_eq!(budget.limit_bytes(), 4 * GIB);
    assert_eq!(budget.reserve_bytes(), 2 * GIB);
}

#[test]
fn the_first_batch_is_the_maximum_or_what_the_limit_holds() {
    let budget = fixed(&MemorySettings::default(), 8 * GIB);

    // Small rows: the maximum batch fits.
    let plan = budget.plan(1_000_000, 2_000).unwrap();
    assert_eq!(
        plan,
        BatchPlan {
            free_bytes: 8 * GIB,
            limit_bytes: 4 * GIB,
            reserve_bytes: 2 * GIB,
            bytes_per_row: 2_000,
            batch_rows: 65_536,
            overridden: false,
            changes: vec![],
            min_rows_used: 0,
            max_rows_used: 0,
        }
    );

    // Large rows: what the limit leaves / bytes per row = 4 GiB / 1 MiB = 4,096 rows.
    let budget = fixed(&MemorySettings::default(), ROOMY);
    assert_eq!(budget.usable_bytes(), 4 * GIB);
    assert_eq!(budget.plan(1_000_000, MIB).unwrap().batch_rows, 4_096);
    // Not a power of two: 4 GiB / 3 MiB = 1,365 rows.
    assert_eq!(budget.plan(1_000_000, 3 * MIB).unwrap().batch_rows, 1_365);
    // Exactly the minimum still fits.
    assert_eq!(budget.plan(1_000_000, 4 * MIB).unwrap().batch_rows, 1_024);
    // A source without rows has no bytes per row; the plan is the maximum.
    assert_eq!(budget.plan(0, 0).unwrap().batch_rows, 65_536);
}

#[test]
fn the_analysts_limit_and_batch_size_replace_the_tools_choice() {
    // Memory limit: used as given, whatever the free memory.
    let budget = fixed(&settings(Some(BASELINE + 100 * MIB), None), 8 * GIB);
    assert_eq!(budget.limit_bytes(), BASELINE + 100 * MIB);
    assert_eq!(budget.usable_bytes(), 100 * MIB);
    assert_eq!(budget.reserve_bytes(), 2 * GIB);
    let plan = budget.plan(500_000, 10_000).unwrap();
    assert!(plan.overridden);
    assert_eq!(plan.limit_bytes, BASELINE + 100 * MIB);
    assert_eq!(plan.batch_rows, 100 * MIB / 10_000);

    // Batch size: the maximum is the analyst's.
    let budget = fixed(&settings(None, Some(10_000)), 8 * GIB);
    let plan = budget.plan(500_000, 2_000).unwrap();
    assert!(plan.overridden);
    assert_eq!(plan.limit_bytes, 4 * GIB);
    assert_eq!(plan.batch_rows, 10_000);

    // A batch size below the usual minimum is its own minimum.
    let budget = fixed(&settings(None, Some(100)), 8 * GIB);
    assert_eq!(budget.plan(500_000, 2_000).unwrap().batch_rows, 100);

    // Both.
    let budget = fixed(&settings(Some(GIB), Some(200_000)), 8 * GIB);
    let plan = budget.plan(500_000, 2_000).unwrap();
    assert!(plan.overridden);
    assert_eq!(plan.batch_rows, 200_000);
}

#[test]
fn unusable_settings_are_invalid_input() {
    let cases = [
        settings(Some(0), None),
        settings(None, Some(0)),
        MemorySettings {
            free_share: 0.0,
            ..MemorySettings::default()
        },
        MemorySettings {
            free_share: 1.5,
            ..MemorySettings::default()
        },
        MemorySettings {
            free_share: f32::NAN,
            ..MemorySettings::default()
        },
        MemorySettings {
            reserve_share: -0.1,
            ..MemorySettings::default()
        },
        MemorySettings {
            reserve_share: 1.0,
            ..MemorySettings::default()
        },
    ];
    for case in cases {
        let result = MemoryBudget::observe_with(&case, || Ok(8 * GIB));
        assert!(
            matches!(result, Err(L2dError::InvalidInput { .. })),
            "{case:?}"
        );
    }
    // A failing reader fails the observation with its own error.
    let failed = MemoryBudget::observe_with(&MemorySettings::default(), || {
        Err(L2dError::Runtime {
            detail: "no reading".into(),
        })
    });
    assert!(matches!(failed, Err(L2dError::Runtime { .. })));
}

// --- Refusals (12.4, 12.5) -----------------------------------------------------------------

#[test]
fn a_minimum_batch_that_does_not_fit_is_refused_with_the_figures() {
    let budget = fixed(&settings(Some(BASELINE + MIB), None), 8 * GIB);
    // 1,024 rows of 2,000 bytes are 2,048,000 bytes; the limit leaves 1,048,576.
    let message = refusal(budget.plan(50_000, 2_000));
    for part in ["1024 rows", "2048000 bytes", "1048576 bytes", "2000 bytes"] {
        assert!(message.contains(part), "`{part}` missing in: {message}");
    }
    // One byte per row less than the limit holds: accepted.
    assert_eq!(budget.plan(50_000, 1_024).unwrap().batch_rows, 1_024);

    // A source of fewer rows than the minimum batch is judged by its own rows: three
    // records of 12 MiB fit 4 GiB although 1,024 of them would not.
    let roomy = fixed(&MemorySettings::default(), ROOMY);
    assert_eq!(roomy.plan(3, 12 * MIB).unwrap().batch_rows, 341);
    let message = refusal(roomy.plan(3, 2 * GIB));
    assert!(message.contains("3 rows"), "{message}");
    assert!(message.contains("6442450944 bytes"), "{message}");

    // The same with the tool's own limit on a host with little free memory.
    let free = 2 * (BASELINE + MIB);
    let budget = fixed(&MemorySettings::default(), free);
    let message = refusal(budget.plan(50_000, 2_000));
    assert!(message.contains("1048576 bytes"), "{message}");
    assert!(
        message.contains(&format!("{free} bytes")),
        "free memory: {message}"
    );
}

#[test]
fn a_whole_dataset_over_the_limit_is_refused_before_loading() {
    let mut budget = fixed(&MemorySettings::default(), ROOMY);
    budget.require_whole(4 * GIB, "baseline fit").unwrap();
    budget.require_whole(0, "baseline fit").unwrap();
    let message = refusal(budget.require_whole(4 * GIB + 1, "baseline fit"));
    for part in ["baseline fit", "4294967297 bytes", "4294967296 bytes"] {
        assert!(message.contains(part), "`{part}` missing in: {message}");
    }

    // What an operation already holds counts.
    budget.hold(GIB);
    budget.require_whole(3 * GIB, "baseline fit").unwrap();
    let message = refusal(budget.require_whole(3 * GIB + 1, "baseline fit"));
    assert!(message.contains("3221225473 bytes"), "{message}");
    assert!(message.contains("3221225472 bytes"), "{message}");

    let budget = fixed(&settings(Some(BASELINE + 1_000), None), 8 * GIB);
    let message = refusal(budget.require_whole(1_001, "shift test"));
    for part in ["shift test", "1001 bytes", "1000 bytes"] {
        assert!(message.contains(part), "`{part}` missing in: {message}");
    }
}
