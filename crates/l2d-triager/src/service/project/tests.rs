use super::extract::Interner;
use super::filter::Test;
use super::*;

#[test]
fn declarations_are_ordered_merged_and_refused_by_name() {
    let spec = Spec::parse(&json!({"fields": [
        {"name": "user", "from": "kv"},
        {"name": "host", "from": "entry", "capture": "^([^/]+)/"}],
        "time": {"from": "text"}}))
    .unwrap();
    assert_eq!(spec.fields[0].name, "host");
    assert_eq!(spec.width(), 32);
    assert_eq!(spec.max_values, DEFAULT_MAX_VALUES);
    let more = Spec::parse(&json!({"fields": [{"name": "status", "from": "kv"}]})).unwrap();
    let merged = more.merged(Some(&spec)).unwrap();
    assert_eq!(
        merged
            .fields
            .iter()
            .map(|f| f.name.as_str())
            .collect::<Vec<_>>(),
        ["host", "status", "user"]
    );
    assert_eq!(merged.time, spec.time);
    assert!(merged.covers(&spec));
    let other =
        Spec::parse(&json!({"fields": [{"name": "user", "from": "entry", "capture": "u"}]}))
            .unwrap();
    assert_eq!(other.merged(Some(&spec)).unwrap_err().code, "field_defined");
    let time = Spec::parse(&json!({"time": {"from": "kv", "key": "ts"}})).unwrap();
    assert_eq!(time.merged(Some(&spec)).unwrap_err().code, "time_defined");
    for refused in [
        json!({}),
        json!({"fields": [{"name": "source", "from": "kv"}]}),
        json!({"fields": [{"name": "a", "from": "kv"}, {"name": "a", "from": "kv"}]}),
        json!({"fields": [{"name": "a", "from": "entry"}]}),
        json!({"fields": [{"name": "a", "from": "kv", "capture": "x"}]}),
        json!({"time": {"from": "text", "timezone": "Europe/Vienna"}}),
        json!({"time": {"from": "kv"}}),
        json!({"fields": [], "max_values": 0}),
        json!({"fields": [{"name": "a", "from": "kv"}], "max_values": 100_001}),
        json!({"fields": [{"name": "a", "from": "kv"}], "other": 1}),
    ] {
        assert!(Spec::parse(&refused).is_err(), "{refused}");
    }
    let captures: Vec<Value> = (0..5)
        .map(|at| json!({"name": format!("e{at}"), "from": "entry", "capture": "x"}))
        .collect();
    assert!(Spec::parse(&json!({"fields": captures})).is_err());
}

#[test]
fn timestamps_need_a_zone_and_missing_is_told_from_invalid() {
    let zoned = TimeFormat::Iso8601;
    assert_eq!(
        leading_time("2026-01-02T03:04:05Z login", zoned),
        1_767_323_045
    );
    assert_eq!(
        leading_time("[2026-01-02 03:04:05+01:00] x", zoned),
        1_767_319_445
    );
    assert_eq!(
        leading_time("2026-01-02T03:04:05.9Z x", zoned),
        1_767_323_045
    );
    assert_eq!(
        leading_time("2026-01-02 03:04:05 no zone", zoned),
        TIME_INVALID
    );
    assert_eq!(leading_time("2026-13-02T03:04:05Z", zoned), TIME_INVALID);
    assert_eq!(leading_time("login ok", zoned), TIME_MISSING);
    assert_eq!(leading_time("", zoned), TIME_MISSING);
    assert_eq!(
        value_time(Some("2026-01-02"), TimeFormat::Date),
        1_767_312_000
    );
    assert_eq!(
        value_time(Some("2026-02-30"), TimeFormat::Date),
        TIME_INVALID
    );
    assert_eq!(value_time(None, TimeFormat::Date), TIME_MISSING);
    assert_eq!(iso(1_767_323_045), "2026-01-02T03:04:05Z");
    assert_eq!(iso(-1), "1969-12-31T23:59:59Z");
    assert_eq!(parse_instant("2026-01-02T03:04:05Z"), Some(1_767_323_045));
    assert_eq!(parse_instant("2026-01-02T03:04:05"), None);
}

#[test]
fn an_interner_retains_its_first_values_and_counts_the_rest_apart() {
    let mut interner = Interner::new(2);
    assert_eq!(interner.id(Some("b")), 0);
    assert_eq!(interner.id(Some("a")), 1);
    assert_eq!(interner.id(Some("b")), 0);
    assert_eq!(interner.id(Some("c")), VALUE_OVERFLOW);
    assert_eq!(interner.id(None), VALUE_MISSING);
    assert_eq!(
        interner.id(Some(&"x".repeat(MAX_VALUE_BYTES + 1))),
        VALUE_INVALID
    );
    let dictionary = interner.finish();
    assert_eq!(dictionary.values, vec![Box::from("b"), Box::from("a")]);
    assert!(dictionary.overflowed);
    assert_eq!(dictionary.find("a"), Some(1));
    assert_eq!(dictionary.find("c"), None);
}

#[test]
fn the_dictionaries_of_a_build_stay_within_their_charge() {
    // Every value at the longest length, the limit reached and passed: what the
    // build allocates for one field against what it asks the budget for.
    for most in [1u64, 7, 100, 5_000] {
        let ((), peak) = crate::test_heap::measure(|| {
            let mut interner = Interner::new(most);
            for at in 0..most + 10 {
                let mut value = format!("{at:08}");
                value.push_str(&"v".repeat(MAX_VALUE_BYTES - value.len()));
                interner.id(Some(&value));
            }
            let dictionary = interner.finish();
            assert_eq!(dictionary.values.len() as u64, most);
            assert!(dictionary.held_bytes() <= dictionary_bytes(most));
        });
        assert!(
            peak <= dictionary_bytes(most) + 2 * MAX_VALUE_BYTES as u64,
            "{most} values: the heap peaked at {peak} bytes of {}",
            dictionary_bytes(most)
        );
    }
}

#[test]
fn records_round_trip_and_a_filter_tests_them() {
    let spec =
        Spec::parse(&json!({"fields": [{"name": "a", "from": "kv"}, {"name": "b", "from": "kv"}]}))
            .unwrap();
    let occurrence = Occurrence {
        row: 7,
        position: ArchivePosition { entry: 3, line: 9 }.pack(),
        time: -5,
        ids: [1, VALUE_MISSING, 0, 0, 0, 0, 0, 0],
    };
    let mut record = [0u8; MAX_RECORD_BYTES];
    occurrence.encode(spec.fields.len(), &mut record);
    let back = Occurrence::decode(&record[..spec.width()], spec.fields.len());
    assert_eq!(
        (back.row, back.entry(), back.line(), back.time),
        (7, 3, 9, -5)
    );
    assert_eq!(back.ids[..2], [1, VALUE_MISSING]);
    let resolved = Resolved {
        tests: vec![
            Test::Value { field: 0, id: 1 },
            Test::Value {
                field: 1,
                id: VALUE_MISSING,
            },
            Test::Entry(3),
            Test::Time { start: -10, end: 0 },
        ],
    };
    assert!(resolved.passes(&back));
    let missing_time = Occurrence {
        time: TIME_MISSING,
        ..back
    };
    assert!(!resolved.passes(&missing_time));
    assert!(
        Resolved {
            tests: vec![Test::NoTime]
        }
        .passes(&missing_time)
    );
    assert!(
        !Resolved {
            tests: vec![Test::Never]
        }
        .passes(&back)
    );
}
