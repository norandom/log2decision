//! Tests of the query: compiling within the budget, refused and adversarial queries,
//! automatic sort order, occurrences of dropped originals, and the memory a pipeline
//! allocates against its estimate.

use super::*;

#[test]
fn predicates_compile_once_within_the_budget() {
    let budget = budget();
    let q = Query::parse(r#"a | where match(_raw, "x") | rex "(?<u>\w+)""#, &budget).unwrap();
    assert!(q.is_predicate());
    assert!(!q.uses_occurrence());
    assert_eq!(q.reserved_bytes(), PARSER_BYTES + 2 * REGEX_HELD_BYTES);
    assert!(!Query::parse("a | head 1", &budget).unwrap().is_predicate());
    assert!(
        Query::parse("a | sort id", &budget)
            .unwrap()
            .run_bytes(1000, 100)
            > 1000 * 64
    );
}

#[test]
fn rejects_invalid_and_unsupported_queries_before_scanning() {
    let budget = budget();
    for text in [
        "",
        "search",
        "a OR",
        "a AND",
        "NOT",
        "(broken",
        "a)",
        "id=",
        "a | stats count",
        "a | eval x=1",
        "a | table id",
        "a | frobnicate",
        "a | search",
        "a || b",
        "| head 5",
        "x XOR y",
        "double==x",
        r#""unterminated"#,
        "()",
        "search | search foo",
        "[search foo]",
        "`macro`",
        "a ``` unclosed",
        "TERM(",
        "user IN ()",
        "user IN alice",
        "earliest=-24h",
        "earliest=@d",
        "earliest=yesterday",
        "a OR earliest=0",
        "NOT latest=0",
        "a | where",
        "a | where now() > 0",
        "a | where frob(1)",
        r#"a | where match(_raw, user)"#,
        "a | where x LIKE y",
        "a | where (1",
        "a | regex",
        r#"a | regex "[""#,
        r#"a | rex "no groups""#,
        r#"a | rex mode=sed "s/a/b/""#,
        r#"a | rex max_match=0 "(?<x>a)""#,
        r#"a | rex "(?<host>a)""#,
        "a | head x",
        "a | head 1 2",
        "a | tail -1",
        "a | sort",
        "a | sort num(",
        "a | dedup",
        "a | dedup keepevents=true x",
        "a | fields",
    ] {
        assert!(Query::parse(text, &budget).is_err(), "{text}");
    }
    for text in [
        "NOT ".repeat(MAX_DEPTH_FOR_TESTS + 1) + "id=x",
        "a ".repeat(300),
        "a".repeat(MAX_BYTES + 1),
        "a".to_owned() + &" | head 1".repeat(MAX_STAGES),
        "a".to_owned() + &r#" | regex "x""#.repeat(MAX_REGEXES + 1),
    ] {
        assert!(Query::parse(&text, &budget).is_err());
    }
}

#[test]
fn adversarial_arguments_neither_panic_nor_overflow() {
    for (query, expected) in [
        (r#"* | where substr(_raw, 2, 1e300) = "ogin x""#, true),
        (r#"* | where substr(_raw, -1e300, 2) = "lo""#, true),
        (r#"* | where substr(_raw, 1e300) = """#, true),
        (r#"* | where substr(_raw, -2) = " x""#, true),
        (r#"* | where substr(_raw, 1, -1) = "x""#, false),
        ("* | where isnull(round(score, 1e300))", true),
        ("* | where tonumber(\"zz\", 1e300) = 1", false),
        (
            "* | head 18446744073709551615 | tail 18446744073709551615",
            true,
        ),
        ("* | sort 0 id | dedup 18446744073709551615 id", true),
    ] {
        assert_eq!(hits(query, "login x"), expected, "{query}");
    }
    // A trailing escaped backslash in a quoted regex and a search phrase.
    assert!(hits(r#"* | regex _raw="a\\""#, r"x a\ y"));
    assert!(hits(r#"* | regex _raw="\"q\"""#, r#"say "q" now"#));
    assert!(hits(r#""a\\b""#, r"x a\b y"));
    // A leading star only tries segment starts, so a long blob stays linear.
    let blob = "a".repeat(200_000);
    let started = std::time::Instant::now();
    assert!(!hits("*a*a*a*a*b", &blob));
    assert!(hits("*a*a*a*a", &blob));
    assert!(started.elapsed().as_secs() < 5, "{:?}", started.elapsed());
}

#[test]
fn sort_auto_orders_numbers_then_ip_addresses_then_text() {
    let records: Vec<Record> = [
        ("A", "src=10.0.0.10"),
        ("B", "src=host-b"),
        ("C", "src=2.0.0.1"),
        ("D", "src=10.0.0.9"),
        ("E", "src=7"),
        ("F", "src=::1"),
    ]
    .into_iter()
    .map(|(id, text)| record(id, text, 0.5))
    .collect();
    assert_eq!(run("* | sort src", &records).join(" "), "E C D A F B");
    assert_eq!(run("* | sort str(src)", &records).join(" "), "A D C E F B");
    assert_eq!(run("* | sort - ip(src)", &records).join(" "), "F A D C B E");
}

#[test]
fn ordering_commands_clear_the_occurrences_of_dropped_originals() {
    let budget = budget();
    let mut records = table();
    for (i, r) in records.iter_mut().enumerate() {
        r.occurrences = vec![Occurrence {
            host: Some(format!("h{i}")),
            time: None,
            count: 1,
        }];
    }
    let offsets: Vec<usize> = (0..=records.len()).collect();
    for (query, bits) in [
        ("host=h* | dedup user", 0b00111),
        ("host=h* | sort limit=2 - score", 0b10010),
        ("host=h* | tail 2", 0b11000),
        ("host=h* | head 1", 0b00001),
        ("host!=h2 | dedup level consecutive=true", 0b00011),
        ("host=h* level=warn", 0b00101),
    ] {
        let q = Query::parse(query, &budget).unwrap();
        let mut mask = [0b11111_u64];
        let selected = q
            .select(
                &records,
                members(&records),
                Some(Occurrences {
                    mask: &mut mask,
                    offsets: &offsets,
                }),
                0,
                &budget,
            )
            .unwrap();
        assert_eq!(mask[0], bits, "{query}");
        assert_eq!(selected.len(), bits.count_ones() as usize, "{query}");
    }
}

#[test]
fn string_growth_is_estimated_and_refused_before_evaluation() {
    let budget = budget();
    let text = "x".repeat(100_000);
    let records = vec![record("R1", &text, 0.5)];
    let insert = "0123456789".repeat(10);
    let q = Query::parse(
        &format!(
            r#"* | where len(replace(replace(_raw, "(?:)", "{insert}"), "(?:)", "{insert}")) > 0"#
        ),
        &budget,
    )
    .unwrap();
    // Each replace may insert its replacement at every position.
    assert!(q.run_bytes(1, 100_000) > 1_000_000_000);
    let small = MemoryBudget::observe_with(
        &MemorySettings {
            memory_limit_bytes: Some(l2d_core::memory::PROCESS_BASELINE_BYTES + 64 * 1024 * 1024),
            ..Default::default()
        },
        || Ok(4_u64 << 30),
    )
    .unwrap();
    let error = q
        .select(&records, members(&records), None, 0, &small)
        .unwrap_err();
    assert!(error.contains("search pipeline"), "{error}");
    // What the caller holds beside the run counts against the same limit.
    let plain = Query::parse("* | sort id", &small).unwrap();
    assert!(
        plain
            .select(&records, members(&records), None, 0, &small)
            .is_ok()
    );
    assert!(
        plain
            .select(&records, members(&records), None, 64 * 1024 * 1024, &small)
            .is_err()
    );
}
// Heap counting for this test thread only: see `crate::test_heap`.
use crate::test_heap as heap;

#[test]
fn pipelines_allocate_within_their_admitted_estimate() {
    let budget = budget();
    let records: Vec<Record> = (0..2_000)
        .map(|i| {
            let text = format!(
                "GET /a?q={} user=u{} src=10.0.{}.{} status={} ¿¡«»‹›§¶†‡ msg=\"{}\"",
                "%".repeat(i % 40),
                i % 50,
                i % 7,
                i % 250,
                200 + i % 5,
                "word ".repeat(i % 60),
            );
            record(&format!("R{i:05}"), &text, (i % 97) as f64 / 97.0)
        })
        .collect();
    let longest = records.iter().map(|r| r.text.len()).max().unwrap() as u64;
    for query in [
        "* | sort - status, punct, - score",
        "* | dedup 2 punct user sortby - score",
        r#"* | rex "src=(?<ip>[\d.]+)" | where cidrmatch("10.0.0.0/16", ip) AND lower(user) . upper(msg) != "" | sort ip(ip)"#,
        r#"* | where len(replace(_raw, "u", "UUUU")) > 0 AND substr(msg, 2, 40) != "x""#,
        r#"status>=202 | regex _raw="q=%+" | head (score < 0.9) keeplast=true | tail 500"#,
        "* | where tostring(score * 1e300) != \"\" OR max(_raw, msg) = id",
    ] {
        let q = Query::parse(query, &budget).unwrap();
        let input = members(&records);
        let estimate = q.run_bytes(input.len() as u64, longest) + q.reserved_bytes();
        let (selected, peak) =
            heap::measure(|| q.select(&records, input, None, 0, &budget).unwrap());
        assert!(!selected.is_empty(), "{query}");
        assert!(
            peak <= estimate,
            "{query}: measured {peak} bytes, admitted {estimate}"
        );
    }
}
const MAX_DEPTH_FOR_TESTS: usize = search::MAX_DEPTH;
