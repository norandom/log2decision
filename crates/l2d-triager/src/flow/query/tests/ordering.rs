//! Tests of the query: ordering commands, and occurrence filters.

use super::*;

#[test]
fn ordering_commands_reorder_and_truncate_originals() {
    let t = table();
    for (query, expected) in [
        ("* | sort - score", "B E D C A"),
        ("* | sort -score, +id", "B E D C A"),
        ("* | sort score desc", "B E D C A"),
        ("* | sort n", "D B A C E"),
        ("* | sort num(n)", "D B A C E"),
        ("* | sort str(n)", "A C D B E"),
        // Descending reverses numbers before text; missing values stay last.
        ("* | sort - n", "E C A B D"),
        ("* | sort - level", "A C B D E"),
        ("* | sort level, id", "B A C D E"),
        ("* | sort 2 -score", "B E"),
        ("* | sort limit=1 id", "A"),
        ("* | head 2", "A B"),
        ("* | head", "A B C D E"),
        ("* | head (score < 0.8)", "A"),
        ("* | head (score < 0.8) keeplast=true", "A B"),
        ("* | head (level=\"warn\") null=true", "A"),
        ("* | tail 2", "E D"),
        ("* | dedup user", "A B C"),
        ("* | dedup user keepempty=true", "A B C E"),
        ("* | dedup 2 user", "A B C D"),
        ("* | dedup level consecutive=true", "A B C"),
        ("* | dedup user sortby - score", "B C A"),
        ("* | sort -score | dedup user | head 2", "B C"),
        // Non-numeric values compare as text, as in Splunk: "x" > "5".
        ("n>5 | sort -n", "E C A B"),
        ("n>5 n!=x | sort -n", "C A B"),
    ] {
        assert_eq!(run(query, &t).join(" "), expected, "{query}");
    }
}

#[test]
fn occurrence_filters_clear_groups_and_ordering_refuses_them() {
    let mut r = record("R1", "login user=bob", 0.5);
    let at = |host: &str, time: &str| Occurrence {
        host: Some(host.into()),
        time: Some(time.into()),
        count: 2,
    };
    r.occurrences = vec![
        at("edge-01", "2026-11-18T10:00:00Z"),
        at("edge-02", "2026-11-18T11:30:00Z"),
        Occurrence {
            host: None,
            time: None,
            count: 1,
        },
    ];
    let records = vec![r, record("R2", "other", 0.1)];
    let budget = budget();
    let offsets = [0, 3, 3];
    for (query, bits, kept) in [
        ("host=edge-*", 0b011, 1),
        ("NOT host=edge-01", 0b110, 1),
        ("host!=edge-01", 0b010, 1),
        ("earliest=11/18/2026:11:00:00", 0b010, 1),
        ("latest=2026-11-18T11:00:00Z login", 0b001, 1),
        // 10:00Z is 1794996000 and 11:30Z is 1795001400.
        ("earliest=1795000000 latest=1795003000", 0b010, 1),
        ("earliest=1794996000 latest=1794996001", 0b001, 1),
        ("* | where _time >= 1795001400", 0b010, 1),
        ("host=edge-02 | head 0", 0b000, 0),
        ("host=nowhere", 0b000, 0),
    ] {
        let q = Query::parse(query, &budget).unwrap();
        assert!(q.uses_occurrence(), "{query}");
        let mut mask = [0b111_u64];
        let selected = q
            .select(
                &records,
                vec![Member {
                    record: 0,
                    occurrences: 5,
                    allocation: None,
                }],
                Some(Occurrences {
                    mask: &mut mask,
                    offsets: &offsets,
                }),
                0,
                &budget,
            )
            .unwrap();
        assert_eq!((mask[0], selected.len()), (bits, kept), "{query}");
    }
    let q = Query::parse("host=edge-01", &budget).unwrap();
    assert!(
        q.select(&records, members(&records), None, 0, &budget)
            .is_err()
    );
    for query in [
        "* | sort host",
        "* | dedup _time",
        "* | head (host=\"a\")",
        r#"* | rex field=host "(?<x>.)""#,
    ] {
        let error = Query::parse(query, &budget).err().unwrap();
        assert!(error.contains("occurrence"), "{query}: {error}");
    }
}
