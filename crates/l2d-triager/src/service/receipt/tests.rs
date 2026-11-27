use std::fs;
use std::io::Write;

use serde_json::{Value, json};

use super::super::allocate::{self, Slot};
use super::write::hex_into;
use super::*;

/// A receipt is published whole or not at all: a write that fails leaves no
/// receipt and no staging file, and one that exists is never replaced.
#[test]
fn a_receipt_is_published_whole_or_not_at_all() {
    let root = tempfile::tempdir().unwrap();
    let receipts = root.path().join("receipts");
    let handle = format!("{PREFIX}{}", "a".repeat(32));
    let (published, first) = publish(&receipts, &mut |out| {
        out.write_all(b"first\n").unwrap();
        Ok(handle.clone())
    })
    .unwrap();
    assert_eq!(published, handle);
    assert!(first);
    let path = receipts.join(format!("{handle}.{EXTENSION}"));
    assert_eq!(fs::read(&path).unwrap(), b"first\n");
    // A write that fails half-way: nothing under any name, no staging file left.
    let other = format!("{PREFIX}{}", "b".repeat(32));
    let failed = publish(&receipts, &mut |out| {
        out.write_all(&[7u8; 300_000]).unwrap();
        Err(L2dError::Runtime {
            detail: "the disk filled up".into(),
        })
    });
    assert!(failed.is_err());
    assert!(!receipts.join(format!("{other}.{EXTENSION}")).exists());
    // The same handle again: the receipt that exists stays as it is.
    let (_, again) = publish(&receipts, &mut |out| {
        out.write_all(b"second\n").unwrap();
        Ok(handle.clone())
    })
    .unwrap();
    assert!(!again);
    assert_eq!(fs::read(&path).unwrap(), b"first\n");
    let left: Vec<String> = fs::read_dir(&receipts)
        .unwrap()
        .map(|entry| entry.unwrap().file_name().to_string_lossy().into_owned())
        .collect();
    assert_eq!(left, [format!("{handle}.{EXTENSION}")]);
}

#[test]
fn receipt_handles_are_checked_before_a_file_is_named() {
    assert!(is_receipt(&format!("{PREFIX}{}", "0f".repeat(16))));
    for bad in [
        "rcpt-",
        "rcpt-0F0f0f0f0f0f0f0f0f0f0f0f0f0f0f0f",
        "rcpt-../../x",
        "H1",
    ] {
        assert!(!is_receipt(bad), "{bad}");
    }
}

/// The longest row a receipt writes fits its line and its buffer, and is written
/// without an allocation; a header of the most sets parses within the share a
/// reopen asks for it.
#[test]
fn the_longest_row_fits_and_a_header_parses_within_its_share() {
    let mut line = Vec::with_capacity(2 * MAX_ROW_BYTES);
    let slot = Slot {
        row: u64::MAX,
        pool: allocate::MAX_POOLS as u32,
        rank: allocate::MAX_SLOTS as u32,
        outside_candidate: true,
    };
    let ((), peak) = crate::test_heap::measure(|| {
        row_line(
            &mut line,
            u64::MAX,
            &[0xab; 32],
            u64::from(u32::MAX) - 1,
            &[3; MAX_SETS],
            &[u32::MAX; MAX_SETS],
            Some((allocate::MAX_SLOTS as usize - 1, &slot)),
        )
        .unwrap();
    });
    assert_eq!(peak, 0, "writing a row allocated {peak} bytes");
    assert!(line.len() <= MAX_ROW_BYTES, "{} bytes", line.len());
    let row: Row<'_> = serde_json::from_slice(&line).unwrap();
    assert_eq!(row.r.3, "3".repeat(MAX_SETS));
    // A header of sixteen sets, each with a long producer description.
    let set = json!({
        "handle": "set-0123456789abcdef0123456789abcdef", "kind": "selection",
        "producer": {"kind": "filter", "query": "q".repeat(512), "query_sha256": "0".repeat(64),
                     "syntax": "regex", "version": 1, "query_bytes": 4096,
                     "query_clipped": true, "case_insensitive": false},
        "origin": {"kind": "filter"}, "revision": "0".repeat(32), "parent": Value::Null,
        "inputs": vec!["view-0123456789abcdef0123456789abcdef"; 8], "values": true,
        "counts": {"unit": "distinct_originals", "parent": 1, "in": 1, "out": 0, "unknown": 0,
                   "retained_share": 1.0},
        "coverage": {"unit": "distinct_originals", "evaluated": 1, "not_evaluated": 0,
                     "reasons": [{"reason": "abstained", "distinct_originals": 1,
                                  "occurrences": 1}]},
    });
    let header = json!({"format": FORMAT, "sets": vec![set; MAX_SETS],
                        "contains": CONTAINS, "excludes": EXCLUDES});
    let text = header.to_string();
    let (parsed, peak) =
        crate::test_heap::measure(|| serde_json::from_slice::<Value>(text.as_bytes()).unwrap());
    assert_eq!(parsed, header);
    assert!(
        peak <= PARSE_FACTOR * text.len() as u64,
        "a header of {} bytes parsed into {peak} bytes",
        text.len()
    );
}

#[test]
fn a_row_line_is_read_without_an_allocation() {
    let line = format!(
        "{{\"r\":[\"r-0000000100000002\",\"{}\",3,\"0123\",\"3f800000\",[0,1,2,1]]}}",
        "ab".repeat(32)
    );
    let (row, peak) = crate::test_heap::measure(|| {
        let row: Row<'_> = serde_json::from_slice(line.as_bytes()).unwrap();
        row.r.2 + u64::from(row.r.5.unwrap().2)
    });
    assert_eq!(row, 5);
    assert_eq!(peak, 0, "reading a row allocated {peak} bytes");
    let mut out = [0u8; 8];
    assert_eq!(
        hex_into(&1.0f32.to_bits().to_be_bytes(), &mut out),
        "3f800000"
    );
}
