//! Tests of the adapters: reading lines, counting values before parsing, tool results,
//! and the substitution of bound names.

use super::recipe::substitute;
use super::*;
use std::collections::BTreeMap;

fn lines(text: &[u8]) -> Vec<Option<Vec<u8>>> {
    let mut input = BufReader::with_capacity(16, text);
    let mut line = Vec::new();
    let mut found = Vec::new();
    loop {
        match read_line(&mut input, &mut line).unwrap() {
            Line::End => return found,
            Line::TooLong => found.push(None),
            Line::Read => found.push(Some(line.clone())),
        }
    }
}

#[test]
fn lines_are_read_whole_and_long_ones_are_passed_over() {
    assert_eq!(
        lines(b"one\r\n\ntwo two two two two two\nlast"),
        [
            Some(b"one".to_vec()),
            Some(Vec::new()),
            Some(b"two two two two two two".to_vec()),
            Some(b"last".to_vec())
        ]
    );
    let mut long = vec![b'x'; MAX_REQUEST_BYTES + 1];
    long.extend_from_slice(b"\nnext\n");
    assert_eq!(lines(&long), [None, Some(b"next".to_vec())]);
    let mut fits = vec![b'x'; MAX_REQUEST_BYTES];
    fits.push(b'\n');
    assert_eq!(lines(&fits).len(), 1);
    assert!(lines(&fits)[0].is_some());
    assert!(lines(b"").is_empty());
}

#[test]
fn values_are_counted_outside_strings_before_a_line_is_parsed() {
    let list = |count: usize| format!("[{}]", vec!["[]"; count].join(","));
    // An array of n empty arrays holds n + 1 values and is counted as 2n + 1: the
    // count is an upper bound of the values.
    assert!(!too_many_values(
        list(MAX_REQUEST_VALUES / 2 - 1).as_bytes()
    ));
    assert!(too_many_values(list(MAX_REQUEST_VALUES / 2).as_bytes()));
    // Brackets and commas inside strings are text, also after an escaped quote.
    let text = format!(
        r#"{{"a":"{}\"{}"}}"#,
        "[,".repeat(2_000),
        "{,".repeat(2_000)
    );
    assert!(serde_json::from_str::<Value>(&text).is_ok());
    assert!(!too_many_values(text.as_bytes()));
    let members = format!(
        "{{{}}}",
        (0..MAX_REQUEST_VALUES - 2)
            .map(|index| format!(r#""k{index}":0"#))
            .collect::<Vec<_>>()
            .join(",")
    );
    assert!(!too_many_values(members.as_bytes()));
    let one_more = format!(r#"[{members},0]"#);
    assert!(too_many_values(one_more.as_bytes()));
}

#[test]
fn a_tool_result_is_one_line_with_both_forms() {
    let payload = json!({"v": 1, "status": "ready", "text": "a \"b\"\n\\"}).to_string();
    let written = tool_result(&json!("id-1"), &payload, false);
    assert!(!written.contains('\n'));
    let reply: Value = serde_json::from_str(&written).unwrap();
    assert_eq!(reply["id"], "id-1");
    assert_eq!(reply["result"]["isError"], false);
    assert_eq!(reply["result"]["structuredContent"]["text"], "a \"b\"\n\\");
    assert_eq!(reply["result"]["content"][0]["text"], payload.as_str());
    let result = serde_json::to_string(&reply["result"]).unwrap();
    assert!(result.len() <= crate::service::transport_bytes(&payload));
}

#[test]
fn a_recipe_substitutes_only_bound_names() {
    let mut bound = BTreeMap::new();
    bound.insert("S".to_string(), json!("snap-1"));
    let mut args = json!({"scope": "$S", "sets": {"a": "$S"}, "list": ["$S", "S", 1]});
    substitute(&mut args, &bound).unwrap();
    assert_eq!(
        args,
        json!({"scope": "snap-1", "sets": {"a": "snap-1"}, "list": ["snap-1", "S", 1]})
    );
    let mut unbound = json!({"scope": "$T"});
    assert!(substitute(&mut unbound, &bound).is_err());
}
