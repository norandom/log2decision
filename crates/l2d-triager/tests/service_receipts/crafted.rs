//! A receipt made by hand, its digests right, is read only where a save writes a set:
//! a set whose handle is a word of the request is refused, and so are a request with a
//! field a save does not write, a budget that breaks a rule a request is read by (a pool
//! named like a set among them) and operands that are not the first inputs of the work
//! set. A description that does not read saves
//! a recipe that says it cannot be replayed. A header that is damaged is refused before
//! the rows are read, and a judgment whose detail is no object before its record is.

use super::damaged::{candidate, damaged, final_set, host, judged_receipts, parts_of, refusal};
use super::*;

/// `value` with every string that is `old` replaced by `new`: a set named so wherever
/// the header names it.
fn renamed(value: &Value, old: &str, new: &str) -> Value {
    match value {
        Value::String(text) if text == old => json!(new),
        Value::Array(items) => items.iter().map(|item| renamed(item, old, new)).collect(),
        Value::Object(fields) => Value::Object(
            fields
                .iter()
                .map(|(key, item)| (key.clone(), renamed(item, old, new)))
                .collect(),
        ),
        other => other.clone(),
    }
}

/// Where the final work set is among the sets `header` lists.
fn final_at(header: &Value) -> usize {
    header["sets"]
        .as_array()
        .unwrap()
        .iter()
        .position(|set| set["kind"] == "final")
        .unwrap()
}

/// A set every save names by a handle of its kind, `<kind>-` and 32 hex digits. One
/// named by a word of the request, by a pool's name or by nothing is no set a save
/// wrote, wherever the header names it, and is refused before the request is read.
#[test]
fn a_set_named_like_a_word_of_the_request_is_refused_as_damaged() {
    let (host, options) = host();
    let (parts, receipts) = final_set(&host);
    let intact = parts.clone().write(&receipts);
    let header = parts.header();
    let operands: Vec<String> = header["allocation"]["operands"]
        .as_array()
        .unwrap()
        .iter()
        .map(|operand| operand.as_str().unwrap().to_string())
        .collect();
    let words = [
        "not_evaluated",
        "record_id_ascending",
        "seeded_hash",
        "general",
        "",
    ];
    let mut found = Vec::new();
    let mut wanted = Vec::new();
    for word in words {
        for operand in &operands {
            let mut changed = parts.clone();
            changed.set_header(&renamed(&header, operand, word));
            let receipt = changed.write(&receipts);
            found.push((word, refusal(&host, &options, &receipt, &intact)));
            wanted.push((word, damaged("a set's handle is not one of its kind")));
        }
    }
    assert_eq!(found, wanted);
}

/// A request's budget is read by the rules a request is read by, so that no recipe is
/// written that its replay would refuse: a pool name a request does not take (with a
/// '-', or a set's handle) or names twice, a limit of no slot or above the total, limits
/// that do not add up to the total, a total above the most slots, an order of no key,
/// one that names a kind twice or does not end with the record ID, and a seed without
/// `seeded_hash` or `seeded_hash` without a seed are refused.
#[test]
fn a_request_that_breaks_a_rule_of_a_budget_is_refused_as_damaged() {
    let (host, options) = host();
    let (parts, receipts) = final_set(&host);
    let intact = parts.clone().write(&receipts);
    let saved = parts.header();
    let operand = saved["allocation"]["operands"][1].clone();
    // The saved budget: total 7; `general` (3, score_desc), `unfamiliar` (2) and
    // `audit` (2, seeded_hash with seed 5), each order ending with the record ID.
    /// A change of the budget, given the handle of an operand.
    type Change = fn(&mut Value, &Value);
    let cases: [(&str, Change); 12] = [
        ("a pool name with a '-'", |budget, _| {
            budget["pools"][0]["name"] = json!("gen-1");
        }),
        ("a pool named like a set", |budget, operand| {
            budget["pools"][0]["name"] = operand.clone();
        }),
        ("a pool name given twice", |budget, _| {
            budget["pools"][1]["name"] = json!("general");
        }),
        ("a limit of no slot", |budget, _| {
            budget["pools"][1]["limit"] = json!(0);
        }),
        ("a limit above the total", |budget, _| {
            budget["pools"][1]["limit"] = json!(8);
        }),
        ("limits that do not add up to the total", |budget, _| {
            budget["total"] = json!(8);
        }),
        ("a total above the most slots", |budget, _| {
            budget["total"] = json!(10_001);
            budget["pools"][0]["limit"] = json!(9_997);
        }),
        ("an order of no key", |budget, _| {
            budget["pools"][1]["order"] = json!([]);
        }),
        ("an order that names a kind twice", |budget, _| {
            budget["pools"][1]["order"] = json!(["record_id_ascending", "record_id_ascending"]);
        }),
        (
            "an order that does not end with the record ID",
            |budget, _| {
                budget["pools"][2]["order"] = json!(["record_id_ascending", "seeded_hash"]);
            },
        ),
        ("a seed without seeded_hash", |budget, _| {
            budget["pools"][1]["seed"] = json!(5);
        }),
        ("seeded_hash without a seed", |budget, _| {
            budget["pools"][2].as_object_mut().unwrap().remove("seed");
        }),
    ];
    let mut found = Vec::new();
    for (case, change) in cases {
        let mut header = saved.clone();
        change(&mut header["allocation"]["spec"]["budget"], &operand);
        let mut changed = parts.clone();
        changed.set_header(&header);
        let receipt = changed.write(&receipts);
        found.push((case, refusal(&host, &options, &receipt, &intact)));
    }
    let not_as_saved = damaged("the allocation's request is not as a save writes it");
    let wanted: Vec<(&str, (String, String))> = cases
        .iter()
        .map(|(case, _)| (*case, not_as_saved.clone()))
        .collect();
    assert_eq!(found, wanted);
}

/// A request is read as a save writes it: a field a save does not write is refused
/// rather than shown, as are a scope that is not the population the work set was made
/// in and a score key that names no set the work set was made from, or one of them
/// that keeps no scores.
#[test]
fn a_request_that_is_not_as_a_save_writes_it_is_refused_as_damaged() {
    let (host, options) = host();
    let (parts, receipts) = final_set(&host);
    let intact = parts.clone().write(&receipts);
    let saved = parts.header();
    let operand = saved["allocation"]["operands"][1].clone();
    /// A change of the request, given the handle of an operand.
    type Change = fn(&mut Value, &Value);
    let cases: [(&str, Change); 5] = [
        ("a field a save does not write", |spec, operand| {
            spec["note"] = operand.clone();
        }),
        ("a pool's field a save does not write", |spec, operand| {
            spec["budget"]["pools"][1]["note"] = operand.clone();
        }),
        ("a mode a save does not write", |spec, _| {
            spec["mode"] = json!("view");
        }),
        ("a limit that is no whole number", |spec, _| {
            spec["budget"]["pools"][0]["limit"] = json!(3.0);
        }),
        (
            "a scope that is not where the set was made",
            |spec, operand| {
                spec["scope"] = operand.clone();
            },
        ),
    ];
    let mut found = Vec::new();
    for (case, change) in cases {
        let mut header = saved.clone();
        change(&mut header["allocation"]["spec"], &operand);
        let mut changed = parts.clone();
        changed.set_header(&header);
        let receipt = changed.write(&receipts);
        found.push((case, refusal(&host, &options, &receipt, &intact)));
    }
    let unknown = json!("set-0123456789abcdef0123456789abcdef");
    let keys = [
        ("a score key of no set", &unknown),
        ("a score key of a set that keeps no scores", &operand),
    ];
    for (case, handle) in keys {
        let mut header = saved.clone();
        header["allocation"]["spec"]["budget"]["pools"][0]["order"][0] =
            json!({"score_desc": handle});
        let mut changed = parts.clone();
        changed.set_header(&header);
        let receipt = changed.write(&receipts);
        found.push((case, refusal(&host, &options, &receipt, &intact)));
    }
    let not_as_saved = damaged("the allocation's request is not as a save writes it");
    let wanted = vec![
        ("a field a save does not write", not_as_saved.clone()),
        ("a pool's field a save does not write", not_as_saved.clone()),
        ("a mode a save does not write", not_as_saved.clone()),
        ("a limit that is no whole number", not_as_saved.clone()),
        ("a scope that is not where the set was made", not_as_saved),
        (
            "a score key of no set",
            damaged("a pool's order does not read"),
        ),
        (
            "a score key of a set that keeps no scores",
            damaged("a pool's order does not read"),
        ),
    ];
    assert_eq!(found, wanted);
}

/// The operands of an allocation are the first inputs of its work set, in their order:
/// operands given in another order, or one given twice, are refused.
#[test]
fn operands_that_are_not_the_first_inputs_of_the_work_set_are_refused_as_damaged() {
    let (host, options) = host();
    let (parts, receipts) = final_set(&host);
    let intact = parts.clone().write(&receipts);
    let saved = parts.header();
    let mut found = Vec::new();
    for case in ["reversed", "twice"] {
        let mut header = saved.clone();
        let allocation = &mut header["allocation"];
        match case {
            "reversed" => {
                allocation["operands"].as_array_mut().unwrap().reverse();
                allocation["names"].as_array_mut().unwrap().reverse();
            }
            _ => allocation["operands"][1] = allocation["operands"][0].clone(),
        }
        let mut changed = parts.clone();
        changed.set_header(&header);
        let receipt = changed.write(&receipts);
        found.push((case, refusal(&host, &options, &receipt, &intact)));
    }
    let refused = damaged("the allocation's operands are not the first inputs of its work set");
    assert_eq!(
        found,
        vec![("reversed", refused.clone()), ("twice", refused)]
    );
}

/// The names of an allocation's operands are the keys of its request's `sets`: a name
/// given twice, one that is no string and one no request takes are refused, so that no
/// recipe is written whose `sets` hold fewer sets than the work set was allocated over.
#[test]
fn operand_names_that_are_not_the_keys_of_a_request_are_refused_as_damaged() {
    let (host, options) = host();
    let (parts, receipts) = final_set(&host);
    let intact = parts.clone().write(&receipts);
    let saved = parts.header();
    let first = saved["allocation"]["names"][0].clone();
    for name in [first, json!(5), json!("gen-1")] {
        let mut header = saved.clone();
        header["allocation"]["names"][1] = name.clone();
        let mut changed = parts.clone();
        changed.set_header(&header);
        let receipt = changed.write(&receipts);
        assert_eq!(
            refusal(&host, &options, &receipt, &intact),
            damaged("the allocation's operands are not those of its sets"),
            "{name}"
        );
    }
}

/// A final work set whose description states a budget that is no object reopens as it
/// was saved, and its save says that the recipe cannot be replayed rather than write a
/// call that would be refused.
#[test]
fn a_description_that_does_not_read_saves_a_recipe_that_is_not_replayable() {
    let (host, options) = host();
    let (mut parts, receipts) = final_set(&host);
    let mut header = parts.header();
    let at = final_at(&header);
    header["sets"][at]["producer"]["budget"] = json!(5);
    parts.set_header(&header);
    let receipt = parts.write(&receipts);
    let session = second(&host, &options);
    let opened = session.ok("triager_open", json!({"v": 1, "receipt": receipt}));
    let saved = session.ok("triager_save", json!({"v": 1, "handle": opened["set"]}));
    assert_eq!(saved["recipe"]["replayable"], false, "{saved}");
    let reason = saved["recipe"]["reason"].as_str().unwrap();
    assert!(reason.contains("does not read"), "{reason}");
    assert!(reason.contains(opened["set"].as_str().unwrap()), "{reason}");
}

/// The header is read whole before any row: a source that is no object is refused as
/// such, although a row after it does not read either.
#[test]
fn a_source_that_is_no_object_is_refused_before_the_rows_are_read() {
    let (host, options) = host();
    let (parts, receipts) = candidate(&host);
    let intact = parts.clone().write(&receipts);
    let mut changed = parts;
    let mut header = changed.header();
    header["source"] = json!(["private"]);
    changed.set_header(&header);
    changed.rows[0] = b"{\"r\":5}".to_vec();
    let receipt = changed.write(&receipts);
    assert_eq!(
        refusal(&host, &options, &receipt, &intact),
        damaged("the header's source is no JSON object")
    );
}

/// A judgment line whose detail is no object is malformed, whatever record it names:
/// it is refused as such before its record handle is read.
#[test]
fn a_judgment_whose_detail_is_no_object_is_refused_before_its_record_is_read() {
    let (host, options) = host();
    let (intact, receipt) = judged_receipts(&host);
    let (mut parts, receipts) = parts_of(&host, &json!(receipt));
    let at = (parts.preamble["recipe_steps"].as_u64().unwrap()
        + parts.preamble["entries"].as_u64().unwrap()) as usize;
    let mut line: Value = serde_json::from_slice(&parts.body[at]).unwrap();
    assert!(line["judged"][2].is_string(), "{line}");
    line["judged"][1] = json!("no record");
    parts.body[at] = line.to_string().into_bytes();
    let receipt = parts.write(&receipts);
    assert_eq!(
        refusal(&host, &options, &receipt, &intact),
        damaged("a judgment line is malformed")
    );
}
