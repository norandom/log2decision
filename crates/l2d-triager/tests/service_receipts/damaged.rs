//! A receipt whose digests are right but whose content is not as a save writes it is
//! refused as damaged, and never by a worker that panics: a header that is no object,
//! a source that is no object, a row value that is no ASCII text, allocation counts that
//! do not add up and a judgment whose detail is no object. A reopened final work set
//! whose retained budget is no object saves without a panic.

use std::path::{Path, PathBuf};

use sha2::{Digest, Sha256};

use super::*;

/// A receipt cut into its sections: the preamble, the header, the lines of the recipe,
/// the entry names and the judgments, the rows and the trailer.
#[derive(Clone)]
pub(super) struct Parts {
    pub(super) preamble: Value,
    header: Vec<u8>,
    pub(super) body: Vec<Vec<u8>>,
    pub(super) rows: Vec<Vec<u8>>,
    trailer: Value,
}

impl Parts {
    fn read(bytes: &[u8]) -> Self {
        let mut lines: Vec<Vec<u8>> = bytes
            .split(|byte| *byte == b'\n')
            .map(<[u8]>::to_vec)
            .collect();
        assert_eq!(
            lines.pop(),
            Some(Vec::new()),
            "a receipt ends with a line end"
        );
        let preamble: Value = serde_json::from_slice(&lines[0]).unwrap();
        let count = |field: &str| preamble[field].as_u64().unwrap() as usize;
        let body_end = 2 + count("recipe_steps") + count("entries") + count("judged");
        let rows_end = body_end + count("rows");
        assert_eq!(lines.len(), rows_end + 1, "{preamble}");
        Self {
            header: lines[1].clone(),
            body: lines[2..body_end].to_vec(),
            rows: lines[body_end..rows_end].to_vec(),
            trailer: serde_json::from_slice(&lines[rows_end]).unwrap(),
            preamble,
        }
    }

    pub(super) fn header(&self) -> Value {
        serde_json::from_slice(&self.header).unwrap()
    }

    pub(super) fn set_header(&mut self, header: &Value) {
        self.header = header.to_string().into_bytes();
    }

    /// Writes the receipt into `receipts` with every count and digest made as a save
    /// makes them, and returns its handle.
    pub(super) fn write(mut self, receipts: &Path) -> String {
        self.preamble["header_bytes"] = json!(self.header.len());
        let preamble = self.preamble.to_string().into_bytes();
        // The content takes the header without its lineage.
        let unlinked = match serde_json::from_slice::<Value>(&self.header) {
            Ok(Value::Object(mut fields)) => {
                fields.insert("lineage".into(), Value::Null);
                Value::Object(fields).to_string().into_bytes()
            }
            _ => self.header.clone(),
        };
        let (mut receipt, mut content, mut rows) = (Sha256::new(), Sha256::new(), Sha256::new());
        let mut lines: Vec<&[u8]> = vec![preamble.as_slice(), self.header.as_slice()];
        lines.extend(self.body.iter().map(Vec::as_slice));
        lines.extend(self.rows.iter().map(Vec::as_slice));
        for line in &lines {
            receipt.update(line);
            receipt.update(b"\n");
        }
        for line in std::iter::once(&unlinked)
            .chain(&self.body)
            .chain(&self.rows)
        {
            content.update(line);
            content.update(b"\n");
        }
        for line in &self.rows {
            rows.update(line);
            rows.update(b"\n");
        }
        let handle = format!("rcpt-{}", &format!("{:x}", receipt.finalize())[..32]);
        let end = &mut self.trailer["end"];
        end["receipt"] = json!(handle);
        end["content_sha256"] = json!(format!("{:x}", content.finalize()));
        end["rows_sha256"] = json!(format!("{:x}", rows.finalize()));
        let trailer = self.trailer.to_string().into_bytes();
        lines.push(&trailer);
        let mut bytes = Vec::new();
        for line in &lines {
            bytes.extend_from_slice(line);
            bytes.push(b'\n');
        }
        std::fs::write(receipts.join(format!("{handle}.receipt")), bytes).unwrap();
        handle
    }
}

/// The parts of the receipt `receipt` of `host`, and the directory of its receipts.
/// Written again unchanged they are the same receipt: the digests are made as a save
/// makes them.
pub(super) fn parts_of(host: &Host, receipt: &Value) -> (Parts, PathBuf) {
    let receipt = receipt.as_str().unwrap();
    let receipts = host.dir.path().join("receipts");
    let path = receipts.join(format!("{receipt}.receipt"));
    let bytes = std::fs::read(&path).unwrap();
    let parts = Parts::read(&bytes);
    assert_eq!(parts.clone().write(&receipts), receipt);
    assert_eq!(std::fs::read(&path).unwrap(), bytes);
    (parts, receipts)
}

pub(super) fn host() -> (Host, HostOptions) {
    let entries = auth_entries();
    let options = options(&oracle(&entries, ".log"));
    (Host::new(&entries, options.clone()), options)
}

/// A candidate receipt of D = A − B with C beside it.
pub(super) fn candidate(host: &Host) -> (Parts, PathBuf) {
    let sets = reduce(host);
    let saved = host.ok(
        "triager_save",
        json!({"v": 1, "handle": sets.d, "sets": {"c": sets.c}}),
    );
    parts_of(host, &saved["receipt"])
}

/// A final work set's receipt: the budget of the recipe allocated over D and C.
pub(super) fn final_set(host: &Host) -> (Parts, PathBuf) {
    let sets = reduce(host);
    let made = allocate(host, &sets.snapshot, &sets.d, &sets.c);
    let saved = host.ok("triager_save", json!({"v": 1, "handle": made["set"]}));
    parts_of(host, &saved["receipt"])
}

/// What another server says when it reopens `receipt`, which it must refuse; it then
/// reopens `intact` and counts that one receipt opened: the refused one reopened
/// nothing and the server goes on.
pub(super) fn refusal(
    host: &Host,
    options: &HostOptions,
    receipt: &str,
    intact: &str,
) -> (String, String) {
    let session = second(host, options);
    let refused = session.err("triager_open", json!({"v": 1, "receipt": receipt}));
    let opened = session.ok("triager_open", json!({"v": 1, "receipt": intact}));
    let snapshot = opened["snapshot"].as_str().unwrap();
    assert_eq!(session.activity(snapshot)["receipts_opened"], 1);
    refused
}

pub(super) fn damaged(what: &str) -> (String, String) {
    (
        "refused".into(),
        format!("the receipt is damaged: {what}; nothing was reopened"),
    )
}

fn header_refused(shape: Value) {
    let (host, options) = host();
    let (parts, receipts) = candidate(&host);
    let intact = parts.clone().write(&receipts);
    let mut changed = parts;
    changed.header = shape.to_string().into_bytes();
    let receipt = changed.write(&receipts);
    assert_eq!(
        refusal(&host, &options, &receipt, &intact),
        damaged("the header is no JSON object"),
        "a header {shape}"
    );
}

#[test]
fn a_header_that_is_an_array_is_refused_as_damaged() {
    header_refused(json!([]));
}

#[test]
fn a_header_that_is_a_number_is_refused_as_damaged() {
    header_refused(json!(5));
}

#[test]
fn a_header_that_is_a_string_is_refused_as_damaged() {
    header_refused(json!("x"));
}

#[test]
fn a_header_that_is_a_truth_value_is_refused_as_damaged() {
    header_refused(json!(true));
}

#[test]
fn a_header_that_is_null_is_refused_as_damaged() {
    header_refused(Value::Null);
}

#[test]
fn a_source_that_is_no_object_is_refused_as_damaged() {
    let (host, options) = host();
    let (parts, receipts) = candidate(&host);
    let intact = parts.clone().write(&receipts);
    let mut changed = parts;
    let mut header = changed.header();
    header["source"] = json!(["private"]);
    changed.set_header(&header);
    let receipt = changed.write(&receipts);
    assert_eq!(
        refusal(&host, &options, &receipt, &intact),
        damaged("the header's source is no JSON object")
    );
}

/// The values of a row are eight hex digits a set that keeps values; a two-byte
/// character across the end of the first is no hex digit, and no reason to panic.
#[test]
fn a_row_value_that_is_no_ascii_text_is_refused_as_damaged() {
    let (host, options) = host();
    let snapshot = host.open("private")["snapshot"].clone();
    let top = |k: u64| host.select_top(snapshot.as_str().unwrap(), k)["set"].clone();
    let (a, b) = (top(40), top(20));
    let view = host.ok(
        "triager_compose",
        json!({"v": 1, "mode": "view", "snapshot": snapshot, "sets": {"a": a, "b": b},
               "expr": {"union": ["a", "b"]}}),
    )["view"]
        .clone();
    let saved = host.ok("triager_save", json!({"v": 1, "handle": view}));
    let (parts, receipts) = parts_of(&host, &saved["receipt"]);
    let intact = parts.clone().write(&receipts);
    let valued = parts.preamble["valued"].as_u64().unwrap() as usize;
    assert!(valued >= 2, "two sets keep values: {}", parts.preamble);
    let mut changed = parts;
    let mut row: Value = serde_json::from_slice(&changed.rows[0]).unwrap();
    row["r"][4] = json!(format!("0000000é{}", "0".repeat(8 * valued - 9)));
    changed.rows[0] = row.to_string().into_bytes();
    let receipt = changed.write(&receipts);
    assert_eq!(
        refusal(&host, &options, &receipt, &intact),
        damaged("a value is not 8 hex digits")
    );
}

/// A result states what a pool left unused and what the budget left unused, and how
/// many slots were drawn outside the candidate: counts that make these no number are
/// refused.
#[test]
fn allocation_counts_that_do_not_add_up_are_refused_as_damaged() {
    let (host, options) = host();
    let (parts, receipts) = final_set(&host);
    let intact = parts.clone().write(&receipts);
    let saved = parts.header();
    let limit = saved["allocation"]["pools"][0]["limit"].as_u64().unwrap();
    let cases = [
        "a pool selects more than its limit",
        "the budget holds fewer slots than the work set",
        "the pools draw more outside the candidate than a count holds",
    ];
    let found: Vec<(&str, (String, String))> = cases
        .iter()
        .map(|case| {
            let mut header = saved.clone();
            let allocation = &mut header["allocation"];
            match *case {
                "a pool selects more than its limit" => {
                    allocation["pools"][0]["selected"] = json!(limit + 1);
                }
                "the budget holds fewer slots than the work set" => {
                    allocation["spec"]["budget"]["total"] = json!(0);
                }
                _ => {
                    for pool in [1, 2] {
                        allocation["pools"][pool]["outside_candidate"] = json!(u64::MAX);
                    }
                }
            }
            let mut changed = parts.clone();
            changed.set_header(&header);
            let receipt = changed.write(&receipts);
            (*case, refusal(&host, &options, &receipt, &intact))
        })
        .collect();
    let wanted: Vec<(&str, (String, String))> = cases
        .iter()
        .map(|case| {
            (
                *case,
                damaged("the allocation's pools and their counts disagree"),
            )
        })
        .collect();
    assert_eq!(found, wanted);
}

/// A view of B saved beside an issued batch of B with a judgment: the handle of the
/// receipt, and of one whose first judgment has a detail that is no object.
pub(super) fn judged_receipts(host: &Host) -> (String, String) {
    let snapshot = host.open("private")["snapshot"].clone();
    let b = host.select_filter(snapshot.as_str().unwrap(), "glob", "*login*")["set"].clone();
    let issue = |producer: Value| {
        let mut producer = producer;
        producer["kind"] = json!("recommend");
        producer["method"] = json!("issued_batch");
        host.ok(
            "triager_select",
            json!({"v": 1, "scope": b, "producer": producer}),
        )
    };
    let batch = issue(json!({"action": "issue", "limit": 6}));
    let issued = batch["records"][0]["id"].clone();
    issue(
        json!({"action": "submit", "batch": batch["batch"], "expected_revision": 1,
                 "model": "dev/model@1", "prompt_revision": "p1",
                 "items": [{"id": issued, "outcome": "recommend", "reason": "repeated"}]}),
    );
    let judged = issue(json!({"action": "collect"}))["set"].clone();
    let view = host.ok(
        "triager_compose",
        json!({"v": 1, "mode": "view", "snapshot": snapshot, "sets": {"b": b}, "expr": "b"}),
    )["view"]
        .clone();
    let saved = host.ok(
        "triager_save",
        json!({"v": 1, "handle": view, "sets": {"j": judged}}),
    );
    let (parts, receipts) = parts_of(host, &saved["receipt"]);
    let intact = parts.clone().write(&receipts);
    assert!(parts.preamble["judged"].as_u64().unwrap() >= 1);
    let at = (parts.preamble["recipe_steps"].as_u64().unwrap()
        + parts.preamble["entries"].as_u64().unwrap()) as usize;
    let mut changed = parts;
    let mut line: Value = serde_json::from_slice(&changed.body[at]).unwrap();
    assert!(line["judged"][2].is_object(), "{line}");
    line["judged"][2] = json!("a judgment");
    changed.body[at] = line.to_string().into_bytes();
    (intact, changed.write(&receipts))
}

/// The detail of a judgment is an object, which an evidence read adds the run to.
#[test]
fn a_judgment_whose_detail_is_no_object_is_refused_as_damaged() {
    let (host, options) = host();
    let (intact, receipt) = judged_receipts(&host);
    assert_eq!(
        refusal(&host, &options, &receipt, &intact),
        damaged("a judgment line is malformed")
    );
}

/// The recipe of a reopened final work set is made from the budget its receipt
/// describes; one that is no object leaves the budget as it is and does not panic.
#[test]
fn a_reopened_final_work_set_whose_budget_is_no_object_saves_without_a_panic() {
    let (host, options) = host();
    let (mut parts, receipts) = final_set(&host);
    let mut header = parts.header();
    let at = header["sets"]
        .as_array()
        .unwrap()
        .iter()
        .position(|set| set["kind"] == "final")
        .unwrap();
    header["sets"][at]["producer"]["budget"] = json!(5);
    parts.set_header(&header);
    let receipt = parts.write(&receipts);
    let session = second(&host, &options);
    let opened = session.ok("triager_open", json!({"v": 1, "receipt": receipt}));
    let saved = session.ok("triager_save", json!({"v": 1, "handle": opened["set"]}));
    assert_eq!(saved["kind"], "final");
    let again =
        second(&host, &options).ok("triager_open", json!({"v": 1, "receipt": saved["receipt"]}));
    assert_eq!(again["counts"], opened["counts"]);
}
