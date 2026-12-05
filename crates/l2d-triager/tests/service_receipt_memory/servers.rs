//! The first and the second server under a memory limit, and the test that measures
//! both.

use super::*;

/// The first server: the reduction, an allocation and both saves. Returns the steps
/// and the receipt of the candidate.
fn first(dir: &Path, usable: u64, measured: bool) -> (Vec<(String, String)>, Option<String>) {
    let options = options(dir, usable);
    let _ = std::fs::remove_dir_all(dir.join("work"));
    let before = CURRENT.load(Ordering::Relaxed);
    PEAK.store(before, Ordering::Relaxed);
    let service = support::start(dir, "receipt-memory", &options).unwrap();
    let mut receipt = None;
    let outcome = measure(
        service,
        usable,
        measured,
        before,
        &mut |call| {
            let Some(opened) = call(
                "open",
                "triager_open",
                json!({"v": 1, "source": {"ref": "private"}}),
                "snapshot",
            ) else {
                return;
            };
            let snapshot = opened["snapshot"].clone();
            let select = |producer: Value| json!({"v": 1, "scope": snapshot, "producer": producer});
            let a = call(
                "a",
                "triager_select",
                select(json!({"kind": "score", "model": "sum", "top_k": 75_000,
                              "ties": "record_id_ascending"})),
                "revision",
            );
            let b = call(
                "b",
                "triager_select",
                select(json!({"kind": "filter", "syntax": "regex", "query": "user=u0[0-4]"})),
                "revision",
            );
            let c = call(
                "c",
                "triager_select",
                select(json!({"kind": "membership", "ref": "c"})),
                "revision",
            );
            let (Some(a), Some(b), Some(c)) = (a, b, c) else {
                return;
            };
            let Some(d) = call(
                "d",
                "triager_compose",
                json!({"v": 1, "mode": "view", "snapshot": snapshot,
                       "sets": {"a": a["set"], "b": b["set"]}, "expr": {"difference": ["a", "b"]}}),
                "revision",
            ) else {
                return;
            };
            let f = call(
                "f",
                "triager_compose",
                json!({"v": 1, "mode": "allocate", "snapshot": snapshot,
                       "sets": {"d": d["view"], "c": c["set"]},
                       "expr": {"intersection": ["d", "c"]}, "budget": budget()}),
                "revision",
            );
            // A model client judges a whole run over D: 64 batches of 100 records, each
            // judgment with a reason of the greatest length. The receipt keeps them all.
            let issued = |producer: Value| {
                let mut producer = producer;
                producer["kind"] = json!("recommend");
                producer["method"] = json!("issued_batch");
                json!({"v": 1, "scope": d["view"], "producer": producer})
            };
            let mut judged = None;
            for index in 0..64 {
                let Some(batch) = call(
                    &format!("issue-{index}"),
                    "triager_select",
                    issued(json!({"action": "issue", "limit": 100})),
                    "batch",
                ) else {
                    break;
                };
                let items: Vec<Value> = batch["records"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .enumerate()
                    .map(|(at, record)| {
                        json!({"id": record["id"],
                               "outcome": (["recommend", "pass", "abstain"][at % 3]),
                               "reason": "r".repeat(200)})
                    })
                    .collect();
                judged = call(
                    &format!("submit-{index}"),
                    "triager_select",
                    issued(json!({"action": "submit", "batch": batch["batch"],
                                  "expected_revision": 1, "model": "dev/model@1",
                                  "prompt_revision": "p1", "items": items})),
                    "revision",
                );
            }
            let mut beside = json!({"c": c["set"]});
            if let Some(judged) = &judged {
                beside["j"] = judged["set"].clone();
            }
            if let Some(saved) = call(
                "save-d",
                "triager_save",
                json!({"v": 1, "handle": d["view"], "sets": beside}),
                "receipt",
            ) {
                receipt = saved["receipt"].as_str().map(str::to_string);
            }
            if let Some(f) = f {
                call(
                    "save-f",
                    "triager_save",
                    json!({"v": 1, "handle": f["set"]}),
                    "receipt",
                );
            }
        },
        dir,
    );
    (outcome, receipt)
}

/// The second server: the candidate reopened, a sibling, an allocation, a save.
fn second(dir: &Path, receipt: &str, usable: u64, measured: bool) -> Vec<(String, String)> {
    let options = options(dir, usable);
    let work = dir.join("work-2");
    let _ = std::fs::remove_dir_all(&work);
    let before = CURRENT.load(Ordering::Relaxed);
    PEAK.store(before, Ordering::Relaxed);
    let mut config = support::config(dir, "receipt-memory", &options);
    config.work_root = work;
    let service = Service::start(
        config,
        support::budget(&options),
        Box::new(support::TestScorers {
            delay: std::time::Duration::ZERO,
        }),
    )
    .unwrap();
    measure(
        service,
        usable,
        measured,
        before,
        &mut |call| {
            let Some(opened) = call(
                "reopen",
                "triager_open",
                json!({"v": 1, "receipt": receipt}),
                "revision",
            ) else {
                return;
            };
            let handle = |kind: &str, producer: &str| -> Value {
                opened["sets"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .find(|set| set["kind"] == kind && set["producer"] == producer)
                    .map(|set| set["handle"].clone())
                    .unwrap()
            };
            let (d, c) = (
                handle("view", "expression"),
                handle("selection", "membership"),
            );
            let snapshot = opened["snapshot"].clone();
            call(
                "sibling",
                "triager_compose",
                json!({"v": 1, "mode": "view", "snapshot": snapshot, "scope": d,
                       "sets": {"d": d, "c": c},
                       "expr": {"intersection": ["d", {"state": {"set": "c", "is": "not_evaluated"}}]}}),
                "revision",
            );
            if let Some(f) = call(
                "f",
                "triager_compose",
                json!({"v": 1, "mode": "allocate", "snapshot": snapshot,
                       "sets": {"d": d, "c": c},
                       "expr": {"intersection": ["d", "c"]}, "budget": budget()}),
                "selected",
            ) {
                call(
                    "save-f",
                    "triager_save",
                    json!({"v": 1, "handle": f["set"]}),
                    "content_sha256",
                );
            }
        },
        dir,
    )
}

#[test]
fn allocation_receipts_and_reopening_stay_within_the_limit_and_hold_what_they_keep() {
    let _one = ONE_AT_A_TIME.lock().unwrap();
    let dir = tempfile::tempdir().unwrap();
    let entries = entries();
    write_archive(&dir.path().join("private.zip"), &entries);
    write_archive(&dir.path().join("public.zip"), &entries);
    // What the process allocates once and keeps belongs to its own share.
    let (warm, receipt) = first(dir.path(), 512 * MIB, false);
    assert!(
        warm.iter().all(|(_, result)| result != "refused"),
        "{warm:?}"
    );
    let receipt = receipt.unwrap();
    let _ = second(dir.path(), &receipt, 512 * MIB, false);

    let (complete, again) = first(dir.path(), 512 * MIB, true);
    assert_eq!(
        complete, warm,
        "the same run gives the same handles and revisions"
    );
    assert_eq!(again.as_deref(), Some(receipt.as_str()));
    let reopened = second(dir.path(), &receipt, 512 * MIB, true);
    assert!(
        reopened.iter().all(|(_, result)| result != "refused"),
        "{reopened:?}"
    );
    // Under tighter limits a step of the second server completes with the same result
    // or is refused with the figures; in both cases the heap stayed within what was
    // admitted.
    let mut refusals = 0;
    for usable in [64 * MIB, 24 * MIB, 12 * MIB, 8 * MIB, 6 * MIB] {
        for (step, result) in second(dir.path(), &receipt, usable, true) {
            if result == "refused" {
                refusals += 1;
            } else {
                let full = reopened.iter().find(|(known, _)| *known == step).unwrap();
                assert_eq!(result, full.1, "{step} under {} MiB", usable / MIB);
            }
        }
    }
    assert!(refusals > 0, "no limit of the ladder refused a step");
}
