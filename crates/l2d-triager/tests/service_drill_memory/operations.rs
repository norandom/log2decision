//! One run of every operation of the task under a memory limit, measured.

use super::*;

/// One run of every operation of the task under `usable` bytes; returns the steps
/// with what they gave, `refused` where the budget refused one.
pub(super) fn run(dir: &std::path::Path, usable: u64, measured: bool) -> Vec<(String, String)> {
    let options = HostOptions {
        usable,
        policies: vec!["v1".into()],
        profile: DisclosureProfile::PrivateLocal,
        // A catalogue reserves memory for every pattern it may make before it reads:
        // with the limits of `l2d discover search` 169 MiB, with these a fraction,
        // so that the steps after it run under tight limits too.
        patterns: l2d_triager::service::PatternLimits {
            max_patterns: 8,
            max_text_bytes: 256,
        },
        ..HostOptions::default()
    };
    let _ = std::fs::remove_dir_all(dir.join("work"));
    let before = CURRENT.load(Ordering::Relaxed);
    PEAK.store(before, Ordering::Relaxed);
    let service = start(dir, "drill-memory", &options).unwrap();
    let usage = service.usage();
    let mut outcome: Vec<(String, String)> = Vec::new();
    let mut kept: Vec<String> = Vec::new();
    // What the service holds after every step: what a step keeps, it holds.
    let mut held_after: Vec<u64> = vec![service.held_bytes()];
    let mut call = |step: &str, tool: &str, args: Value, field: &str| -> Option<Value> {
        let reply = service.call(tool, &args);
        let value: Value = serde_json::from_str(&reply.json).unwrap();
        kept.push(reply.json);
        held_after.push(service.held_bytes());
        if refused(&value) {
            let reason: String = value["error"]["message"]
                .as_str()
                .unwrap_or_default()
                .chars()
                .take(200)
                .collect();
            eprintln!("  {step} refused under {} MiB: {reason}", usable / MIB);
            outcome.push((step.into(), "refused".into()));
            return None;
        }
        assert_eq!(value["status"], "ready", "{step}: {value}");
        outcome.push((step.into(), value[field].to_string()));
        Some(value)
    };
    // Every group of steps goes as far as the budget lets it: a refused step ends
    // its group, not the run, so that under a tight limit every operation that still
    // fits is measured.
    if let Some(opened) = call(
        "open",
        "triager_open",
        json!({"v": 1, "source": {"ref": "private"}}),
        "snapshot",
    ) {
        let snapshot = opened["snapshot"].clone();
        let filter = |query: &str| {
            json!({"v": 1, "scope": snapshot,
                   "producer": {"kind": "filter", "syntax": "regex", "query": query}})
        };
        let b = call(
            "b",
            "triager_select",
            filter(r"login failed user=u0[0-4]"),
            "revision",
        );
        let wide = call(
            "wide",
            "triager_select",
            filter(r"login \w+ user=u0[0-9]"),
            "revision",
        );
        call(
            "venn",
            "triager_select",
            json!({"v": 1, "scope": snapshot, "producer": {
                "kind": "recommend", "method": "venn", "policy": "v1",
                "membership": "investigate_or_review"}}),
            "revision",
        );
        if let Some(wide) = &wide {
            let issued = |producer: Value| {
                let mut producer = producer;
                producer["kind"] = json!("recommend");
                producer["method"] = json!("issued_batch");
                json!({"v": 1, "scope": wide["set"], "producer": producer})
            };
            // Three batches with excerpts, each submitted in two halves, every
            // judgment with a reason of the greatest length; then the collection, and
            // a second run that issues record handles only.
            (|| -> Option<()> {
                for index in 0..3 {
                    let batch = call(
                        &format!("issue-{index}"),
                        "triager_select",
                        issued(json!({"action": "issue", "limit": JUDGED,
                                      "projection": ["excerpt"]})),
                        "batch",
                    )?;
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
                    for (half, items) in items.chunks(items.len().div_ceil(2)).enumerate() {
                        call(
                            &format!("submit-{index}-{half}"),
                            "triager_select",
                            issued(json!({"action": "submit", "batch": batch["batch"],
                                          "expected_revision": half + 1,
                                          "model": "dev/model@1", "prompt_revision": "p1",
                                          "items": items})),
                            "revision",
                        )?;
                    }
                }
                call(
                    "collect",
                    "triager_select",
                    issued(json!({"action": "collect"})),
                    "revision",
                )?;
                for index in 0..ID_BATCHES {
                    call(
                        &format!("ids-{index}"),
                        "triager_select",
                        issued(json!({"action": "issue", "run": "ids", "limit": 40})),
                        "batch",
                    )?;
                }
                Some(())
            })();
        }
        let refine = |target: &str, handle: &Value, action: Value| json!({"v": 1, target: handle, "action": action});
        let p = b.as_ref().and_then(|b| {
            call(
                "patterns",
                "triager_refine",
                refine("set", &b["set"], json!({"kind": "patterns"})),
                "revision",
            )
        });
        let pw = wide.as_ref().and_then(|wide| {
            call(
                "patterns-wide",
                "triager_refine",
                refine("set", &wide["set"], json!({"kind": "patterns"})),
                "revision",
            )
        });
        if let (Some(b), Some(p)) = (&b, &p) {
            let first = p["patterns"][0]["pattern"].clone();
            call(
                "list",
                "triager_refine",
                refine(
                    "refinement",
                    &p["refinement"],
                    json!({"kind": "list", "limit": 100, "projection": ["template"]}),
                ),
                "revision",
            );
            // Four more revisions, each split from the one before, then a merge of
            // the last two halves; a refused one ends the chain.
            let mut last = p.clone();
            (|| -> Option<()> {
                for (index, regex) in ["attempt=0", "attempt=1", "attempt=2", "attempt=3"]
                    .iter()
                    .enumerate()
                {
                    last = call(
                        &format!("split-{index}"),
                        "triager_refine",
                        refine(
                            "refinement",
                            &last["refinement"],
                            json!({"kind": "split", "pattern": first, "regex": regex}),
                        ),
                        "revision",
                    )?;
                }
                call(
                    "merge",
                    "triager_refine",
                    refine(
                        "refinement",
                        &last["refinement"],
                        json!({"kind": "merge",
                                  "patterns": [first, last["changed"]["new_pattern"]]}),
                    ),
                    "revision",
                )?;
                Some(())
            })();
            call(
                "preview",
                "triager_refine",
                refine(
                    "refinement",
                    &p["refinement"],
                    json!({"kind": "preview", "pattern": first, "regex": "attempt=[0-4]"}),
                ),
                "preview",
            );
            call(
                "pattern-set",
                "triager_select",
                json!({"v": 1, "scope": snapshot, "producer": {
                    "kind": "filter", "syntax": "pattern", "refinement": p["refinement"],
                    "pattern": first}}),
                "revision",
            );
            let members = call(
                "records",
                "triager_inspect",
                json!({"v": 1, "handle": b["set"], "view": "records", "limit": 1}),
                "rows",
            );
            if let (Some(members), Some(pw)) = (members, &pw) {
                call(
                    "neighbours",
                    "triager_refine",
                    refine(
                        "refinement",
                        &p["refinement"],
                        json!({"kind": "neighbours", "exemplar": members["rows"][0]["id"],
                                  "method": "character_trigram", "within": "all",
                                  "top_k": 200, "radius": 0.8, "target": pw["refinement"]}),
                    ),
                    "revision",
                );
            }
        }
    }
    // Every step that keeps something holds at least what it visibly keeps: a batch
    // the positions it issued, a submission the reasons it took, a refinement and a
    // set their result twice (once for the job table). A step that charged nothing
    // fails here, whatever the others over-estimate.
    for (index, ((step, result), reply)) in outcome.iter().zip(&kept).enumerate() {
        if result == "refused" {
            continue;
        }
        let grown = held_after[index + 1].saturating_sub(held_after[index]);
        let value: Value = serde_json::from_str(reply).unwrap();
        let least = if step.starts_with("issue-") || step.starts_with("ids-") {
            8 * value["records"].as_array().unwrap().len() as u64 + 64
        } else if step.starts_with("submit-") {
            200 * value["accepted"]["items"].as_u64().unwrap() + 2 * reply.len() as u64
        } else if ["list", "preview", "records", "open", "collect"].contains(&step.as_str()) {
            0
        } else {
            2 * reply.len() as u64
        };
        assert!(
            grown >= least,
            "{step}: the service holds {grown} bytes more after it, and it keeps at least {least}"
        );
    }
    let replies: usize = kept.iter().map(String::capacity).sum();
    let retained = CURRENT
        .load(Ordering::Relaxed)
        .saturating_sub(before + replies) as u64;
    let held = service.held_bytes();
    let growth = PEAK.load(Ordering::Relaxed).saturating_sub(before) as u64;
    let admitted = usage.report().counted_peak_bytes.saturating_sub(BASELINE);
    let artifacts = held - ADAPTER_FIXED_BYTES;
    // The result of a job that made no artifact is kept once, in the job table, which
    // is part of the adapter's share: a batch, a page of patterns, a preview.
    let unowned: u64 = outcome
        .iter()
        .zip(&kept)
        .filter(|((step, _), _)| {
            step.starts_with("issue-")
                || step.starts_with("ids-")
                || step == "list"
                || step == "preview"
        })
        .map(|(_, reply)| reply.len() as u64)
        .sum();
    eprintln!(
        "drill usable {:>4} MiB: heap {:>6.2} MiB = {:.2} x admitted ({:>6.2} MiB); retained {} of {} bytes held, {} beyond the artifacts; {}",
        usable / MIB,
        growth as f64 / MIB as f64,
        growth as f64 / admitted.max(1) as f64,
        admitted as f64 / MIB as f64,
        retained,
        artifacts,
        retained as i64 - artifacts as i64 - unowned as i64,
        outcome
            .iter()
            .map(|(step, result)| format!(
                "{step}={}",
                if result == "refused" { "refused" } else { "ok" }
            ))
            .collect::<Vec<_>>()
            .join(" ")
    );
    if !measured {
        return outcome;
    }
    assert!(
        growth <= usable,
        "the heap grew by {growth} bytes under a limit that leaves {usable} bytes"
    );
    assert!(
        growth <= admitted,
        "the heap grew by {growth} bytes, and the budget admitted a peak of {admitted} bytes"
    );
    assert!(
        retained <= artifacts + unowned + JOB_RECORD_BYTES * outcome.len() as u64,
        "the live service keeps {retained} bytes; its artifacts hold {artifacts} and the job table {unowned} of results"
    );
    drop(service);
    drop(kept);
    assert!(
        std::fs::read_dir(dir.join("work")).map_or(true, |mut left| left.next().is_none()),
        "the work directory is emptied with the service"
    );
    outcome
}
