//! A full job table and the densest requests stay within the adapter's share.

use super::*;

/// A tool call of exactly [`MAX_REQUEST_BYTES`] whose arguments hold `filler` and a
/// string that fills the rest of the line: as a JSON-RPC message and as a recipe line.
fn filled(snapshot: &str, id: usize, filler: &str) -> (String, String) {
    let arguments = |pad: usize| {
        format!(
            r#"{{"v":1,"handle":"{snapshot}","view":"overview","x":{filler},"pad":"{}"}}"#,
            "p".repeat(pad)
        )
    };
    let message = |pad: usize| {
        format!(
            r#"{{"jsonrpc":"2.0","id":{id},"method":"tools/call","params":{{"name":"triager_inspect","arguments":{}}}}}"#,
            arguments(pad)
        )
    };
    let recipe = |pad: usize| format!(r#"{{"tool":"triager_inspect","args":{}}}"#, arguments(pad));
    let (message, recipe) = (
        message(MAX_REQUEST_BYTES - message(0).len()),
        recipe(MAX_REQUEST_BYTES - recipe(0).len()),
    );
    assert_eq!(message.len(), MAX_REQUEST_BYTES);
    assert_eq!(recipe.len(), MAX_REQUEST_BYTES);
    (message, recipe)
}

/// The shapes that take the most memory per value once parsed, each with about 900
/// values: below [`MAX_REQUEST_VALUES`] with the call around them.
fn dense_fillers() -> Vec<(&'static str, String)> {
    let list = |item: &str, count: usize| format!("[{}]", vec![item; count].join(","));
    let chain = |open: &str, close: &str, depth: usize| {
        format!("{}0{}", open.repeat(depth), close.repeat(depth))
    };
    vec![
        ("empty arrays", list("[]", 450)),
        ("arrays of one", list("[0]", 450)),
        ("objects of one", list(r#"{"a":0}"#, 450)),
        ("empty objects", list("{}", 450)),
        ("array chains", list(&chain("[", "]", 100), 9)),
        ("object chains", list(&chain(r#"{"a":"#, "}", 100), 9)),
        ("numbers", list("0", 900)),
        ("one string", "0".to_string()),
    ]
}

/// The adapter's share with everything it is said to cover at once: a full job table
/// (ended jobs with large results and idempotency keys, one job waiting for the host
/// and eight queued behind it with the largest arguments), the densest admitted
/// request through both adapters, the largest page and the largest job status.
#[test]
fn a_full_job_table_and_the_densest_requests_stay_within_the_adapters_share() {
    let _one = ONE_AT_A_TIME.lock().unwrap();
    warm_up();
    let dir = tempfile::tempdir().unwrap();
    let entries = support::auth_entries();
    write_archive(&dir.path().join("private.zip"), &entries);
    write_archive(&dir.path().join("public.zip"), &entries);
    let service = start(
        dir.path(),
        "memory",
        &HostOptions {
            inline_wait: Some(std::time::Duration::ZERO),
            ..HostOptions::default()
        },
    )
    .unwrap();
    let call = |tool: &str, args: Value| -> Value {
        serde_json::from_str(&service.call(tool, &args).json).unwrap()
    };
    // Waits for a job a call started and returns its status.
    let ended = |started: Value| -> Value {
        assert_eq!(started["status"], "running", "{started}");
        loop {
            let status = call(
                "triager_job",
                json!({"v": 1, "job": started["job"], "action": "status"}),
            );
            if !matches!(status["status"].as_str(), Some("waiting" | "running")) {
                return status;
            }
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
    };
    let done = |started: Value| -> Value {
        let status = ended(started);
        assert_eq!(status["status"], "completed", "{status}");
        status["result"].clone()
    };

    // The artifacts the jobs below read: a snapshot, a set and three views whose
    // expressions make the evidence of a record large.
    let opened = done(call(
        "triager_open",
        json!({"v": 1, "source": {"ref": "private"}}),
    ));
    let snapshot = opened["snapshot"].as_str().unwrap().to_string();
    let set = done(call(
        "triager_select",
        json!({"v": 1, "scope": snapshot,
               "producer": {"kind": "filter", "syntax": "literal", "query": "login"}}),
    ));
    let mut sets = serde_json::Map::new();
    for (at, name) in ["a", "b", "c"].iter().enumerate() {
        let view = done(call(
            "triager_compose",
            json!({"v": 1, "mode": "view", "snapshot": snapshot, "sets": {"s": set["set"]},
                   "expr": {"union": vec![json!("s"); 60 - at]}}),
        ));
        sets.insert((*name).to_string(), view["view"].clone());
    }
    let page = call(
        "triager_inspect",
        json!({"v": 1, "handle": set["set"], "view": "records", "limit": 1}),
    );
    let record = page["rows"][0]["id"].clone();

    // What is sent below is built before the measurement, and its output has room.
    let fillers = dense_fillers();
    let mut messages: Vec<u8> = Vec::with_capacity(MIB as usize);
    let mut recipes = Vec::new();
    for (id, (_, filler)) in fillers.iter().enumerate() {
        let (message, recipe) = filled(&snapshot, id + 1, filler);
        messages.extend_from_slice(message.as_bytes());
        messages.push(b'\n');
        recipes.push(recipe.into_bytes());
    }
    // A line of the admitted length with too many values, in the shape that takes
    // the most memory once parsed (review round 1 measured 4.2 MB for it): chains
    // of arrays nested as deep as the parser goes, to the end of the line.
    let chain = format!("{}{}", "[".repeat(119), "]".repeat(119));
    let crowded = format!(
        "[{}]",
        vec![chain.as_str(); (MAX_REQUEST_BYTES - 2) / (chain.len() + 1)].join(",")
    );
    assert!(crowded.len() <= MAX_REQUEST_BYTES && crowded.len() > MAX_REQUEST_BYTES - 256);
    messages.extend_from_slice(crowded.as_bytes());
    messages.push(b'\n');
    let largest_page = json!({"jsonrpc": "2.0", "id": 100, "method": "tools/call", "params": {
        "name": "triager_inspect",
        "arguments": {"v": 1, "handle": snapshot, "view": "records", "limit": 100,
                      "sets": {"s": set["set"]}}}});
    messages.extend_from_slice(format!("{largest_page}\n").as_bytes());
    // The reads that go through the most blocks of committed tables: the regions of
    // three sets, and the evidence of a record with its rank among every score.
    let scored = done(call(
        "triager_select",
        json!({"v": 1, "scope": snapshot, "producer": {
            "kind": "score", "model": "sum", "top_k": 5, "ties": "record_id_ascending"}}),
    ));
    let regions = json!({"jsonrpc": "2.0", "id": 102, "method": "tools/call", "params": {
        "name": "triager_inspect",
        "arguments": {"v": 1, "handle": snapshot, "view": "regions",
                      "sets": {"s": set["set"], "t": scored["set"], "u": sets["a"]}}}});
    let ranked = json!({"jsonrpc": "2.0", "id": 103, "method": "tools/call", "params": {
        "name": "triager_inspect",
        "arguments": {"v": 1, "handle": snapshot, "view": "evidence", "record": record,
                      "sets": {"t": scored["set"]}}}});
    messages.extend_from_slice(format!("{regions}\n{ranked}\n").as_bytes());
    let mut output: Vec<u8> = Vec::with_capacity(MIB as usize);
    let mut recipe_output: Vec<u8> = Vec::with_capacity(MIB as usize);
    let queries: Vec<Value> = (0..10)
        .map(|index| {
            json!({"v": 1, "scope": snapshot, "idempotency_key": format!("queued-{index}"),
                   "producer": {"kind": "filter", "syntax": "literal",
                                "query": format!("{index}{}", "q".repeat(60_000))}})
        })
        .collect();
    let keys: Vec<String> = (0..64).map(|index| format!("{index:0>128}")).collect();
    let held_before = service.held_bytes();

    let before = CURRENT.load(Ordering::Relaxed);
    // Sixty-four ended jobs, each with a key of the longest length and a large result.
    let mut smallest = usize::MAX;
    let mut last_job = Value::Null;
    for key in &keys {
        let started = call(
            "triager_inspect",
            json!({"v": 1, "handle": set["set"], "view": "evidence", "record": record,
                   "sets": sets, "projection": ["id", "locator", "occurrences", "membership",
                                                "explanation", "excerpt"],
                   "idempotency_key": key}),
        );
        last_job = started["job"].clone();
        let result = done(started);
        smallest = smallest.min(result.to_string().len());
    }
    assert!(
        smallest > 8 * 1024,
        "a result of {smallest} bytes is not large"
    );
    // A replay names the kept result.
    let replayed = service.call(
        "triager_inspect",
        &json!({"v": 1, "handle": set["set"], "view": "evidence", "record": record,
                "sets": sets, "projection": ["id", "locator", "occurrences", "membership",
                                             "explanation", "excerpt"],
                "idempotency_key": keys[63]}),
    );
    assert!(replayed.json.len() > 8 * 1024 && !replayed.is_error);

    // The host is held elsewhere: one job waits for it, eight are queued behind it,
    // each with a query of 60,000 bytes, and a ninth is refused.
    let (release, held) = std::sync::mpsc::channel::<()>();
    let (ready, is_ready) = std::sync::mpsc::channel::<()>();
    let holder = std::thread::spawn(move || {
        let guard =
            ResourceGuard::enter("the memory test holds the host", BusyChoice::Wait).unwrap();
        ready.send(()).unwrap();
        held.recv().unwrap();
        drop(guard);
    });
    is_ready.recv().unwrap();
    let first = call("triager_select", queries[0].clone());
    assert_eq!(first["status"], "running", "{first}");
    loop {
        let status = call(
            "triager_job",
            json!({"v": 1, "job": first["job"], "action": "status"}),
        );
        if status["phase"] == "waiting for the host" {
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(1));
    }
    for query in &queries[1..9] {
        let queued = call("triager_select", query.clone());
        assert_eq!(queued["status"], "running", "{queued}");
    }
    let refused = call("triager_select", queries[9].clone());
    assert_eq!(refused["error"]["code"], "too_many_jobs", "{refused}");
    drop(refused);
    drop(first);

    // With the table full: every dense request, the crowded line, the largest page
    // and the largest job status, through the MCP adapter and as recipe lines.
    let status = json!({"jsonrpc": "2.0", "id": 101, "method": "tools/call", "params": {
        "name": "triager_job", "arguments": {"v": 1, "job": last_job, "action": "status"}}});
    messages.extend_from_slice(format!("{status}\n").as_bytes());
    let table = CURRENT.load(Ordering::Relaxed).saturating_sub(before) as u64;
    PEAK.store(CURRENT.load(Ordering::Relaxed), Ordering::Relaxed);
    mcp::serve(&service, &messages[..], &mut output).unwrap();
    let mut recipe_errors = 0;
    for recipe in &recipes {
        if mcp::run_requests(&service, &recipe[..], &mut recipe_output).is_err() {
            recipe_errors += 1;
        }
    }
    let crowded_recipe = mcp::run_requests(&service, crowded.as_bytes(), &mut recipe_output);
    let peak = PEAK.load(Ordering::Relaxed).saturating_sub(before) as u64;
    let retained = CURRENT.load(Ordering::Relaxed).saturating_sub(before) as u64;
    eprintln!(
        "job table full (55 ended, 1 waiting, 8 queued): {:.2} MiB kept; with the densest requests, the largest page and status the heap peaked {:.2} MiB above the start, of the {:.2} MiB kept for the adapter; {:.2} MiB stay",
        table as f64 / MIB as f64,
        peak as f64 / MIB as f64,
        ADAPTER_FIXED_BYTES as f64 / MIB as f64,
        retained as f64 / MIB as f64,
    );
    assert!(
        peak <= ADAPTER_FIXED_BYTES,
        "the adapter's heap peaked {peak} bytes above the start and {ADAPTER_FIXED_BYTES} are kept for it"
    );
    assert!(retained <= ADAPTER_FIXED_BYTES);
    // Nothing of this was an artifact: the budget holds what it held.
    assert_eq!(service.held_bytes(), held_before);

    // Every dense request was parsed and answered by the tool; the crowded line was
    // refused unparsed; the page and the status came whole.
    let replies: Vec<Value> = String::from_utf8(output)
        .unwrap()
        .lines()
        .map(|line| serde_json::from_str(line).unwrap())
        .collect();
    assert_eq!(replies.len(), fillers.len() + 5);
    for (reply, (shape, _)) in replies.iter().zip(&fillers) {
        assert_eq!(
            reply["result"]["structuredContent"]["error"]["code"], "invalid_arguments",
            "{shape}: {reply}"
        );
    }
    let crowded_reply = &replies[fillers.len()];
    assert_eq!(crowded_reply["error"]["code"], -32600);
    assert!(
        crowded_reply["error"]["message"]
            .as_str()
            .unwrap()
            .contains(&MAX_REQUEST_VALUES.to_string())
    );
    assert!(
        !replies[fillers.len() + 1]["result"]["structuredContent"]["rows"]
            .as_array()
            .unwrap()
            .is_empty()
    );
    assert_eq!(
        replies[fillers.len() + 2]["result"]["structuredContent"]["regions"]
            .as_array()
            .unwrap()
            .len(),
        8
    );
    assert!(
        replies[fillers.len() + 3]["result"]["structuredContent"]["explanation"][0]["rank"]
            .is_u64()
    );
    assert_eq!(
        replies[fillers.len() + 4]["result"]["structuredContent"]["status"],
        "completed"
    );
    assert_eq!(
        recipe_errors,
        recipes.len(),
        "`x` is refused on every recipe line"
    );
    assert!(
        crowded_recipe
            .unwrap_err()
            .to_string()
            .contains(&MAX_REQUEST_VALUES.to_string())
    );

    release.send(()).unwrap();
    holder.join().unwrap();
    drop(service);
}
