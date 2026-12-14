//! On-request cold and warm start-up of an encoder session.
//! Reports timings and process measurements.

use super::*;

#[test]
#[ignore = "hardware measurement: needs the AMD runtime files, the NPU and the trained model; run on request"]
fn start_up_cold_and_warm() {
    let process_started = Instant::now();
    let Some(paths) = session_project(TAG) else {
        return;
    };
    let Some(package) = published(&paths) else {
        return;
    };
    let texts: Vec<String> = csic_logs()
        .into_iter()
        .take(64)
        .map(|log| log.text)
        .collect();
    let refs: Vec<&str> = texts.iter().map(String::as_str).collect();
    let key = provider_model(&package, &RuntimeManifest::expected().release)
        .unwrap_or_else(|error| panic!("{error}"))
        .cache_key;
    let folder = paths.runtime_cache_dir().join(&key);
    // `L2D_NPU_WARM_ONLY`: keep the cache, to time a warm start in a fresh process.
    let warm_only = std::env::var_os("L2D_NPU_WARM_ONLY").is_some();
    if !warm_only && folder.is_dir() {
        std::fs::remove_dir_all(&folder)
            .unwrap_or_else(|error| panic!("removing {}: {error}", folder.display()));
    }
    println!(
        "{TAG}: before the first open (CSIC read, package verified): {:.2} s since the start of \
         the test; cache folder {} {}",
        process_started.elapsed().as_secs_f64(),
        folder.display(),
        if folder.is_dir() {
            "exists"
        } else {
            "is absent"
        }
    );

    let started = Instant::now();
    let mut first = open(&package, &paths);
    let ready = started.elapsed().as_secs_f64();
    let right: Vec<Vec<u32>> = first
        .encode(&refs)
        .unwrap()
        .iter()
        .map(|entry| bits(&entry.vector))
        .collect();
    println!(
        "{TAG}: {} start in a fresh process: ready after {ready:.2} s (open {:.2} s: runtime \
         load {:.2} s, session {:.2} s), first 64 vectors after {:.2} s; compiled now: {}",
        if warm_only { "warm" } else { "cold" },
        first.info().open_seconds,
        first.info().load_seconds,
        first.info().session_seconds,
        started.elapsed().as_secs_f64(),
        first.info().compiled
    );
    assert_eq!(
        first.info().compiled,
        !warm_only,
        "cold compiles, warm does not"
    );
    assert!(
        ready < 30.0,
        "requirement 4.7: ready within 30 s, took {ready:.2} s"
    );
    drop(first);

    for attempt in 1..=3 {
        let started = Instant::now();
        let mut warm = open(&package, &paths);
        let ready = started.elapsed().as_secs_f64();
        let vectors: Vec<Vec<u32>> = warm
            .encode(&refs)
            .unwrap()
            .iter()
            .map(|entry| bits(&entry.vector))
            .collect();
        println!(
            "{TAG}: warm start {attempt} in the same process: ready after {ready:.2} s, first 64 \
             vectors after {:.2} s; compiled now: {}; vectors bit-identical to the first start: {}",
            started.elapsed().as_secs_f64(),
            warm.info().compiled,
            vectors == right
        );
        assert!(!warm.info().compiled, "a warm start must not compile");
        assert_eq!(warm.info().load_seconds, 0.0, "the runtime is loaded once");
        assert!(
            vectors == right,
            "a warm start must give the first start's vectors"
        );
    }
}
