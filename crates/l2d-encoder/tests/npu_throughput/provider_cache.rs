//! On-request cold and warm start-up and cache-key checks.
//! Changes the model, row count and provider options.

use super::*;

#[test]
#[ignore = "hardware measurement: needs the AMD runtime files, the NPU and the trained model; run on request"]
fn start_up_and_the_provider_cache() {
    let _resources = npu_support::resources::Measurement::start("NPU startup measurement", true)
        .with_process_memory(npu_support::process_memory);
    let process_started = Instant::now();
    let Some(fixture) = fixture() else { return };
    npu_support::resources::reserve(
        4 * 256 * 64 * 256 * 4 + 1024 * fixture.interface.output.shape[1] as u64 * 4,
        "startup images and output copies",
    );
    let texts: Vec<&str> = fixture
        .texts
        .iter()
        .take(ROWS)
        .map(String::as_str)
        .collect();
    println!(
        "{TAG}: runtime library loaded in {:.2} s",
        fixture.rig.load_seconds
    );
    let first_vectors = |encoder: &mut HeightEncoder| {
        let mut vectors = Vec::new();
        encoder.encode(&texts, &mut vectors, &mut Stages::default());
        vectors
    };
    let open = |key: &str, fresh: bool, model: &[u8], rows: usize, provider: &[(&str, &str)]| {
        let started = Instant::now();
        let mut encoder = HeightEncoder::open(
            &fixture.rig,
            model,
            &fixture.codec,
            rows,
            &Open {
                cache_key: key,
                fresh,
                provider,
                ..Open::default()
            },
        )
        .unwrap_or_else(|error| panic!("{key}: {error}"));
        let ready = started.elapsed().as_secs_f64();
        let vectors = first_vectors(&mut encoder);
        (encoder, ready, started.elapsed().as_secs_f64(), vectors)
    };

    // Cold (the provider compiles) and warm (the compiled model comes from the cache).
    let warm_only = std::env::var_os("L2D_NPU_WARM_ONLY").is_some();
    let (cold, ready, first, right) = open("startup", !warm_only, &fixture.model, ROWS, &[]);
    println!(
        "{TAG}: {} start: session ready after {ready:.2} s, first {ROWS} vectors after \
         {first:.2} s; since the start of the test (CSIC read, package verified, runtime \
         loaded): {:.2} s; compiled now: {}",
        if warm_only {
            "warm, fresh process"
        } else {
            "cold"
        },
        process_started.elapsed().as_secs_f64(),
        cold.compiled
    );
    drop(cold);
    for attempt in 1..=3 {
        let (warm, ready, first, vectors) = open("startup", false, &fixture.model, ROWS, &[]);
        println!(
            "{TAG}: warm start {attempt} in the same process: ready after {ready:.2} s, first \
             vectors after {first:.2} s; compiled now: {}; vectors bit-identical to the cold \
             start: {}",
            warm.compiled,
            vectors == right
        );
        assert!(!warm.compiled, "a warm start must not compile");
        assert!(
            vectors == right,
            "a warm start must give the cold start's vectors"
        );
    }

    // What the key must hold: the same key with something else behind it.
    // (a) Another number of rows (another model file of the same encoder).
    let (other, _, _, _) = open("startup-key", true, &fixture.model, ROWS, &[]);
    drop(other);
    let rows = 32usize;
    let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let mut encoder = HeightEncoder::open(
            &fixture.rig,
            &fixture.model,
            &fixture.codec,
            rows,
            &Open {
                cache_key: "startup-key",
                ..Open::default()
            },
        )?;
        let texts = &texts[..rows];
        let mut vectors = Vec::new();
        encoder.encode(texts, &mut vectors, &mut Stages::default());
        Ok::<_, String>((encoder.compiled, vectors == right[..vectors.len()]))
    }));
    println!(
        "{TAG}: key reused for {rows} rows after {ROWS}: {}",
        match outcome {
            Ok(Ok((compiled, equal))) =>
                format!("opened; compiled anew: {compiled}; vectors right: {equal}"),
            Ok(Err(error)) => format!("refused: {}", &error[..error.len().min(200)]),
            Err(_) => "the run failed (panic)".to_string(),
        }
    );
    // (b) Another model of the same shape: the published model's weights changed in one
    // byte of the last stored tensor would be another encoder; here, a fold model when
    // the runs directory is given.
    if let Some(runs) = std::env::var_os("L2D_SCIENCE_RUNS").map(std::path::PathBuf::from) {
        let other_model = read(&runs.join("cv5-f0-s0-strip-bce-norm-unit.int8.onnx"));
        let (other, _, _, own) = open("startup-own", true, &other_model, ROWS, &[]);
        drop(other);
        let (stale, _, _, vectors) = open("startup", false, &other_model, ROWS, &[]);
        println!(
            "{TAG}: key of the published model reused for another model of the same shape: \
             compiled anew: {}; vectors are the other model's own: {}; vectors are the \
             published model's: {}",
            stale.compiled,
            vectors == own,
            vectors == right
        );
    }
    // (c) Another provider option under the same key.
    let (optioned, ready, _, vectors) = open(
        "startup",
        false,
        &fixture.model,
        ROWS,
        &[("opt_level", "3")],
    );
    println!(
        "{TAG}: key reused with the provider option opt_level=3: ready after {ready:.2} s, \
         compiled anew: {}; vectors bit-identical: {}",
        optioned.compiled,
        vectors == right
    );
}
