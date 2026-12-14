//! On-request NPU hardware gate for the tracked spike model.
//! Checks placement and execution, then measures throughput.

use super::*;

#[test]
#[ignore = "hardware gate: needs the AMD runtime files and the NPU; run on request"]
fn the_spike_model_runs_on_the_npu_through_ort() {
    // --- Preconditions: where the hardware proof cannot run, fail (or skip on request). ---
    // The directory is the one the tool reads: `L2D_RUNTIME_DIR`, or `runtime/ryzenai/`.
    let runtime_dir = ProjectPaths::new(workspace_root())
        .runtime_files_dir(l2d_core::paths::runtime_dir_from_environment().as_deref());
    // The file check of task 2.3 comes first, before anything is loaded: with
    // `dyn_dispatch_core.dll` missing the process would die while the provider is
    // registered, without an error. The full check is used (every file is hashed), so the
    // proof is about the files of the manifest and no others.
    let started = Instant::now();
    let files = match RuntimeFiles::check(&runtime_dir, CheckDepth::Full) {
        Ok(files) => files,
        // The gate cannot run here: a failure, or a skip on request.
        Err(error @ L2dError::Missing { .. }) => return skip(&error.to_string()),
        // Files that are not the release's are a failure whatever was asked for.
        Err(error) => panic!("the runtime file check failed: {error}"),
    };
    println!(
        "npu_gate: runtime files of AMD Ryzen AI {} (ONNX Runtime {}), source `{}`, in {}: {} \
         hashed in {:.2} s; record: {}",
        files.release,
        files.onnxruntime,
        files.source,
        files.dir.display(),
        files.hashed.len(),
        started.elapsed().as_secs_f64(),
        [files.record.describe(), files.refresh.describe()]
            .join(" ")
            .trim_end()
    );
    // The library is the one the check names: the first file of the manifest.
    let dll = files.onnxruntime_dll();
    let dll = dll
        .canonicalize()
        .unwrap_or_else(|error| panic!("resolving {}: {error}", dll.display()));
    // `canonicalize` gives a `\\?\` path. The plain drive path is used from here on: it is
    // what the spike passed, and the `\\?\` form was not tried with the provider.
    let dll = PathBuf::from(
        dll.to_string_lossy()
            .trim_start_matches(r"\\?\")
            .to_string(),
    );
    let runtime_dir = dll
        .parent()
        .expect("the library lies in the runtime directory")
        .to_path_buf();
    let npu = NpuStatus::query().unwrap_or_else(|error| panic!("{error}"));
    for line in npu.log_lines() {
        println!("npu_gate: {line}");
    }
    let NpuStatus::Present { taken: device, .. } = &npu else {
        return skip("no AMD NPU device on this host (see the device lines above)");
    };
    assert!(
        npu.driver_version().is_some(),
        "the driver version of the NPU is not known"
    );

    let (pythons, aliases) = python_on_path();
    println!(
        "npu_gate: Python interpreters on PATH: {} {:?}; app execution aliases (stubs): {:?}",
        pythons.len(),
        pythons,
        aliases
    );
    assert!(
        pythons.is_empty() || skip_allowed(),
        "PATH has a Python interpreter, so this run does not show that none is needed: \
         {pythons:?} (run with a PATH without it, or set {ALLOW_SKIP_VARIABLE}=1 to go on)"
    );

    // --- The fixture is the spike's model, byte for byte. ---
    let model = Path::new(env!("CARGO_MANIFEST_DIR")).join(FIXTURE);
    let bytes = std::fs::read(&model)
        .unwrap_or_else(|error| panic!("reading {}: {error}", model.display()));
    let digest: String = Sha256::digest(&bytes)
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect();
    println!(
        "npu_gate: model {} ({} bytes, sha256 {digest})",
        FIXTURE,
        bytes.len()
    );
    assert_eq!(bytes.len() as u64, FIXTURE_BYTES, "fixture size");
    assert_eq!(digest, FIXTURE_SHA256, "fixture hash");

    // --- Provider cache and placement report. ---
    let cache_dir = std::env::var_os("L2D_GATE_CACHE_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| runtime_dir.join("..").join("cache"));
    std::fs::create_dir_all(&cache_dir)
        .unwrap_or_else(|error| panic!("creating {}: {error}", cache_dir.display()));
    let cache_dir = PathBuf::from(
        cache_dir
            .canonicalize()
            .unwrap_or_else(|error| panic!("resolving {}: {error}", cache_dir.display()))
            .to_string_lossy()
            .trim_start_matches(r"\\?\")
            .to_string(),
    );
    // The release is part of the key: a model compiled by one release of the runtime is
    // not offered to another.
    let cache_key = format!("gate-2.2-{}-{}", files.release, &digest[..12]);
    let model_cache = cache_dir.join(&cache_key);
    let report_path = model_cache.join(REPORT_FILE);
    // The provider writes its report only when it compiles, not when it loads a compiled
    // model from the cache. The gate's own cache entry is therefore removed first, so that
    // the model is compiled, and the report written, by this run.
    if model_cache.is_dir() {
        std::fs::remove_dir_all(&model_cache)
            .unwrap_or_else(|error| panic!("removing {}: {error}", model_cache.display()));
    }
    println!(
        "npu_gate: provider cache {} (emptied: the model is compiled now)",
        model_cache.display()
    );
    // SAFETY: changing the environment is unsound only while another thread reads or
    // writes it. The variable is set before the runtime is loaded and before this test
    // starts any thread of its own. Under `--include-ignored` the test harness may run the
    // other test of this binary, the parser test, on another thread at the same moment;
    // that is harmless because that test and everything it calls (`serde_json` on string
    // literals, assertions) never touch the environment, and the harness itself reads its
    // variables before it starts the tests. A test added to this file that reads or sets
    // an environment variable would break this.
    unsafe { std::env::set_var(REPORT_VARIABLE, REPORT_FILE) };

    // --- Load ONNX Runtime from the runtime directory and open the model on the NPU. ---
    let started = Instant::now();
    let environment = ort::init_from(&dll)
        .unwrap_or_else(|error| panic!("loading {} failed: {error}", dll.display()))
        .with_name("l2d-gate-2.2")
        .build()
        .unwrap_or_else(|error| panic!("creating the runtime environment failed: {error}"));
    println!(
        "npu_gate: loaded {} through ort at API level {}",
        dll.display(),
        ort::MINOR_VERSION
    );
    println!("npu_gate: runtime build: {}", ort::info());

    let open_on_npu = |profile: Option<&Path>| {
        let provider = Vitis::default()
            .with_cache_dir(cache_dir.display())
            .with_cache_key(&cache_key)
            .with_cache_in_memory(false)
            .build()
            .error_on_failure();
        let mut builder = Session::builder(&environment)
            .unwrap_or_else(|error| panic!("creating the session builder failed: {error}"));
        if let Some(prefix) = profile {
            builder = builder
                .with_profiling(prefix)
                .unwrap_or_else(|error| panic!("enabling profiling failed: {error}"));
        }
        builder
            .with_execution_providers([provider])
            .unwrap_or_else(|error| {
                panic!("registering the Vitis AI execution provider failed: {error}")
            })
            .commit_from_file(&model)
            .unwrap_or_else(|error| {
                panic!("opening the model on the Vitis AI provider failed: {error}")
            })
    };
    let mut session = open_on_npu(None);
    println!(
        "npu_gate: session ready after {:.2} s (runtime load, provider registration, \
         compilation)",
        started.elapsed().as_secs_f64()
    );

    // --- The model's interface, as the runtime reports it. ---
    assert_eq!(session.inputs().len(), 1, "the spike model has one input");
    let input = &session.inputs()[0];
    let input_name = input.name().to_string();
    let shape: Vec<i64> = input
        .dtype()
        .tensor_shape()
        .unwrap_or_else(|| panic!("input {input_name} is not a tensor"))
        .iter()
        .copied()
        .collect();
    println!(
        "npu_gate: input {input_name} {:?} shape {shape:?}; output {} {:?}",
        input.dtype().tensor_type(),
        session.outputs()[0].name(),
        session.outputs()[0].dtype()
    );
    assert_eq!(
        shape[0], BATCH as i64,
        "the fixture has a fixed batch of 32"
    );
    assert!(shape.iter().all(|dim| *dim > 0), "fixed shape expected");
    let elements: usize = shape.iter().map(|dim| *dim as usize).product();

    // --- Inference on a batch of 32. ---
    let mut data = vec![0f32; elements];
    fill(&mut data, 1);
    let first_started = Instant::now();
    let first = infer(&mut session, &input_name, &shape, &data);
    let first_run = first_started.elapsed();
    println!(
        "npu_gate: first inference of a batch of {BATCH}: {:.1} ms; time from start to first \
         result: {:.2} s",
        first_run.as_secs_f64() * 1e3,
        started.elapsed().as_secs_f64()
    );
    assert_eq!(first.len() % BATCH, 0, "output is not a batch of 32");
    let width = first.len() / BATCH;
    assert!(width > 0 && first.iter().all(|value| value.is_finite()));
    assert!(
        first.iter().any(|value| *value != 0.0),
        "the output is all zeros"
    );
    assert!(
        (1..BATCH).any(|row| first[row * width..(row + 1) * width] != first[..width]),
        "all 32 rows are equal although the 32 inputs differ"
    );
    let again = infer(&mut session, &input_name, &shape, &data);
    let repeat_cosine = (0..BATCH)
        .map(|row| {
            cosine(
                &first[row * width..(row + 1) * width],
                &again[row * width..(row + 1) * width],
            )
        })
        .fold(f64::INFINITY, f64::min);
    println!(
        "npu_gate: output {BATCH} x {width}; same input again: bit-identical {}, lowest cosine \
         {repeat_cosine:.6}",
        first == again
    );
    dump_output("npu", &first);

    for _ in 0..WARM_UP_BATCHES {
        infer(&mut session, &input_name, &shape, &data);
    }
    let timed = Instant::now();
    for _ in 0..TIMED_BATCHES {
        infer(&mut session, &input_name, &shape, &data);
    }
    let elapsed = timed.elapsed().as_secs_f64();
    println!(
        "npu_gate: {TIMED_BATCHES} batches of {BATCH} in {elapsed:.3} s: {:.2} ms per batch, \
         {:.0} logs/s",
        elapsed * 1e3 / TIMED_BATCHES as f64,
        (TIMED_BATCHES * BATCH) as f64 / elapsed
    );

    // --- Placement, from the report the provider wrote for this session. ---
    let mut files: Vec<String> = std::fs::read_dir(&model_cache)
        .map(|entries| {
            entries
                .flatten()
                .map(|entry| {
                    format!(
                        "{} ({} bytes)",
                        entry.file_name().to_string_lossy(),
                        entry.metadata().map(|meta| meta.len()).unwrap_or(0)
                    )
                })
                .collect()
        })
        .unwrap_or_default();
    files.sort();
    println!("npu_gate: provider cache holds: {}", files.join(", "));
    let report = std::fs::read_to_string(&report_path).unwrap_or_else(|error| {
        panic!(
            "the provider wrote no placement report at {}: {error}",
            report_path.display()
        )
    });
    let placement = placement_from_report(&report)
        .unwrap_or_else(|error| panic!("{}: {error}", report_path.display()));
    println!(
        "npu_gate: placement from {}: NPU nodes {}, CPU nodes {}, all nodes {}",
        report_path.display(),
        placement.npu_nodes,
        placement.cpu_nodes,
        placement.all_nodes
    );

    // --- A second session finds the compiled model in the cache. ---
    let written = |path: &Path| {
        std::fs::metadata(path)
            .and_then(|meta| meta.modified())
            .ok()
    };
    let report_written = written(&report_path);
    drop(session);
    let reopened = Instant::now();
    // This session is profiled by ONNX Runtime: the profile names, for every node that
    // was executed, the provider that executed it. That is run-time evidence, where the
    // report above is the compiler's plan.
    let profile_prefix = cache_dir.join(format!("{cache_key}-profile"));
    let mut session = open_on_npu(Some(&profile_prefix));
    let reopen = reopened.elapsed();
    let from_cache = infer(&mut session, &input_name, &shape, &data);
    println!(
        "npu_gate: second session, compiled model from the cache: ready after {:.2} s; output \
         bit-identical to the first session: {}; report rewritten: {}",
        reopen.as_secs_f64(),
        from_cache == first,
        written(&report_path) != report_written
    );
    let profile_path = session
        .end_profiling()
        .unwrap_or_else(|error| panic!("ending the profile failed: {error}"));
    drop(session);
    let profile = std::fs::read_to_string(&profile_path)
        .unwrap_or_else(|error| panic!("reading the profile {profile_path}: {error}"));
    let executed = executed_by_provider(&profile)
        .unwrap_or_else(|error| panic!("the profile {profile_path}: {error}"));
    println!("npu_gate: executed nodes by provider, from ONNX Runtime's profile: {executed:?}");
    std::fs::remove_file(&profile_path)
        .unwrap_or_else(|error| panic!("removing {profile_path}: {error}"));

    // No session is opened on the CPU provider, here or anywhere in the workspace (owner,
    // 2026-11-13: the encoder is NPU only). Until task 2.7 this test ran the same model on
    // the CPU provider and compared the two outputs; that comparison is gone, and what
    // says where the model ran is the provider's report and ONNX Runtime's profile.

    // --- The gate. ---
    assert!(
        placement.npu_nodes > 0,
        "GATE FAILED: the provider placed 0 nodes on the NPU ({placement:?})"
    );
    let on_vitis = executed.get(VITIS_PROVIDER).copied().unwrap_or(0);
    assert!(
        on_vitis > 0,
        "ONNX Runtime's profile attributes no executed node to {VITIS_PROVIDER}: {executed:?}"
    );
    println!(
        "npu_gate: PASSED: {} nodes on the NPU, {} on the CPU, {on_vitis} executed nodes \
         attributed to {VITIS_PROVIDER}, driver {}",
        placement.npu_nodes, placement.cpu_nodes, device.driver_version
    );
}
