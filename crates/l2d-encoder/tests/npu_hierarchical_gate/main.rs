//! Hardware part of the gate of task 2.16: does the hierarchical layout (bytes, then
//! patches, then one vector per log line) run on the NPU, with every row right, and how
//! fast?
//!
//! The layout is two fixed-shape 8-bit graphs with plain arithmetic between them, the
//! texts being the rows of one image in both (task 2.12):
//!
//! 1. byte graph: `[1, 64, rows, 1024]` (the byte table's rows of each line) to the byte
//!    features `h` `[1, 96, rows, 1024]` and, for the entropy patcher, the next-byte
//!    logits `y` `[1, 256, rows, 1024]`;
//! 2. here, on the CPU, not as a model run: the entropy of each next-byte prediction,
//!    the patch boundaries, and the mean of the byte features of each patch;
//! 3. line graph: `[1, 96, rows, 128]` (the patch features of each line) to
//!    `[1, 128, rows, 1]`; the vector is L2-normalised here.
//!
//! The graphs, the byte table, the texts and the vectors of the Python 8-bit reference
//! are written by `tools/science/hg_run.py npu-fixture`; this file is a spike's test and
//! not a part of the tool. It follows the evidence rule of the session (task 2.6): a
//! graph counts as running on the NPU only when the provider's placement report and
//! ONNX Runtime's profile of a first run both say so; there is no CPU provider.
//!
//! Task 2.17 adds a second layout, chosen by `"line_output": "positions"` in
//! `layout.json` (`tools/science/hg17_run.py npu-fixture`): the line graph gives one
//! output per patch position, `[1, 128, rows, 128]`, and the vector is the mean over the
//! line's real patches, taken here in float64 in position order; the raw vectors are
//! compared with `reference-raw.f32`, the patch starts of every line are written to
//! `npu-starts.u32`, and the exponentials of the entropy come from `exp-table.f64` when
//! the fixture has it. The placement and profile rules below are those of 2.16,
//! unchanged.
//!
//! Run on request, in release, one test at a time:
//!
//! ```text
//! $env:L2D_RUNTIME_DIR = "D:\Source\log2decision\runtime\ryzenai"
//! $env:L2D_NPU_WORK_DIR = "D:\BuildArtifacts\log2decision\task-2.16\npu-work"
//! $env:L2D_HG_FIXTURE = "D:\BuildArtifacts\log2decision\task-2.16\npu\<variant>"
//! cargo test --release -p l2d-encoder --test npu_hierarchical_gate -- --ignored --nocapture --test-threads=1
//! ```

#![cfg(windows)]

#[path = "../npu_support/mod.rs"]
mod npu_support;

use std::path::{Path, PathBuf};
use std::time::Instant;

use l2d_encoder::encode::{l2_normalize, provider_cache_key};
use l2d_encoder::onnx_edit;
use l2d_encoder::session::{ExecutedNodes, PROVIDER_OPTIONS, PlacementReport};
use npu_support::*;
use ort::ep::{ArbitrarilyConfigurableExecutionProvider, Vitis};
use ort::session::Session;
use ort::value::TensorRef;

mod fixture;
mod graph_checks;
mod hierarchy;
mod stage_outputs;
mod vector_comparison;

use fixture::{fixture, floats};
use hierarchy::refs;

// These module names preserve the original order of the ignored NPU tests.
// `tools/science/transfer218.ps1` invokes `transfer218_export` with `--exact`.
// Keep its name at the binary root.

const TAG: &str = "npu_hierarchical_gate";

/// Scientific one-pass export for frozen fold profiles, not a production adapter.
#[test]
#[ignore = "task 2.18 paired development measurement; explicit fixture required"]
fn transfer218_export() {
    use std::io::Write;
    let _resources =
        npu_support::resources::Measurement::start("2.18 frozen fold NPU export", true)
            .with_process_memory(npu_support::process_memory);
    let directory = PathBuf::from(std::env::var_os("L2D_HG_FIXTURE").expect("L2D_HG_FIXTURE"));
    // Reject unsupported originals before the legacy fixture's historical truncation.
    let raw = std::fs::read_to_string(directory.join("texts.jsonl")).unwrap();
    for line in raw.lines() {
        let text: String = serde_json::from_str(line).unwrap();
        assert!(
            !text.is_empty() && text.len() <= 1024,
            "unsupported original supplied"
        );
    }
    drop(raw);
    let fixture = fixture().expect("required fixture");
    npu_support::resources::reserve(128 * 1024 * 1024, "bounded one-pass export scratch");
    let mut hierarchy = Hierarchy::open(&fixture, false);
    let mut output =
        std::io::BufWriter::new(std::fs::File::create(directory.join("npu-raw.f32")).unwrap());
    let mut seconds = Seconds::default();
    for (chunk_index, chunk) in fixture.texts.chunks(64).enumerate() {
        let (mut vectors, mut patches) = (Vec::new(), Vec::new());
        hierarchy.encode(&refs(chunk), &mut vectors, &mut patches, &mut seconds);
        assert_eq!(vectors.len(), 128 * chunk.len());
        assert!(vectors.iter().all(|v| v.is_finite()));
        if chunk_index == 0 {
            for (index, text) in chunk.iter().enumerate() {
                let (mut alone, mut alone_patches) = (Vec::new(), Vec::new());
                hierarchy.encode(
                    &[text.as_slice()],
                    &mut alone,
                    &mut alone_patches,
                    &mut seconds,
                );
                assert_eq!(
                    alone,
                    vectors[index * 128..(index + 1) * 128],
                    "batch row differs from individual"
                );
            }
            println!(
                "2.18 first {} rows bit-identical batched versus individual",
                chunk.len()
            );
        }
        for value in vectors {
            output.write_all(&value.to_le_bytes()).unwrap();
        }
    }
    output.flush().unwrap();
    println!(
        "2.18 EXPORT {} vectors; graph/host seconds {}; bounded64-row scientific batches, not production throughput",
        fixture.texts.len(),
        seconds.total()
    );
}

// ---------------------------------------------------------------------------------------
// The fixture
// ---------------------------------------------------------------------------------------

#[derive(Debug, Clone)]
struct Layout {
    variant: String,
    patcher: String,
    setting: f64,
    input_bytes: usize,
    patch_limit: usize,
    max_patch: usize,
    stride: usize,
    delimiter: [bool; 256],
    table_width: usize,
    features: usize,
    dimension: usize,
    byte_rows: usize,
    patch_rows: usize,
    csic_texts: usize,
    /// Step of the 8-bit logits, when the byte graph gives them.
    logit_scale: Option<f32>,
    /// Task 2.17: the line graph gives one output per patch position (`[1, D, rows,
    /// patch_limit]`) and the vector is the mean over the line's real patches, taken
    /// here; the vectors are compared raw (not normalised) with the reference.
    line_positions: bool,
    /// Task 2.17: exp(q s) and q exp(q s) for the 256 steps of an 8-bit logit, as the
    /// Python reference computed them (`exp-table.f64`), so both sides use the same
    /// numbers; without the file they are computed here.
    exp_table: Option<Vec<[f64; 2]>>,
}

struct Fixture {
    rig: Rig,
    dir: PathBuf,
    layout: Layout,
    table: Vec<f32>,
    byte_model: Vec<u8>,
    line_model: Vec<u8>,
    texts: Vec<Vec<u8>>,
}

// ---------------------------------------------------------------------------------------
// A graph on the NPU, by evidence
// ---------------------------------------------------------------------------------------

struct Graph {
    session: Session,
    input: String,
    dims: Vec<i64>,
    outputs: Vec<String>,
    placement: PlacementReport,
    executed: ExecutedNodes,
    compiled: bool,
    seconds: f64,
}

/// Opens `model` on the Vitis AI provider, without a CPU fallback, and holds it to the
/// rule of the session of task 2.6: the provider's report must place every node on the
/// NPU except the quantize node at the input and the dequantize nodes at the outputs,
/// and ONNX Runtime's profile of a first run must show the compiled part executed
/// through the provider and nothing but the end nodes elsewhere.
fn open_graph(rig: &Rig, name: &str, model: &[u8], fresh: bool) -> Result<Graph, String> {
    let info = onnx_edit::graph_info(model).map_err(|error| error.to_string())?;
    let input = info.inputs.first().ok_or("the model has no input")?.clone();
    let outputs: Vec<String> = info
        .outputs
        .iter()
        .map(|output| output.name.clone())
        .collect();
    let key = provider_cache_key(
        &format!("hg216{name}"),
        &rig.release,
        model,
        PROVIDER_OPTIONS,
    );
    let folder = rig.cache_dir.join(&key);
    if fresh && folder.is_dir() {
        std::fs::remove_dir_all(&folder)
            .map_err(|error| format!("{}: {error}", folder.display()))?;
    }
    let report_path = folder.join(REPORT_FILE);
    let written = |path: &Path| {
        std::fs::metadata(path)
            .and_then(|meta| meta.modified())
            .ok()
    };
    let before = written(&report_path);

    let started = Instant::now();
    let mut provider = Vitis::default()
        .with_cache_dir(rig.cache_dir.display())
        .with_cache_key(&key);
    for (option, value) in PROVIDER_OPTIONS {
        provider = provider.with_arbitrary_config(*option, *value);
    }
    let profile_name = format!("{key}-first-run-{}", std::process::id());
    let mut session = Session::builder(rig.environment)
        .map_err(|error| format!("creating the session builder: {error}"))?
        .with_profiling(rig.cache_dir.join(&profile_name))
        .map_err(|error| format!("enabling the profile: {error}"))?
        .with_disable_cpu_fallback()
        .map_err(|error| format!("disabling the CPU fallback: {error}"))?
        .with_execution_providers([provider.build().error_on_failure()])
        .map_err(|error| format!("registering the Vitis AI provider: {error}"))?
        .commit_from_memory(model)
        .map_err(|error| format!("the Vitis AI provider did not open the {name} graph: {error}"))?;
    let seconds = started.elapsed().as_secs_f64();

    // The first run, on an image without a text, profiled.
    let values = vec![0f32; input.shape.iter().product::<i64>() as usize];
    {
        let tensor = TensorRef::from_array_view((input.shape.clone(), &values[..])).unwrap();
        session
            .run(ort::inputs![input.name.as_str() => tensor])
            .map_err(|error| format!("the first run of the {name} graph failed: {error}"))?;
    }
    let profile_path = session
        .end_profiling()
        .map_err(|error| format!("ending the profile: {error}"))?;
    let profile = std::fs::read_to_string(&profile_path).map_err(|error| error.to_string())?;
    let _ = std::fs::remove_file(&profile_path);
    let executed = ExecutedNodes::parse(&profile)?;

    let report = std::fs::read_to_string(&report_path)
        .map_err(|error| format!("no placement report at {}: {error}", report_path.display()))?;
    let placement = PlacementReport::parse(&report)?;
    println!(
        "{TAG}: {name} graph: input `{}` {:?}, outputs {:?}; {} nodes in the file ({}); report: \
         {} on the NPU, {} on the CPU {:?}, {:?} subgraph(s); first run through the provider \
         {:?}, elsewhere {:?}; ready in {seconds:.2} s",
        input.name,
        input.shape,
        info.outputs
            .iter()
            .map(|o| (&o.name, &o.shape))
            .collect::<Vec<_>>(),
        info.nodes.len(),
        info.operator_counts()
            .iter()
            .map(|(operator, count)| format!("{count} {operator}"))
            .collect::<Vec<_>>()
            .join(", "),
        placement.npu_nodes,
        placement.cpu_nodes,
        placement.cpu_operators(),
        placement.subgraphs,
        executed.on_provider,
        executed.elsewhere,
    );
    // The report's rule, for a graph with one input and one or more outputs. The
    // provider splits a dequantize node whose tensor is both a model output and the input
    // of a further node into two (`h` and `h/duplicated`, seen on the reference host), so
    // the report may list one node more per output beyond the first.
    let listed = placement.all_nodes as usize;
    if listed < info.nodes.len() || listed > info.nodes.len() + outputs.len() - 1 {
        return Err(format!(
            "the report lists {listed} nodes, the {name} graph has {} and {} output(s)",
            info.nodes.len(),
            outputs.len()
        ));
    }
    if placement.npu_nodes == 0 {
        return Err(format!("no node of the {name} graph is on the NPU"));
    }
    for node in &placement.cpu {
        let at_the_input = node.operator == "QuantizeLinear"
            && node.inputs.first().is_some_and(|x| *x == input.name);
        let at_an_output =
            node.operator == "DequantizeLinear" && node.outputs.iter().any(|y| outputs.contains(y));
        if !at_the_input && !at_an_output {
            return Err(format!(
                "the {name} graph leaves `{}` (outputs {:?}) to the CPU",
                node.operator, node.outputs
            ));
        }
    }
    // The profile's rule: `ExecutedNodes::npu_only` allows one dequantize node on the
    // CPU provider; a graph with two outputs has two at its ends, so the end nodes are
    // counted here against the number of outputs.
    let compiled_parts = executed
        .on_provider
        .iter()
        .filter(|operator| operator.starts_with(l2d_encoder::session::COMPILED_PART_PREFIX))
        .count();
    let strange: Vec<String> = executed
        .on_provider
        .iter()
        .filter(|operator| {
            !operator.starts_with(l2d_encoder::session::COMPILED_PART_PREFIX)
                && *operator != "QuantizeLinear"
                && *operator != "DequantizeLinear"
        })
        .cloned()
        .chain(
            executed
                .elsewhere
                .iter()
                .filter(|(operator, _)| {
                    operator != "QuantizeLinear" && operator != "DequantizeLinear"
                })
                .map(|(operator, provider)| format!("{operator} ({provider})")),
        )
        .collect();
    let ends_elsewhere =
        executed.elsewhere.len() - strange.iter().filter(|s| s.contains('(')).count();
    if compiled_parts == 0 || !strange.is_empty() || ends_elsewhere > 1 + outputs.len() {
        return Err(format!(
            "the first run of the {name} graph was not a run on the NPU: {compiled_parts} \
             compiled part(s) executed, not accepted: {strange:?}, end nodes off the provider: \
             {ends_elsewhere}"
        ));
    }
    Ok(Graph {
        session,
        dims: input.shape.clone(),
        input: input.name,
        outputs,
        placement,
        executed,
        compiled: written(&report_path).is_some() && written(&report_path) != before,
        seconds,
    })
}

// Buffer and timer types for the patching and pooling section in `hierarchy.rs`.
/// The byte graph's input image and what the previous run wrote into it.
struct ByteImage {
    values: Vec<f32>,
    /// Bytes written into each row by the previous run.
    written: Vec<usize>,
}

/// What sits between the graphs, with its buffers: the entropies, the patch boundaries
/// and the pooling of the byte features into the line graph's input image.
struct Between {
    layout: Layout,
    patch_image: Vec<f32>,
    patch_written: Vec<usize>,
    /// exp(q * step) and q * exp(q * step) for the 256 values q of an 8-bit logit.
    exp_table: Vec<[f64; 2]>,
    total: Vec<f64>,
    weighted: Vec<f64>,
    entropy: Vec<f64>,
    starts: Vec<usize>,
    scratch: Vec<usize>,
}

struct Hierarchy {
    table: Vec<f32>,
    byte: Graph,
    line: Graph,
    byte_image: ByteImage,
    between: Between,
    /// When set, `encode` appends the patch starts of every line here (task 2.17).
    record_starts: bool,
    recorded_starts: Vec<u32>,
}

#[derive(Debug, Clone, Copy, Default)]
struct Seconds {
    write: f64,
    byte_run: f64,
    between: f64,
    line_run: f64,
    read: f64,
}
