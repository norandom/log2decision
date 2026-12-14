//! Hardware gate of task 2.2: prove from Rust that the spike's 8-bit model runs on the AMD
//! NPU through ONNX Runtime's Vitis AI provider, loaded at run time through `ort`.
//!
//! Run on request (the runtime files are not in the repository, see `runtime/README.md`):
//!
//! ```text
//! $env:L2D_RUNTIME_DIR = "D:\Source\log2decision\runtime\ryzenai"   # default: <workspace>/runtime/ryzenai
//! cargo test -p l2d-encoder --test npu_gate -- --ignored --nocapture
//! ```
//!
//! The test is asked for explicitly, so it fails when it cannot prove what it is for:
//! without the runtime directory or one of its files, without an AMD NPU device, and with
//! a Python interpreter on `PATH` (the proof is "no Python at run time"). Only with
//! `L2D_GATE_ALLOW_SKIP=1` does it instead print `SKIPPED` with the reason and pass
//! (missing runtime files or device), or report the interpreter and go on (Python). With
//! the runtime and the device present, every failure is a failure: the provider is
//! registered with `error_on_failure`, zero nodes on the NPU fail the test, and so does a
//! profile of the run in which no node was executed through the Vitis AI provider.
//!
//! No CPU provider is registered (owner, 2026-11-13: NPU only). The comparison with the
//! same model on the CPU provider that this gate had was removed with task 2.7: the
//! cosine of at least 0.99 between the two outputs, the check that they are not
//! bit-identical, and the CPU provider's timing.
//!
//! This file holds what the proof needs and nothing of the encoder itself (the session is
//! task 2.6). The runtime directory, the file check and the device query are the library's
//! (task 2.3): `RuntimeFiles::check` runs before anything of the runtime is loaded.

#![cfg(windows)]

use std::path::{Path, PathBuf};
use std::time::Instant;

use l2d_core::{L2dError, ProjectPaths};
use l2d_encoder::{CheckDepth, NpuStatus, RuntimeFiles};
use ort::ep::Vitis;
use ort::session::Session;
use ort::value::TensorRef;
use sha2::{Digest, Sha256};

mod placement_report;
mod spike_model;

/// The spike's 8-bit model with a fixed batch of 32 (`enc_b32_int8.onnx` of 2026-11-11).
const FIXTURE: &str = "tests/fixtures/spike-enc-b32-int8.onnx";
const FIXTURE_BYTES: u64 = 989_260;
const FIXTURE_SHA256: &str = "6901c42a8d1187b71b986eaaae6b7306914e9da675a17a0f4e2776719f49a638";

const BATCH: usize = 32;
const WARM_UP_BATCHES: usize = 5;
const TIMED_BATCHES: usize = 300;

/// The file the provider writes its placement report to, inside the cache directory of
/// the model. The provider reads the name from this environment variable.
const REPORT_VARIABLE: &str = "XLNX_ONNX_EP_REPORT_FILE";
const REPORT_FILE: &str = "vitisai_ep_report.json";

fn workspace_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("..").join("..")
}

/// The opt-in that turns "the gate cannot run here" from a failure into a skip.
const ALLOW_SKIP_VARIABLE: &str = "L2D_GATE_ALLOW_SKIP";

fn skip_allowed() -> bool {
    std::env::var_os(ALLOW_SKIP_VARIABLE).is_some_and(|value| value != "0" && !value.is_empty())
}

/// The gate cannot run on this host: a failure, unless a skip was asked for.
fn skip(reason: &str) {
    assert!(
        skip_allowed(),
        "the gate could not run: {reason} (set {ALLOW_SKIP_VARIABLE}=1 to skip instead of \
         failing)"
    );
    println!("npu_gate: SKIPPED ({ALLOW_SKIP_VARIABLE} is set): {reason}");
}

/// Python interpreters reachable through `PATH`. A zero-length file is a Windows app
/// execution alias (the Store stub), not an interpreter, and is reported apart.
fn python_on_path() -> (Vec<PathBuf>, Vec<PathBuf>) {
    let mut real = Vec::new();
    let mut aliases = Vec::new();
    let Some(path) = std::env::var_os("PATH") else {
        return (real, aliases);
    };
    for dir in std::env::split_paths(&path) {
        for name in ["python.exe", "python3.exe", "py.exe", "pythonw.exe"] {
            let candidate = dir.join(name);
            // An app execution alias is a reparse point: `metadata` cannot follow it, the
            // link itself has length zero.
            match std::fs::symlink_metadata(&candidate) {
                Ok(meta) if meta.len() == 0 => aliases.push(candidate),
                Ok(_) => real.push(candidate),
                Err(_) => {}
            }
        }
    }
    (real, aliases)
}

/// Node counts of the provider's placement report.
#[derive(Debug, PartialEq)]
struct Placement {
    npu_nodes: u64,
    cpu_nodes: u64,
    all_nodes: u64,
}

/// Counts the nodes of the provider's report by device. `nodeStat` has one entry per node
/// of the model with its `device` (`NPU` or `CPU`); `deviceStat` has the totals per device
/// (`all`, `NPU`, and `VITIS_EP_CPU` for the nodes the provider leaves to the CPU). The
/// nodes are counted from `nodeStat` and must agree with each total; a device of another
/// name is an error, not a CPU node, and the two devices must add up to the total.
fn placement_from_report(report: &str) -> Result<Placement, String> {
    let json: serde_json::Value =
        serde_json::from_str(report).map_err(|error| format!("report is not JSON: {error}"))?;
    let list = |name: &str| {
        json.get(name)
            .and_then(|value| value.as_array())
            .ok_or(format!("report has no `{name}` list"))
    };
    let nodes = list("nodeStat")?;
    let mut npu_nodes = 0u64;
    let mut cpu_nodes = 0u64;
    for (index, node) in nodes.iter().enumerate() {
        match node.get("device").and_then(|device| device.as_str()) {
            Some("NPU") => npu_nodes += 1,
            Some("CPU") => cpu_nodes += 1,
            Some(other) => {
                return Err(format!(
                    "node {index} of `nodeStat` is on the unknown device `{other}`"
                ));
            }
            None => return Err(format!("node {index} of `nodeStat` has no device")),
        }
    }
    let all_nodes = nodes.len() as u64;
    let totals = list("deviceStat")?;
    let total = |device: &str| -> Option<u64> {
        totals
            .iter()
            .find(|entry| entry.get("name").and_then(|name| name.as_str()) == Some(device))
            .and_then(|entry| entry.get("nodeNum").and_then(|nodes| nodes.as_u64()))
    };
    // A device without nodes may be left out of `deviceStat`.
    let (npu_total, cpu_total) = (
        total("NPU").unwrap_or(0),
        total("VITIS_EP_CPU").unwrap_or(0),
    );
    if total("all") != Some(all_nodes)
        || npu_total != npu_nodes
        || cpu_total != cpu_nodes
        || npu_total + cpu_total != all_nodes
    {
        return Err(format!(
            "`nodeStat` ({npu_nodes} nodes on the NPU, {cpu_nodes} on the CPU, {all_nodes} in \
             all) disagrees with `deviceStat` (all {:?}, NPU {:?}, VITIS_EP_CPU {:?})",
            total("all"),
            total("NPU"),
            total("VITIS_EP_CPU")
        ));
    }
    Ok(Placement {
        npu_nodes,
        cpu_nodes,
        all_nodes,
    })
}

/// The provider name ONNX Runtime uses for the Vitis AI provider.
const VITIS_PROVIDER: &str = "VitisAIExecutionProvider";

/// Counts the executed nodes of an ONNX Runtime profile by provider. The profile is a
/// JSON list of events; an event of the category `Node` whose name ends in `_kernel_time`
/// is one execution of one node, and its `args.provider` names the provider.
fn executed_by_provider(profile: &str) -> Result<std::collections::BTreeMap<String, u64>, String> {
    let json: serde_json::Value =
        serde_json::from_str(profile).map_err(|error| format!("profile is not JSON: {error}"))?;
    let events = json.as_array().ok_or("profile is not a list of events")?;
    let mut counts = std::collections::BTreeMap::new();
    for event in events {
        let text = |key: &str| event.get(key).and_then(|value| value.as_str());
        if text("cat") != Some("Node") || !text("name").is_some_and(|n| n.ends_with("_kernel_time"))
        {
            continue;
        }
        let provider = event
            .get("args")
            .and_then(|args| args.get("provider"))
            .and_then(|provider| provider.as_str())
            .ok_or(format!("node event {:?} names no provider", text("name")))?;
        *counts.entry(provider.to_string()).or_insert(0) += 1;
    }
    Ok(counts)
}

/// Deterministic input values in [-1, 1): the proof needs no random number crate.
fn fill(values: &mut [f32], mut state: u64) {
    for value in values {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        *value = ((state >> 40) as f32 / (1u64 << 23) as f32) - 1.0;
    }
}

fn cosine(a: &[f32], b: &[f32]) -> f64 {
    let dot: f64 = a
        .iter()
        .zip(b)
        .map(|(x, y)| f64::from(*x) * f64::from(*y))
        .sum();
    let norm = |v: &[f32]| v.iter().map(|x| f64::from(*x).powi(2)).sum::<f64>().sqrt();
    dot / (norm(a) * norm(b))
}

/// One inference of the batch; returns the output values, row after row.
fn infer(session: &mut Session, input_name: &str, shape: &[i64], data: &[f32]) -> Vec<f32> {
    let tensor = TensorRef::from_array_view((shape.to_vec(), data))
        .unwrap_or_else(|error| panic!("building the input tensor: {error}"));
    let outputs = session
        .run(ort::inputs![input_name => tensor])
        .unwrap_or_else(|error| panic!("inference failed: {error}"));
    let (_, values) = outputs[0]
        .try_extract_tensor::<f32>()
        .unwrap_or_else(|error| panic!("the output is not a 32-bit float tensor: {error}"));
    values.to_vec()
}

/// With `L2D_GATE_DUMP_OUTPUT` set to a path prefix, the output of the first inference is
/// written to `<prefix>.<device>.f32` (the values as little-endian 32-bit floats, in
/// order) and its SHA-256 printed, so that runs against different runtime directories
/// can be compared bit for bit. The input is the same in every run. Nothing is written
/// without the variable.
fn dump_output(device: &str, values: &[f32]) {
    let bytes: Vec<u8> = values
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect();
    let digest: String = Sha256::digest(&bytes)
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect();
    println!(
        "npu_gate: {device} output of the first inference: {} values, sha256 {digest}",
        values.len()
    );
    if let Some(prefix) = std::env::var_os("L2D_GATE_DUMP_OUTPUT") {
        let mut path = prefix;
        path.push(format!(".{device}.f32"));
        std::fs::write(&path, &bytes)
            .unwrap_or_else(|error| panic!("writing {}: {error}", Path::new(&path).display()));
        println!("npu_gate: written to {}", Path::new(&path).display());
    }
}
