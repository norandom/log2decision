//! `EncoderSession` (task 2.6), everything that needs no NPU: the encoding around the
//! model through its seam ([`ImageModel`]), the placement rule, the model that is handed
//! to the provider and its cache key, the run record, and the refusals of `open` that
//! come before the runtime is loaded.
//!
//! No model is run here, on any provider. The model behind the seam is a formula of this
//! file that computes each row from that row's values alone, so that what the tests see
//! is the work around the model: which text is written where, what the rows without a
//! text hold, which output row becomes whose vector. The run on the device is in
//! `npu_session/`.

#[path = "../common/mod.rs"]
mod common;

use std::cell::RefCell;
use std::rc::Rc;

use common::{Parts, Project, table_bytes, tiny_arch};
use l2d_core::{Device, L2dError, PlacementSource, RunKind};
use l2d_encoder::encode::{RowImage, l2_normalize, provider_cache_key};
use l2d_encoder::session::{ExecutedNodes, PROVIDER_OPTIONS, ROWS_PER_IMAGE, provider_model};
use l2d_encoder::{
    ByteCodec, ByteTable, ComputeAccelerator, EncodeStats, EncoderArch, EncoderError,
    EncoderPackage, EncoderSession, ImageEncoder, ImageModel, InputMode, NpuMatch, PlacementReport,
    RuntimeManifest, SessionInfo, TextInput,
};

mod image_encoding;
mod placement;
mod provider_model;
mod run_record;

// Placement fixtures shared by the placement and run-record sections.
fn node(op: &str, inputs: &[&str], outputs: &[&str], device: &str) -> serde_json::Value {
    serde_json::json!({
        "output": outputs,
        "input": inputs,
        "opType": op,
        "comment": "@1 ...",
        "device": device,
    })
}

/// A report in the provider's shape for a small graph: quantize, three nodes, dequantize.
fn report(devices: [&str; 5]) -> String {
    serde_json::json!({
        "deviceStat": [{"name": "all", "nodeNum": 5}],
        "nodeStat": [
            node("QuantizeLinear", &["x", "x_scale", "x_zero_point"], &["x_q"], devices[0]),
            node("DequantizeLinear", &["x_q", "x_scale", "x_zero_point"], &["x_dq"], devices[1]),
            node("Conv", &["x_dq", "w", "b"], &["h"], devices[2]),
            node("QuantizeLinear", &["h", "h_scale", "h_zero_point"], &["h_q"], devices[3]),
            node("DequantizeLinear", &["h_q", "h_scale", "h_zero_point"], &["e"], devices[4]),
        ],
        "subgraphStat": [{"device": "NPU"}],
    })
    .to_string()
}
