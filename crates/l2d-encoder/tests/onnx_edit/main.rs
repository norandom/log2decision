//! The mechanical model edits of task 2.12 (`l2d_encoder::onnx_edit`), without hardware:
//! every edited file is read again, by the package's own model reader (`onnx.rs`) where
//! that reader accepts the result and by `graph_info` everywhere. Whether the NPU runs
//! the edited files is shown by the hardware tests (`npu_rows/`, `npu_throughput/`).

#[path = "../common/mod.rs"]
mod common;

use l2d_core::L2dError;
use l2d_encoder::ModelInterface;
use l2d_encoder::onnx_edit::{
    ELEMENT_FLOAT32, ELEMENT_UINT8, GraphInfo, QuantizedEnds, TensorInfo, graph_info,
    node_ints_attribute, with_batch, with_output_at, with_quantized_ends, with_rows_as_height,
};

mod graph_edits;
mod image_rows;
mod synthetic_images;

/// The spike's 8-bit model, node for node the trained model's graph (2.1 notes).
fn spike() -> Vec<u8> {
    std::fs::read(common::fixture("spike-enc-b32-int8.onnx")).unwrap()
}

fn reason(error: L2dError) -> String {
    match error {
        L2dError::Refused { reason } => reason,
        other => panic!("expected a refusal, got {other}"),
    }
}

/// The bytes of every stored tensor of a model, by name: an edit must not touch them.
fn names_of_initializers(info: &GraphInfo) -> Vec<&str> {
    info.initializers
        .iter()
        .map(|tensor| tensor.name.as_str())
        .collect()
}

// Model builder for the synthetic-model section in `synthetic_images.rs`.
fn int_attribute(name: &str, value: i64) -> Vec<u8> {
    let mut attribute = Vec::new();
    common::bytes_field(&mut attribute, 1, name.as_bytes());
    common::varint_field(&mut attribute, 3, value as u64);
    common::varint_field(&mut attribute, 20, 2);
    attribute
}

fn float_attribute(name: &str, value: f32) -> Vec<u8> {
    let mut attribute = Vec::new();
    common::bytes_field(&mut attribute, 1, name.as_bytes());
    common::varint(&mut attribute, 2 << 3 | 5);
    attribute.extend_from_slice(&value.to_le_bytes());
    common::varint_field(&mut attribute, 20, 1);
    attribute
}

fn ints_attribute(name: &str, values: &[i64]) -> Vec<u8> {
    let mut attribute = Vec::new();
    common::bytes_field(&mut attribute, 1, name.as_bytes());
    for value in values {
        common::varint_field(&mut attribute, 8, *value as u64);
    }
    common::varint_field(&mut attribute, 20, 7);
    attribute
}

fn string_attribute(name: &str, value: &str) -> Vec<u8> {
    let mut attribute = Vec::new();
    common::bytes_field(&mut attribute, 1, name.as_bytes());
    common::bytes_field(&mut attribute, 4, value.as_bytes());
    common::varint_field(&mut attribute, 20, 3);
    attribute
}

fn named_node(
    op: &str,
    name: &str,
    inputs: &[&str],
    outputs: &[&str],
    attributes: &[Vec<u8>],
) -> Vec<u8> {
    let mut node = common::node(op, inputs, outputs);
    common::bytes_field(&mut node, 3, name.as_bytes());
    for attribute in attributes {
        common::bytes_field(&mut node, 5, attribute);
    }
    node
}

/// A stored float tensor of the given dimensions, all zeros.
fn stored(name: &str, dims: &[i64]) -> Vec<u8> {
    let mut tensor = Vec::new();
    for dim in dims {
        common::varint_field(&mut tensor, 1, *dim as u64);
    }
    common::varint_field(&mut tensor, 2, common::FLOAT);
    common::bytes_field(&mut tensor, 8, name.as_bytes());
    let values: i64 = dims.iter().product();
    common::bytes_field(&mut tensor, 9, &vec![0u8; values as usize * 4]);
    tensor
}

/// Input `[2, 3, 1, length]`, one convolution (4 channels), pool, Flatten, a projection
/// to 5 values, with a quantize pair at each end. Every field is something a test turns.
#[derive(Clone)]
struct Encoder {
    length: i64,
    conv_weight: Vec<i64>,
    conv_attributes: Vec<Vec<u8>>,
    flatten_attributes: Vec<Vec<u8>>,
    gemm_attributes: Vec<Vec<u8>>,
    gemm_bias: Vec<i64>,
    /// A quantize pair between the pool and Flatten (scale 0.5, zero point 3).
    pair_before: bool,
    /// A quantize pair between Flatten and the projection: its scale and zero point,
    /// stored under names of their own.
    pair_behind: Option<(f32, i32)>,
}

impl Encoder {
    fn new(length: i64) -> Self {
        Self {
            length,
            conv_weight: vec![4, 3, 1, 3],
            conv_attributes: vec![ints_attribute("pads", &[0, 1, 0, 1])],
            flatten_attributes: Vec::new(),
            gemm_attributes: vec![int_attribute("transB", 1)],
            gemm_bias: vec![5],
            pair_before: false,
            pair_behind: None,
        }
    }

    fn bytes(&self) -> Vec<u8> {
        use common::Storage::Raw;
        let mut nodes = vec![
            named_node("QuantizeLinear", "x_q", &["x", "x_s", "x_z"], &["xq"], &[]),
            named_node(
                "DequantizeLinear",
                "x_dq",
                &["xq", "x_s", "x_z"],
                &["xdq"],
                &[],
            ),
            named_node("Conv", "conv", &["xdq", "w"], &["h"], &self.conv_attributes),
            named_node("GlobalAveragePool", "pool", &["h"], &["p"], &[]),
        ];
        let mut at = "p";
        if self.pair_before {
            nodes.push(named_node(
                "QuantizeLinear",
                "p_q",
                &["p", "p_s", "p_z"],
                &["pq"],
                &[],
            ));
            nodes.push(named_node(
                "DequantizeLinear",
                "p_dq",
                &["pq", "p_s", "p_z"],
                &["pdq"],
                &[],
            ));
            at = "pdq";
        }
        nodes.push(named_node(
            "Flatten",
            "flatten",
            &[at],
            &["f"],
            &self.flatten_attributes,
        ));
        at = "f";
        if self.pair_behind.is_some() {
            nodes.push(named_node(
                "QuantizeLinear",
                "f_q",
                &["f", "f_s", "f_z"],
                &["fq"],
                &[],
            ));
            nodes.push(named_node(
                "DequantizeLinear",
                "f_dq",
                &["fq", "f_s", "f_z"],
                &["fdq"],
                &[],
            ));
            at = "fdq";
        }
        nodes.push(named_node(
            "Gemm",
            "head",
            &[at, "gw", "gb"],
            &["g"],
            &self.gemm_attributes,
        ));
        nodes.push(named_node(
            "QuantizeLinear",
            "e_q",
            &["g", "e_s", "e_z"],
            &["eq"],
            &[],
        ));
        nodes.push(named_node(
            "DequantizeLinear",
            "e_dq",
            &["eq", "e_s", "e_z"],
            &["e"],
            &[],
        ));

        let mut tensors = vec![
            common::float_scalar("x_s", 0.25, Raw),
            common::byte_scalar("x_z", common::UINT8, 100, Raw),
            common::float_scalar("e_s", 0.125, Raw),
            common::byte_scalar("e_z", common::UINT8, 90, Raw),
            common::float_scalar("p_s", 0.5, Raw),
            common::byte_scalar("p_z", common::UINT8, 3, Raw),
            stored("w", &self.conv_weight),
            stored("gw", &[5, 4]),
            stored("gb", &self.gemm_bias),
        ];
        if let Some((scale, zero)) = self.pair_behind {
            tensors.push(common::float_scalar("f_s", scale, Raw));
            tensors.push(common::byte_scalar("f_z", common::UINT8, zero, Raw));
        }
        let mut graph = Vec::new();
        for node in &nodes {
            common::bytes_field(&mut graph, 1, node);
        }
        for tensor in &tensors {
            common::bytes_field(&mut graph, 5, tensor);
        }
        let input = common::value_info("x", common::FLOAT, &[2, 3, 1, self.length]);
        let output = common::value_info("e", common::FLOAT, &[2, 5]);
        let inner = common::value_info("h", common::FLOAT, &[2, 4, 1, self.length]);
        common::bytes_field(&mut graph, 11, &input);
        common::bytes_field(&mut graph, 12, &output);
        common::bytes_field(&mut graph, 13, &inner);
        let mut model = Vec::new();
        common::bytes_field(&mut model, 7, &graph);
        model
    }
}
