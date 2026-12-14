//! Mechanical edits of an encoder model file (task 2.12).
//!
//! The trained 8-bit model is a file with fixed shapes: a batch of 32, a float input that
//! a `QuantizeLinear` node turns into bytes, and a float output a `DequantizeLinear` node
//! produces. To measure what the NPU does with other batch sizes, with the quantized
//! bytes fed and read directly, and with the graph cut before its pooling step, the file
//! is rewritten here, without retraining and without an ONNX library:
//!
//! - [`with_rows_as_height`]: the same encoder with its texts as the rows of one image,
//!   the layout in which the NPU computes every text right (task 2.12);
//! - [`with_batch`]: the same graph for another batch size;
//! - [`with_quantized_ends`]: the same graph without the input's `QuantizeLinear` and/or
//!   the output's `DequantizeLinear`, so that its input and/or output are the bytes;
//! - [`with_output_at`]: the graph up to an inner tensor, which becomes the output;
//! - [`graph_info`]: what a file holds (nodes, tensors with their shapes), which is how
//!   the edits are checked.
//!
//! Every edit copies the protobuf fields it does not understand byte for byte and
//! rewrites only what the edit is about; weights are never touched. An edit that cannot
//! be shown to be mechanical is refused: [`with_batch`] accepts only graphs whose every
//! operator treats the first dimension as the batch (the operators of the encoder).
//!
//! These are development tools for model files the project made itself. Unlike
//! [`crate::onnx`], which reads files it is handed and bounds what it keeps, the edits
//! hold the list of a graph's fields in memory.

use std::collections::HashSet;

use l2d_core::L2dError;

mod batch;
mod cut;
mod graph_records;
mod quantized_ends;
mod row_height;

pub use batch::with_batch;
pub use cut::with_output_at;
pub use graph_records::{graph_info, node_ints_attribute};
pub use quantized_ends::with_quantized_ends;
pub use row_height::with_rows_as_height;

/// ONNX's element type numbers used here.
pub const ELEMENT_FLOAT32: i64 = 1;
/// ONNX's element type number of unsigned bytes.
pub const ELEMENT_UINT8: i64 = 2;
/// ONNX's element type number of signed bytes.
pub const ELEMENT_INT8: i64 = 3;

/// The operators whose first input carries the batch in its first dimension and whose
/// output keeps it there, whatever the batch size: those of the encoder graph.
pub const BATCH_FREE_OPERATORS: [&str; 7] = [
    "Conv",
    "Relu",
    "GlobalAveragePool",
    "Flatten",
    "Gemm",
    "QuantizeLinear",
    "DequantizeLinear",
];

/// One node of a graph.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NodeInfo {
    pub name: String,
    pub op: String,
    pub inputs: Vec<String>,
    pub outputs: Vec<String>,
}

/// One tensor a graph declares: a graph input or output, or an inner tensor whose shape
/// the file records. A dimension that is not a fixed number is `-1`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TensorInfo {
    pub name: String,
    /// ONNX's `TensorProto.DataType` number; `0` when the file gives none.
    pub element_type: i64,
    pub shape: Vec<i64>,
}

/// What a model file holds, as far as the edits and their checks need it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GraphInfo {
    /// The graph inputs that are not initializers.
    pub inputs: Vec<TensorInfo>,
    pub outputs: Vec<TensorInfo>,
    /// Inner tensors with a recorded type and shape (`value_info`).
    pub value_info: Vec<TensorInfo>,
    pub nodes: Vec<NodeInfo>,
    /// The stored tensors: name, element type and dimensions.
    pub initializers: Vec<TensorInfo>,
}

impl GraphInfo {
    /// The node that produces `tensor`.
    pub fn producer(&self, tensor: &str) -> Option<&NodeInfo> {
        self.nodes
            .iter()
            .find(|node| node.outputs.iter().any(|output| output == tensor))
    }

    /// The nodes that read `tensor`.
    pub fn readers(&self, tensor: &str) -> Vec<&NodeInfo> {
        self.nodes
            .iter()
            .filter(|node| node.inputs.iter().any(|input| input == tensor))
            .collect()
    }

    /// How many nodes there are of each operator, in order of first appearance.
    pub fn operator_counts(&self) -> Vec<(String, usize)> {
        let mut counts: Vec<(String, usize)> = Vec::new();
        for node in &self.nodes {
            match counts.iter_mut().find(|(op, _)| *op == node.op) {
                Some((_, count)) => *count += 1,
                None => counts.push((node.op.clone(), 1)),
            }
        }
        counts
    }
}

/// Which ends of the graph [`with_quantized_ends`] opens.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct QuantizedEnds {
    /// Remove the `QuantizeLinear` that reads the graph input: the input becomes bytes.
    pub input: bool,
    /// Remove the `DequantizeLinear` that produces the graph output: the output becomes
    /// bytes.
    pub output: bool,
}

fn refused(reason: String) -> L2dError {
    L2dError::Refused {
        reason: format!("the model file cannot be edited: {reason}"),
    }
}

// ---------------------------------------------------------------------------------------
// The protobuf wire format, with the bytes of every field kept for copying.

#[derive(Clone, Copy)]
struct Field<'a> {
    number: u64,
    /// The whole field: key, length and payload.
    raw: &'a [u8],
    /// The payload of a length-delimited field; empty for the other wire types.
    payload: &'a [u8],
    /// The value of a varint field; `0` for the other wire types.
    value: u64,
    /// Wire type: 0 varint, 1 64-bit, 2 length-delimited, 5 32-bit.
    wire: u8,
}

fn read_varint(bytes: &[u8], at: &mut usize) -> Option<u64> {
    let mut value = 0u64;
    for shift in 0..10 {
        let byte = *bytes.get(*at)?;
        *at += 1;
        value |= u64::from(byte & 0x7f) << (7 * shift);
        if byte & 0x80 == 0 {
            return Some(value);
        }
    }
    None
}

fn split<'a>(message: &'a [u8], what: &str) -> Result<Vec<Field<'a>>, String> {
    let broken = || format!("it is not a model file or is cut short (in {what})");
    let mut fields = Vec::new();
    let mut at = 0usize;
    while at < message.len() {
        let start = at;
        let key = read_varint(message, &mut at).ok_or_else(broken)?;
        let wire = (key & 7) as u8;
        let mut payload: &[u8] = &[];
        let mut value = 0u64;
        match wire {
            0 => value = read_varint(message, &mut at).ok_or_else(broken)?,
            1 => at = at.checked_add(8).ok_or_else(broken)?,
            5 => at = at.checked_add(4).ok_or_else(broken)?,
            2 => {
                let length = read_varint(message, &mut at).ok_or_else(broken)?;
                let length = usize::try_from(length).map_err(|_| broken())?;
                let end = at.checked_add(length).ok_or_else(broken)?;
                payload = message.get(at..end).ok_or_else(broken)?;
                at = end;
            }
            _ => return Err(broken()),
        }
        let raw = message.get(start..at).ok_or_else(broken)?;
        fields.push(Field {
            number: key >> 3,
            raw,
            payload,
            value,
            wire,
        });
    }
    Ok(fields)
}

fn put_varint(out: &mut Vec<u8>, mut value: u64) {
    while value >= 0x80 {
        out.push((value as u8 & 0x7f) | 0x80);
        value >>= 7;
    }
    out.push(value as u8);
}

fn put_varint_field(out: &mut Vec<u8>, number: u64, value: u64) {
    put_varint(out, number << 3);
    put_varint(out, value);
}

fn put_bytes_field(out: &mut Vec<u8>, number: u64, payload: &[u8]) {
    put_varint(out, (number << 3) | 2);
    put_varint(out, payload.len() as u64);
    out.extend_from_slice(payload);
}

fn text(bytes: &[u8], what: &str) -> Result<String, String> {
    std::str::from_utf8(bytes)
        .map(str::to_string)
        .map_err(|_| format!("{what} is not UTF-8 text"))
}

// GraphProto fields.
const GRAPH_NODE: u64 = 1;
const GRAPH_INITIALIZER: u64 = 5;
const GRAPH_INPUT: u64 = 11;
const GRAPH_OUTPUT: u64 = 12;
const GRAPH_VALUE_INFO: u64 = 13;
/// `ModelProto.graph`.
const MODEL_GRAPH: u64 = 7;

fn graph_of(model: &[u8]) -> Result<&[u8], String> {
    let mut graph = None;
    for field in split(model, "the model")? {
        if field.number == MODEL_GRAPH && field.wire == 2 {
            if graph.is_some() {
                return Err("it holds more than one graph".into());
            }
            graph = Some(field.payload);
        }
    }
    graph.ok_or_else(|| "it holds no graph: not an ONNX model file".to_string())
}

/// The model with its graph replaced; every other field of the model is copied.
fn with_graph(model: &[u8], graph: &[u8]) -> Result<Vec<u8>, String> {
    let mut out = Vec::with_capacity(model.len() + 64);
    for field in split(model, "the model")? {
        if field.number == MODEL_GRAPH && field.wire == 2 {
            put_bytes_field(&mut out, MODEL_GRAPH, graph);
        } else {
            out.extend_from_slice(field.raw);
        }
    }
    Ok(out)
}

/// The one input and the one output of an encoder graph, with fixed shapes.
fn ends(info: &GraphInfo) -> Result<(&TensorInfo, &TensorInfo), String> {
    let [input] = info.inputs.as_slice() else {
        return Err(format!(
            "an encoder has one input, this graph has {}",
            info.inputs.len()
        ));
    };
    let [output] = info.outputs.as_slice() else {
        return Err(format!(
            "an encoder has one output, this graph has {}",
            info.outputs.len()
        ));
    };
    for tensor in [input, output] {
        if tensor.shape.is_empty() || tensor.shape.iter().any(|dim| *dim <= 0) {
            return Err(format!(
                "the tensor `{}` has no fixed shape ({:?})",
                tensor.name, tensor.shape
            ));
        }
    }
    Ok((input, output))
}

/// The tensors that carry the batch in their first dimension: the graph input and every
/// output of a node whose first input carries it.
fn batch_tensors(info: &GraphInfo, input: &str) -> HashSet<String> {
    let mut carrying: HashSet<String> = HashSet::from([input.to_string()]);
    // The nodes of a model file are in topological order; a second pass costs nothing
    // and covers a file that is not.
    for _ in 0..2 {
        for node in &info.nodes {
            if node
                .inputs
                .first()
                .is_some_and(|first| carrying.contains(first))
            {
                carrying.extend(node.outputs.iter().cloned());
            }
        }
    }
    carrying
}
