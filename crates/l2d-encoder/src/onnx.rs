//! What a model file says about its own input and output (task 2.4).
//!
//! The encoder package records, for the session of task 2.6 and the tuning of task 2.12,
//! how the model is fed and read: the names, element types and shapes of its one input
//! and its one output, and the scale and zero point with which the 8-bit graph quantizes
//! the input and dequantizes the output. These facts are not typed in by whoever makes a
//! package: they are read from `model.int8.onnx` when the package is written and again
//! when it is opened, so `encoder.json` cannot say anything else than the model does.
//!
//! This is not an ONNX reader. It walks the protobuf wire format of the file as far as
//! these facts need it (`ModelProto.graph`, the graph's nodes, initializers, inputs and
//! outputs) and skips everything else without copying it: weights stay where they are.
//! Nothing is executed and nothing is written.
//!
//! # What a model must look like
//!
//! The 8-bit model in the QDQ form that ONNX Runtime's static quantization writes and
//! the design's quantizer is to write:
//! - one `graph` in the file;
//! - exactly one graph input that is not an initializer and exactly one graph output,
//!   both tensors with a fixed shape (every dimension a positive number);
//! - the input is read by exactly one node, a `QuantizeLinear` whose scale and zero point
//!   are scalar initializers stored in the file;
//! - the output is produced by a `DequantizeLinear` with the same kind of scale and zero
//!   point.
//!
//! Anything else is refused with the reason. With scale `s` and zero point `z` of the
//! element type `T` (`uint8` or `int8`), the graph computes
//! `q = saturate_T(round_half_even(x / s) + z)` for the input and `e = (q - z) * s` for
//! the output.
//!
//! # Memory
//!
//! The reader walks the graph several times and keeps, besides the bytes it is given,
//! only the graph's inputs and outputs: at most [`MAX_GRAPH_TENSORS`] of each with at
//! most [`MAX_TENSOR_DIMS`] dimensions (a graph with more is refused), under 200 KiB at
//! that ceiling and a few hundred bytes for an encoder model. Nodes and initializers are
//! looked at one at a time and not kept, so what it allocates does not grow with the
//! size of the file or the number of its nodes, and a refusal names at most
//! [`LISTED_NAMES`] of whatever it counts.

use serde::{Deserialize, Serialize};

mod model_interface;
mod tensor_records;

pub(crate) use model_interface::float_tensors;

use tensor_records::{graph_of, graph_tensors};

/// The element type every encoder input and output has.
pub const FLOAT32: &str = "float32";
/// The most graph inputs, and the most graph outputs, the reader accepts (old exporters
/// list every initializer as an input).
pub const MAX_GRAPH_TENSORS: usize = 256;
/// The most dimensions a graph input or output may have.
pub const MAX_TENSOR_DIMS: usize = 8;
/// The longest name a graph input, a graph output or a quantized tensor may have.
pub const MAX_TENSOR_NAME_BYTES: usize = 256;
/// How many names a refusal lists before it says how many more there are.
pub const LISTED_NAMES: usize = 3;

/// A graph input or output: its name, element type and fixed shape.
///
/// The element type is ONNX's, by its usual name (`float32`, `uint8`, `int8`, ...; a
/// type without a name here reads `onnx-type-<number>`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TensorSpec {
    pub name: String,
    pub element_type: String,
    pub shape: Vec<i64>,
}

impl std::fmt::Display for TensorSpec {
    /// `` `x` float32 [32, 64, 1, 256] ``
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "`{}` {} {:?}", self.name, self.element_type, self.shape)
    }
}

/// How the graph quantizes its input or dequantizes its output (see the module
/// documentation for the formula).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct QuantSpec {
    /// The name of the quantized tensor: what the `QuantizeLinear` node of the input
    /// produces, or what the `DequantizeLinear` node of the output reads.
    pub tensor: String,
    /// `uint8` or `int8`.
    pub element_type: String,
    /// A positive finite number.
    pub scale: f32,
    pub zero_point: i32,
}

impl std::fmt::Display for QuantSpec {
    /// `` `x_q` uint8 with scale 0.015625 and zero point 128 ``
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "`{}` {} with scale {} and zero point {}",
            self.tensor, self.element_type, self.scale, self.zero_point
        )
    }
}

/// The interface of an 8-bit encoder model, read from the model file.
#[derive(Debug, Clone, PartialEq)]
pub struct ModelInterface {
    pub input: TensorSpec,
    pub output: TensorSpec,
    pub input_quantization: QuantSpec,
    pub output_quantization: QuantSpec,
}

/// The first [`LISTED_NAMES`] of `count` names, and how many more there are.
fn listed(names: &[&str], count: usize) -> String {
    if count == 0 {
        return "none".into();
    }
    let shown: Vec<String> = names
        .iter()
        .take(LISTED_NAMES.min(count))
        .map(|name| format!("`{}`", clipped(name)))
        .collect();
    let more = count - shown.len();
    if more == 0 {
        shown.join(", ")
    } else {
        format!("{} and {more} more", shown.join(", "))
    }
}

/// A name as a message shows it: its first 64 characters.
fn clipped(name: &str) -> &str {
    match name.char_indices().nth(64) {
        Some((end, _)) => &name[..end],
        None => name,
    }
}

const ONNX_FLOAT: i64 = 1;
const ONNX_UINT8: i64 = 2;
const ONNX_INT8: i64 = 3;

/// ONNX's `TensorProto.DataType` by its usual name.
fn element_type_name(data_type: i64) -> String {
    match data_type {
        1 => FLOAT32.into(),
        2 => "uint8".into(),
        3 => "int8".into(),
        4 => "uint16".into(),
        5 => "int16".into(),
        6 => "int32".into(),
        7 => "int64".into(),
        8 => "string".into(),
        9 => "bool".into(),
        10 => "float16".into(),
        11 => "float64".into(),
        12 => "uint32".into(),
        13 => "uint64".into(),
        other => format!("onnx-type-{other}"),
    }
}

// ---------------------------------------------------------------------------------------
// The protobuf wire format.

/// One field of a message: its payload by wire type.
enum Wire<'a> {
    Varint(u64),
    Fixed64,
    Bytes(&'a [u8]),
    Fixed32([u8; 4]),
}

/// The fields of a message, in order. Every item borrows from the message.
struct Fields<'a> {
    rest: &'a [u8],
    what: &'static str,
}

fn fields<'a>(message: &'a [u8], what: &'static str) -> Fields<'a> {
    Fields {
        rest: message,
        what,
    }
}

fn varint(rest: &mut &[u8]) -> Option<u64> {
    let mut value = 0u64;
    for (at, &byte) in rest.iter().enumerate().take(10) {
        value |= u64::from(byte & 0x7f) << (7 * at);
        if byte & 0x80 == 0 {
            *rest = &rest[at + 1..];
            return Some(value);
        }
    }
    None
}

fn take<'a>(rest: &mut &'a [u8], bytes: usize) -> Option<&'a [u8]> {
    let (taken, left) = rest.split_at_checked(bytes)?;
    *rest = left;
    Some(taken)
}

impl<'a> Iterator for Fields<'a> {
    type Item = Result<(u64, Wire<'a>), String>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.rest.is_empty() {
            return None;
        }
        let broken = || format!("it is not a model file or is cut short (in {})", self.what);
        let mut read = || -> Option<(u64, Wire<'a>)> {
            let key = varint(&mut self.rest)?;
            let payload = match key & 7 {
                0 => Wire::Varint(varint(&mut self.rest)?),
                1 => take(&mut self.rest, 8).map(|_| Wire::Fixed64)?,
                2 => {
                    let length = usize::try_from(varint(&mut self.rest)?).ok()?;
                    Wire::Bytes(take(&mut self.rest, length)?)
                }
                5 => Wire::Fixed32(take(&mut self.rest, 4)?.try_into().ok()?),
                _ => return None,
            };
            Some((key >> 3, payload))
        };
        match read() {
            Some(field) => Some(Ok(field)),
            None => {
                // Nothing after a broken field can be trusted.
                self.rest = &[];
                Some(Err(broken()))
            }
        }
    }
}

fn text<'a>(bytes: &'a [u8], what: &str) -> Result<&'a str, String> {
    std::str::from_utf8(bytes).map_err(|_| format!("{what} is not UTF-8 text"))
}

/// What the reader needs of a node (`NodeProto`: input 1, output 2, op_type 4): its
/// operator, its first three inputs and its first output (an absent one is empty), and
/// whether it reads or produces the tensors asked about. Nothing is allocated.
#[derive(Clone, Copy)]
struct Node<'a> {
    op: &'a str,
    inputs: [&'a str; 3],
    output: &'a str,
    reads: bool,
    writes: bool,
}

impl<'a> Node<'a> {
    fn parse(node: &'a [u8], read: &str, written: &str) -> Result<Self, String> {
        let mut parsed = Node {
            op: "",
            inputs: [""; 3],
            output: "",
            reads: false,
            writes: false,
        };
        let (mut inputs, mut outputs) = (0usize, 0usize);
        for field in fields(node, "a node") {
            match field? {
                (1, Wire::Bytes(bytes)) => {
                    let name = text(bytes, "a node input")?;
                    if let Some(slot) = parsed.inputs.get_mut(inputs) {
                        *slot = name;
                    }
                    inputs += 1;
                    parsed.reads |= name == read;
                }
                (2, Wire::Bytes(bytes)) => {
                    let name = text(bytes, "a node output")?;
                    if outputs == 0 {
                        parsed.output = name;
                    }
                    outputs += 1;
                    parsed.writes |= name == written;
                }
                (4, Wire::Bytes(bytes)) => parsed.op = text(bytes, "a node's operator")?,
                _ => {}
            }
        }
        Ok(parsed)
    }
}

/// The nodes that read the input, or that produce the output: how many, the only one
/// when there is exactly one, and the operators of the first few for a refusal.
#[derive(Default)]
struct Tally<'a> {
    count: usize,
    only: Option<Node<'a>>,
    first_ops: [&'a str; LISTED_NAMES],
}

impl<'a> Tally<'a> {
    fn add(&mut self, node: Node<'a>) {
        if let Some(slot) = self.first_ops.get_mut(self.count) {
            *slot = node.op;
        }
        self.count += 1;
        self.only = (self.count == 1).then_some(node);
    }

    fn listed(&self) -> String {
        listed(&self.first_ops, self.count)
    }
}

/// An initializer, without its values: only what a scalar needs is kept.
#[derive(Clone)]
struct Initializer<'a> {
    data_type: i64,
    /// The product of the dimensions; none when it does not fit.
    elements: Option<u64>,
    raw: Option<&'a [u8]>,
    first_float: Option<f32>,
    first_int: Option<i64>,
    external: bool,
}

enum Dim<'a> {
    Fixed(i64),
    Named(&'a str),
    Unknown,
}

struct ValueInfo<'a> {
    name: &'a str,
    /// None when the value is not a tensor.
    element_type: Option<i64>,
    /// None when the tensor has no shape.
    shape: Option<Vec<Dim<'a>>>,
}
