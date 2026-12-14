//! Wire-format helpers and the tiny ONNX model fixture.
//! Re-exported by `common` for the encoder test binaries.

// ---------------------------------------------------------------------------------------
// Protobuf wire format, as far as a model file needs it.

pub fn varint(out: &mut Vec<u8>, mut value: u64) {
    loop {
        let low = (value & 0x7f) as u8;
        value >>= 7;
        if value == 0 {
            out.push(low);
            return;
        }
        out.push(low | 0x80);
    }
}

pub fn varint_field(out: &mut Vec<u8>, field: u64, value: u64) {
    varint(out, field << 3);
    varint(out, value);
}

pub fn bytes_field(out: &mut Vec<u8>, field: u64, bytes: &[u8]) {
    varint(out, field << 3 | 2);
    varint(out, bytes.len() as u64);
    out.extend_from_slice(bytes);
}

/// ONNX element types.
pub const FLOAT: u64 = 1;
pub const UINT8: u64 = 2;
pub const INT8: u64 = 3;
pub const DOUBLE: u64 = 11;

/// `ValueInfoProto`: a named tensor with a fixed shape.
pub fn value_info(name: &str, element_type: u64, shape: &[i64]) -> Vec<u8> {
    let mut dims = Vec::new();
    for &dim in shape {
        let mut one = Vec::new();
        varint_field(&mut one, 1, dim as u64);
        bytes_field(&mut dims, 1, &one);
    }
    let mut tensor = Vec::new();
    varint_field(&mut tensor, 1, element_type);
    bytes_field(&mut tensor, 2, &dims);
    let mut kind = Vec::new();
    bytes_field(&mut kind, 1, &tensor);
    let mut info = Vec::new();
    bytes_field(&mut info, 1, name.as_bytes());
    bytes_field(&mut info, 2, &kind);
    info
}

/// `NodeProto`.
pub fn node(op: &str, inputs: &[&str], outputs: &[&str]) -> Vec<u8> {
    let mut node = Vec::new();
    for input in inputs {
        bytes_field(&mut node, 1, input.as_bytes());
    }
    for output in outputs {
        bytes_field(&mut node, 2, output.as_bytes());
    }
    bytes_field(&mut node, 4, op.as_bytes());
    node
}

/// How a scalar initializer holds its value.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Storage {
    /// In `raw_data`, as ONNX Runtime's quantizer writes it.
    Raw,
    /// In the typed fields `float_data` and `int32_data`, packed.
    Typed,
    /// In the typed fields, one element per field (not packed).
    TypedUnpacked,
}

/// `TensorProto` of a 32-bit float scalar.
pub fn float_scalar(name: &str, value: f32, storage: Storage) -> Vec<u8> {
    let mut tensor = Vec::new();
    varint_field(&mut tensor, 2, FLOAT);
    bytes_field(&mut tensor, 8, name.as_bytes());
    match storage {
        Storage::Raw => bytes_field(&mut tensor, 9, &value.to_le_bytes()),
        Storage::Typed => bytes_field(&mut tensor, 4, &value.to_le_bytes()),
        Storage::TypedUnpacked => {
            varint(&mut tensor, 4 << 3 | 5);
            tensor.extend_from_slice(&value.to_le_bytes());
        }
    }
    tensor
}

/// `TensorProto` of an 8-bit scalar (`element_type` [`UINT8`] or [`INT8`]).
pub fn byte_scalar(name: &str, element_type: u64, value: i32, storage: Storage) -> Vec<u8> {
    let mut tensor = Vec::new();
    varint_field(&mut tensor, 2, element_type);
    bytes_field(&mut tensor, 8, name.as_bytes());
    match storage {
        Storage::Raw => bytes_field(&mut tensor, 9, &[value as u8]),
        Storage::Typed => {
            let mut packed = Vec::new();
            varint(&mut packed, value as i64 as u64);
            bytes_field(&mut tensor, 5, &packed);
        }
        Storage::TypedUnpacked => varint_field(&mut tensor, 5, value as i64 as u64),
    }
    tensor
}

/// `TensorProto` of a float vector in `raw_data`: the weights that make a model large.
pub fn float_weights(name: &str, values: usize, seed: u8) -> Vec<u8> {
    let mut tensor = Vec::new();
    varint_field(&mut tensor, 1, values as u64);
    varint_field(&mut tensor, 2, FLOAT);
    bytes_field(&mut tensor, 8, name.as_bytes());
    let raw: Vec<u8> = (0..values * 4)
        .map(|at| (at as u8).wrapping_mul(31).wrapping_add(seed))
        .collect();
    bytes_field(&mut tensor, 9, &raw);
    tensor
}

/// A model file to be written by hand. The default is the 8-bit form of a tiny encoder:
/// input `x` float32 `[2, 3, 1, 8]`, output `e` float32 `[2, 4]`.
#[derive(Debug, Clone)]
pub struct Model {
    pub input_name: String,
    pub input_type: u64,
    pub input_shape: Vec<i64>,
    pub output_name: String,
    pub output_type: u64,
    pub output_shape: Vec<i64>,
    pub input_scale: f32,
    pub input_zero: i32,
    pub output_scale: f32,
    pub output_zero: i32,
    pub zero_type: u64,
    pub storage: Storage,
    /// Whether the input is quantized first and the output dequantized last.
    pub quantized: bool,
    /// Number of 32-bit weights.
    pub weights: usize,
    pub seed: u8,
    /// Nodes beside the encoder's own, each a few bytes: `Relu` nodes that read the
    /// tensor `h` (or the graph input, with `extra_read_input`) and write `z`.
    pub extra_nodes: usize,
    pub extra_read_input: bool,
    /// How many times the `graph` field is written into the model (a model has one).
    pub graphs: usize,
    /// Initializers (`TensorProto` bytes) written after the model's own.
    pub extra_initializers: Vec<Vec<u8>>,
}

impl Model {
    pub fn tiny() -> Self {
        Self {
            input_name: "x".into(),
            input_type: FLOAT,
            input_shape: vec![2, 3, 1, 8],
            output_name: "e".into(),
            output_type: FLOAT,
            output_shape: vec![2, 4],
            input_scale: 0.015_625,
            input_zero: 128,
            output_scale: 0.031_372_55,
            output_zero: 121,
            zero_type: UINT8,
            storage: Storage::Raw,
            quantized: true,
            weights: 64,
            seed: 0,
            extra_nodes: 0,
            extra_read_input: false,
            graphs: 1,
            extra_initializers: Vec::new(),
        }
    }

    pub fn bytes(&self) -> Vec<u8> {
        let (x, e) = (self.input_name.as_str(), self.output_name.as_str());
        let mut graph = Vec::new();
        let nodes = if self.quantized {
            vec![
                node("QuantizeLinear", &[x, "x_scale", "x_zero_point"], &["x_q"]),
                node(
                    "DequantizeLinear",
                    &["x_q", "x_scale", "x_zero_point"],
                    &["x_dq"],
                ),
                node("Conv", &["x_dq", "w"], &["h"]),
                node(
                    "QuantizeLinear",
                    &["h", "e_scale", "e_zero_point"],
                    &["e_q"],
                ),
                node(
                    "DequantizeLinear",
                    &["e_q", "e_scale", "e_zero_point"],
                    &[e],
                ),
            ]
        } else {
            vec![node("Conv", &[x, "w"], &[e])]
        };
        for one in &nodes {
            bytes_field(&mut graph, 1, one);
        }
        let extra = node(
            "Relu",
            &[if self.extra_read_input { x } else { "h" }],
            &["z"],
        );
        for _ in 0..self.extra_nodes {
            bytes_field(&mut graph, 1, &extra);
        }
        bytes_field(&mut graph, 2, b"tiny");
        let initializers = [
            float_scalar("x_scale", self.input_scale, self.storage),
            byte_scalar(
                "x_zero_point",
                self.zero_type,
                self.input_zero,
                self.storage,
            ),
            float_scalar("e_scale", self.output_scale, self.storage),
            byte_scalar(
                "e_zero_point",
                self.zero_type,
                self.output_zero,
                self.storage,
            ),
            float_weights("w", self.weights, self.seed),
        ];
        for one in initializers.iter().chain(&self.extra_initializers) {
            bytes_field(&mut graph, 5, one);
        }
        bytes_field(
            &mut graph,
            11,
            &value_info(x, self.input_type, &self.input_shape),
        );
        bytes_field(
            &mut graph,
            12,
            &value_info(e, self.output_type, &self.output_shape),
        );

        let mut opset = Vec::new();
        varint_field(&mut opset, 2, 17);
        let mut model = Vec::new();
        varint_field(&mut model, 1, 8);
        bytes_field(&mut model, 2, b"l2d-test");
        for _ in 0..self.graphs {
            bytes_field(&mut model, 7, &graph);
        }
        bytes_field(&mut model, 8, &opset);
        model
    }
}
