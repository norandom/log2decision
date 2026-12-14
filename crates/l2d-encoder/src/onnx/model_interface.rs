//! Validates the input and output of float and 8-bit encoder models.
//! Follows the boundary nodes and checks the scalar quantization parameters.

use l2d_core::L2dError;

use super::{
    FLOAT32, Initializer, MAX_TENSOR_NAME_BYTES, ModelInterface, Node, ONNX_FLOAT, ONNX_INT8,
    ONNX_UINT8, QuantSpec, Tally, TensorSpec, Wire, clipped, element_type_name, fields, graph_of,
    graph_tensors,
};

impl ModelInterface {
    /// Reads the interface from the bytes of a model file. Bytes that are not such a
    /// model (see the module documentation) are [`L2dError::Refused`] with the reason.
    pub fn from_onnx(bytes: &[u8]) -> Result<Self, L2dError> {
        Self::read(bytes).map_err(|reason| L2dError::Refused {
            reason: format!("the model is not usable as an 8-bit encoder model: {reason}"),
        })
    }

    /// As [`ModelInterface::from_onnx`], with the bare reason for the caller to place.
    pub(crate) fn read(bytes: &[u8]) -> Result<Self, String> {
        let graph = graph_of(bytes)?;
        let (input, output) = graph_tensors(graph)?;

        // The nodes, one at a time: who reads the input, who produces the output.
        let mut readers = Tally::default();
        let mut writers = Tally::default();
        for field in fields(graph, "the graph") {
            if let (1, Wire::Bytes(node)) = field? {
                let node = Node::parse(node, input.name, output.name)?;
                if node.reads {
                    readers.add(node);
                }
                if node.writes {
                    writers.add(node);
                }
            }
        }
        let quantize = match readers.only {
            Some(node) if node.op == "QuantizeLinear" && node.inputs[0] == input.name => node,
            _ => {
                return Err(format!(
                    "the input `{}` must be read by exactly one node, a QuantizeLinear, as in \
                     the 8-bit QDQ form; it is read by {} node(s) ({})",
                    input.name,
                    readers.count,
                    readers.listed()
                ));
            }
        };
        let dequantize = match writers.only {
            Some(node) if node.op == "DequantizeLinear" => node,
            _ => {
                return Err(format!(
                    "the output `{}` must be produced by exactly one node, a DequantizeLinear, \
                     as in the 8-bit QDQ form; it is produced by {} node(s) ({})",
                    output.name,
                    writers.count,
                    writers.listed()
                ));
            }
        };

        // The four scalars of the two nodes, found by name among the initializers.
        let wanted = [
            quantize.inputs[1],
            quantize.inputs[2],
            dequantize.inputs[1],
            dequantize.inputs[2],
        ];
        let mut found: [Option<Initializer<'_>>; 4] = [None, None, None, None];
        for field in fields(graph, "the graph") {
            if let (5, Wire::Bytes(tensor)) = field? {
                let (name, initializer) = Initializer::parse(tensor)?;
                // An initializer without a name cannot be meant by a node (an absent
                // node input is the empty name); it is passed over here as in the pass
                // over the graph inputs.
                if name.is_empty() {
                    continue;
                }
                for (slot, wanted) in found.iter_mut().zip(wanted) {
                    if wanted == name {
                        // Protobuf would let the last of two win; which one a runtime
                        // takes is not ours to guess.
                        if slot.is_some() {
                            return Err(format!(
                                "the initializer `{}`, a scale or zero point of the input or \
                                 the output, is defined more than once",
                                clipped(name)
                            ));
                        }
                        *slot = Some(initializer.clone());
                    }
                }
            }
        }
        let [in_scale, in_zero, out_scale, out_zero] = found;
        let input_quantization = QuantSpec::of(
            &quantize,
            quantize.output,
            in_scale.as_ref(),
            in_zero.as_ref(),
        )?;
        let output_quantization = QuantSpec::of(
            &dequantize,
            dequantize.inputs[0],
            out_scale.as_ref(),
            out_zero.as_ref(),
        )?;
        Ok(Self {
            input: input.spec()?,
            output: output.spec()?,
            input_quantization,
            output_quantization,
        })
    }
}

/// The one input and the one output of a float model file, to hold it to its 8-bit
/// model. What tells a float model from an 8-bit one here: no `QuantizeLinear` node
/// reads its input and no `DequantizeLinear` node produces its output. A file where one
/// does (the 8-bit model given a second time, for example) is refused.
pub(crate) fn float_tensors(bytes: &[u8]) -> Result<(TensorSpec, TensorSpec), String> {
    let graph = graph_of(bytes)?;
    let (input, output) = graph_tensors(graph)?;
    for field in fields(graph, "the graph") {
        if let (1, Wire::Bytes(node)) = field? {
            let node = Node::parse(node, input.name, output.name)?;
            if node.reads && node.op == "QuantizeLinear" {
                return Err(format!(
                    "its input `{}` is read by a QuantizeLinear node: this is a quantized \
                     model, not a float model",
                    clipped(input.name)
                ));
            }
            if node.writes && node.op == "DequantizeLinear" {
                return Err(format!(
                    "its output `{}` is produced by a DequantizeLinear node: this is a \
                     quantized model, not a float model",
                    clipped(output.name)
                ));
            }
        }
    }
    Ok((input.spec()?, output.spec()?))
}

impl QuantSpec {
    /// The scale and zero point of a `QuantizeLinear` or `DequantizeLinear` node: its
    /// second and third input, both scalar initializers.
    fn of(
        node: &Node<'_>,
        tensor: &str,
        scale: Option<&Initializer<'_>>,
        zero: Option<&Initializer<'_>>,
    ) -> Result<Self, String> {
        if tensor.is_empty() {
            return Err(format!("a {} node names no quantized tensor", node.op));
        }
        if tensor.len() > MAX_TENSOR_NAME_BYTES {
            return Err(format!(
                "the quantized tensor of a {} node has a name of {} bytes, more than \
                 {MAX_TENSOR_NAME_BYTES}",
                node.op,
                tensor.len()
            ));
        }
        let what = format!("the {} node at `{tensor}`", node.op);
        fn scalar<'i, 'a>(
            what: &str,
            name: &str,
            role: &str,
            found: Option<&'i Initializer<'a>>,
        ) -> Result<&'i Initializer<'a>, String> {
            if name.is_empty() {
                return Err(format!("{what} has no {role}"));
            }
            let name = clipped(name);
            let found = found.ok_or_else(|| {
                format!("{what}: its {role} `{name}` is not an initializer of the graph")
            })?;
            if found.external {
                return Err(format!(
                    "{what}: its {role} `{name}` is stored outside the model file"
                ));
            }
            if found.elements != Some(1) {
                return Err(format!(
                    "{what}: its {role} `{name}` is not a scalar (the quantization must be per \
                     tensor)"
                ));
            }
            Ok(found)
        }

        let scale = scalar(&what, node.inputs[1], "scale", scale)?;
        if scale.data_type != ONNX_FLOAT {
            return Err(format!(
                "{what}: its scale has the element type {}, not {FLOAT32}",
                element_type_name(scale.data_type)
            ));
        }
        let scale = match (scale.raw, scale.first_float) {
            (Some(raw), _) => <[u8; 4]>::try_from(raw).ok().map(f32::from_le_bytes),
            (None, first) => first,
        }
        .ok_or_else(|| format!("{what}: its scale holds no 32-bit value"))?;
        if !(scale.is_finite() && scale > 0.0) {
            return Err(format!(
                "{what}: its scale is {scale}, not a positive finite number"
            ));
        }

        let zero = scalar(&what, node.inputs[2], "zero point", zero)?;
        let signed = match zero.data_type {
            ONNX_UINT8 => false,
            ONNX_INT8 => true,
            other => {
                return Err(format!(
                    "{what}: its zero point has the element type {}, not uint8 or int8",
                    element_type_name(other)
                ));
            }
        };
        let zero_point = match (zero.raw, zero.first_int) {
            (Some([byte]), _) if signed => Some(i64::from(*byte as i8)),
            (Some([byte]), _) => Some(i64::from(*byte)),
            (Some(_), _) => None,
            (None, first) => first,
        }
        .ok_or_else(|| format!("{what}: its zero point holds no 8-bit value"))?;
        let range = if signed { -128..=127 } else { 0..=255 };
        if !range.contains(&zero_point) {
            return Err(format!(
                "{what}: its zero point {zero_point} is outside the range of {}",
                element_type_name(zero.data_type)
            ));
        }
        Ok(Self {
            tensor: tensor.to_string(),
            element_type: element_type_name(zero.data_type),
            scale,
            zero_point: zero_point as i32,
        })
    }
}
