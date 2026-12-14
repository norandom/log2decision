//! Opens the quantized input or output of a graph by removing its boundary nodes.
//! Updates the graph tensors to describe the bytes adjacent to those nodes.

use std::collections::HashSet;

use l2d_core::L2dError;

use super::graph_records::{info_of_graph, parse_node, parse_value_info, value_info_bytes};
use super::{
    ELEMENT_INT8, ELEMENT_UINT8, GRAPH_INPUT, GRAPH_NODE, GRAPH_OUTPUT, GRAPH_VALUE_INFO, NodeInfo,
    QuantizedEnds, TensorInfo, ends, graph_of, put_bytes_field, refused, split, with_graph,
};

/// The same graph without the `QuantizeLinear` node that reads its input and/or the
/// `DequantizeLinear` node that produces its output. The graph input then is the tensor
/// of bytes that node produced (same shape, the element type of its zero point), and the
/// output the tensor of bytes that node read. Whoever feeds such a model must quantize
/// as the removed node did, `q = saturate(round_half_even(x / scale) + zero_point)`, and
/// whoever reads it must compute `e = (q - zero_point) * scale`; the scales and zero
/// points stay in the file (the neighbouring nodes use them).
pub fn with_quantized_ends(model: &[u8], open: QuantizedEnds) -> Result<Vec<u8>, L2dError> {
    ends_edit(model, open).map_err(refused)
}

fn ends_edit(model: &[u8], open: QuantizedEnds) -> Result<Vec<u8>, String> {
    let graph = graph_of(model)?;
    let info = info_of_graph(graph)?;
    let (input, output) = ends(&info)?;
    let element_type_of = |zero_point: Option<&String>| -> Result<i64, String> {
        let name = zero_point.ok_or("a quantize node without a zero point")?;
        let stored = info
            .initializers
            .iter()
            .find(|tensor| tensor.name == *name)
            .ok_or(format!("the zero point `{name}` is not stored in the file"))?;
        match stored.element_type {
            ELEMENT_UINT8 | ELEMENT_INT8 => Ok(stored.element_type),
            other => Err(format!(
                "the zero point `{name}` has element type {other}, not 8-bit"
            )),
        }
    };

    // The node to remove at each end, and the tensor that takes the end's place.
    let mut removed: Vec<&NodeInfo> = Vec::new();
    let mut new_input = None;
    let mut new_output = None;
    if open.input {
        let readers = info.readers(&input.name);
        let [quantize] = readers.as_slice() else {
            return Err(format!(
                "the input `{}` is read by {} nodes, not by one QuantizeLinear",
                input.name,
                readers.len()
            ));
        };
        if quantize.op != "QuantizeLinear" || quantize.outputs.len() != 1 {
            return Err(format!(
                "the input `{}` is read by a {} node, not by a QuantizeLinear",
                input.name, quantize.op
            ));
        }
        new_input = Some(TensorInfo {
            name: quantize.outputs[0].clone(),
            element_type: element_type_of(quantize.inputs.get(2))?,
            shape: input.shape.clone(),
        });
        removed.push(quantize);
    }
    if open.output {
        let dequantize = info
            .producer(&output.name)
            .filter(|node| node.op == "DequantizeLinear")
            .ok_or(format!(
                "the output `{}` is not produced by a DequantizeLinear",
                output.name
            ))?;
        let source = dequantize
            .inputs
            .first()
            .ok_or("a DequantizeLinear without an input")?;
        if info.readers(source).len() != 1 {
            return Err(format!(
                "the tensor `{source}` is read by more than the output's DequantizeLinear"
            ));
        }
        new_output = Some(TensorInfo {
            name: source.clone(),
            element_type: element_type_of(dequantize.inputs.get(2))?,
            shape: output.shape.clone(),
        });
        removed.push(dequantize);
    }
    let now_ends: HashSet<&str> = [&new_input, &new_output]
        .into_iter()
        .flatten()
        .map(|tensor| tensor.name.as_str())
        .collect();

    let mut out = Vec::with_capacity(graph.len());
    for field in split(graph, "the graph")? {
        if field.wire != 2 {
            out.extend_from_slice(field.raw);
            continue;
        }
        match field.number {
            GRAPH_NODE => {
                let node = parse_node(field.payload)?;
                if !removed.iter().any(|gone| **gone == node) {
                    out.extend_from_slice(field.raw);
                }
            }
            GRAPH_INPUT => match &new_input {
                Some(tensor) if parse_value_info(field.payload)?.name == input.name => {
                    put_bytes_field(&mut out, GRAPH_INPUT, &value_info_bytes(tensor));
                }
                _ => out.extend_from_slice(field.raw),
            },
            GRAPH_OUTPUT => match &new_output {
                Some(tensor) => {
                    put_bytes_field(&mut out, GRAPH_OUTPUT, &value_info_bytes(tensor));
                }
                None => out.extend_from_slice(field.raw),
            },
            // A tensor that is now an input or the output is declared there, once.
            GRAPH_VALUE_INFO
                if now_ends.contains(parse_value_info(field.payload)?.name.as_str()) => {}
            _ => out.extend_from_slice(field.raw),
        }
    }
    with_graph(model, &out)
}
