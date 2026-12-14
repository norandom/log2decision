//! Rewrites a batch encoder to process independent texts along image height.
//! Checks row isolation and adjusts pooling, projection, and tensor dimensions.

use std::collections::HashMap;

use l2d_core::L2dError;

use super::graph_records::{
    float_attribute, info_of_graph, int_attribute, ints_attribute, ints_attribute_of, node_bytes,
    parse_initializer, parse_node, parse_value_info, stored_value, string_attribute,
    value_info_bytes, with_dims,
};
use super::{
    BATCH_FREE_OPERATORS, GRAPH_INITIALIZER, GRAPH_INPUT, GRAPH_NODE, GRAPH_OUTPUT,
    GRAPH_VALUE_INFO, NodeInfo, TensorInfo, batch_tensors, ends, graph_of, put_bytes_field,
    refused, split, with_graph,
};

/// The same encoder with its texts laid along the height of one image instead of along
/// the batch: input `[1, channels, rows, length]`, output `[1, dimension, rows, 1]`.
/// Every convolution of the encoder has a kernel of height 1, so the texts stay apart;
/// what pooled and projected per batch row is rewritten to do so per image row:
///
/// - `GlobalAveragePool` becomes `AveragePool` with the kernel `[1, pooled length]`;
/// - `Flatten`, and the quantize pair behind it, is removed (nothing is left to flatten);
/// - `Gemm` (`y = x W^T + b`) becomes a `Conv` with a 1 x 1 kernel: its stored weight
///   keeps its bytes and gets the dimensions `[out, in, 1, 1]`.
///
/// The arithmetic of each text is that of the original graph. Whoever feeds the model
/// writes `x[0, c, n, t]` for text `n`, and reads `e[0, d, n, 0]`.
///
/// Refused unless the rewrite is known to compute the same for every text:
///
/// - only operators of [`BATCH_FREE_OPERATORS`];
/// - every `Conv` keeps the rows of an image apart: its stored weight is
///   `[out, in, 1, width]`, and along the height it has no padding, stride 1 and
///   dilation 1, with `auto_pad` absent or `NOTSET`;
/// - a quantize node on the path of the texts has one scale, or one per channel;
/// - one `GlobalAveragePool` whose input `[batch, channels, 1, length]` the file
///   records, one `Flatten` at axis 1 that reads the pool's output (directly or through
///   a quantize pair), one `Gemm` that reads the flattened tensor;
/// - a quantize pair behind `Flatten` has the scale and zero point of the pair before
///   it (it is removed with `Flatten`);
/// - the `Gemm` is `y = x W^T + b` (`transB = 1`, `transA = 0`, `alpha = beta = 1`)
///   with a stored weight `[out, in]` and a stored bias `[out]`.
pub fn with_rows_as_height(model: &[u8], rows: u32) -> Result<Vec<u8>, L2dError> {
    height_edit(model, rows).map_err(refused)
}

/// Why a convolution would not keep the rows of an image apart, if it would not: its
/// kernel must have height 1, with no padding, stride or dilation along the height.
fn conv_mixes_rows(node: &[u8], weight_dims: Option<&[i64]>) -> Result<Option<String>, String> {
    match weight_dims {
        Some([_, _, 1, _]) => {}
        other => {
            return Ok(Some(format!(
                "its stored weight has the dimensions {other:?}, not [out, in, 1, width]"
            )));
        }
    }
    let list = |name: &str| ints_attribute_of(node, name);
    if let Some(kernel) = list("kernel_shape")?
        && kernel.first() != Some(&1)
    {
        return Ok(Some(format!("its kernel_shape is {kernel:?}")));
    }
    if let Some(pads) = list("pads")?
        && (pads.len() != 4 || pads[0] != 0 || pads[2] != 0)
    {
        return Ok(Some(format!("its pads are {pads:?}")));
    }
    if let Some(strides) = list("strides")?
        && (strides.len() != 2 || strides[0] != 1)
    {
        return Ok(Some(format!("its strides are {strides:?}")));
    }
    if let Some(dilations) = list("dilations")?
        && (dilations.len() != 2 || dilations[0] != 1)
    {
        return Ok(Some(format!("its dilations are {dilations:?}")));
    }
    if let Some(auto_pad) = string_attribute(node, "auto_pad")?
        && auto_pad != "NOTSET"
    {
        return Ok(Some(format!("its auto_pad is `{auto_pad}`")));
    }
    Ok(None)
}

fn height_edit(model: &[u8], rows: u32) -> Result<Vec<u8>, String> {
    if rows == 0 {
        return Err("an image holds at least one text".into());
    }
    let graph = graph_of(model)?;
    let info = info_of_graph(graph)?;
    let (input, output) = ends(&info)?;
    if input.shape.len() != 4 || input.shape[2] != 1 || output.shape.len() != 2 {
        return Err(format!(
            "the input must be [batch, channels, 1, length] and the output [batch, \
             dimension]; they are {:?} and {:?}",
            input.shape, output.shape
        ));
    }
    let fields = split(graph, "the graph")?;
    // The stored tensors by name: their dimensions and their values.
    let mut stored: HashMap<String, (Vec<i64>, &[u8])> = HashMap::new();
    for field in &fields {
        if field.number == GRAPH_INITIALIZER && field.wire == 2 {
            let tensor = parse_initializer(field.payload)?;
            stored.insert(tensor.name, (tensor.shape, field.payload));
        }
    }
    // The stored tensor behind a node input: the input itself, or what the
    // DequantizeLinear that produces it reads.
    let stored_behind = |name: &str, what: &str| -> Result<String, String> {
        let source = match info.producer(name) {
            Some(node) if node.op == "DequantizeLinear" => {
                node.inputs.first().cloned().unwrap_or_default()
            }
            Some(node) => return Err(format!("{what} is produced by a {} node", node.op)),
            None => name.to_string(),
        };
        if stored.contains_key(&source) {
            Ok(source)
        } else {
            Err(format!("{what} `{source}` is not stored in the file"))
        }
    };
    // Whether two stored tensors hold the same type, dimensions and values.
    let same_stored = |a: Option<&String>, b: Option<&String>| -> Result<bool, String> {
        let (Some(a), Some(b)) = (a, b) else {
            return Ok(false);
        };
        if a == b {
            return Ok(true);
        }
        match (stored.get(a), stored.get(b)) {
            (Some((_, a)), Some((_, b))) => Ok(stored_value(a)? == stored_value(b)?),
            _ => Ok(false),
        }
    };
    let only = |op: &str| -> Result<&NodeInfo, String> {
        let found: Vec<&NodeInfo> = info.nodes.iter().filter(|node| node.op == op).collect();
        match found.as_slice() {
            [node] => Ok(*node),
            _ => Err(format!(
                "the graph must hold one {op} node, it holds {}",
                found.len()
            )),
        }
    };
    let first = |names: &'_ [String], what: &str| -> Result<String, String> {
        names.first().cloned().ok_or(format!("{what} is missing"))
    };
    let pool = only("GlobalAveragePool")?;
    let flatten = only("Flatten")?;
    let gemm = only("Gemm")?;
    let pool_input = first(&pool.inputs, "the pool's input")?;
    let pool_output = first(&pool.outputs, "the pool's output")?;
    let flatten_input = first(&flatten.inputs, "the Flatten node's input")?;
    let flatten_output = first(&flatten.outputs, "the Flatten node's output")?;

    // The length the pool averages over: the recorded shape of the nearest tensor
    // before it (a quantize pair in between keeps the shape). The walk goes through
    // quantize nodes only and ends after as many steps as the graph has nodes.
    let mut at = pool_input;
    let mut pooled_length = None;
    for _ in 0..=info.nodes.len() {
        if let Some(known) = info.value_info.iter().find(|tensor| tensor.name == at) {
            match known.shape.as_slice() {
                [_, _, 1, length] if *length > 0 => pooled_length = Some(*length),
                other => return Err(format!("the pool's input has the shape {other:?}")),
            }
            break;
        }
        match info
            .producer(&at)
            .filter(|node| matches!(node.op.as_str(), "QuantizeLinear" | "DequantizeLinear"))
            .and_then(|node| node.inputs.first())
        {
            Some(before) => at = before.clone(),
            None => break,
        }
    }
    let pooled_length = pooled_length.ok_or("the file records no shape for the pool's input")?;

    // Flatten must read the pool's output, directly or through a quantize pair: then
    // what it flattens is `[batch, channels, 1, 1]`, and removing it changes nothing.
    let mut at = flatten_input.clone();
    let mut before_flatten: Vec<&NodeInfo> = Vec::new();
    while at != pool_output {
        let producer = info
            .producer(&at)
            .filter(|node| matches!(node.op.as_str(), "QuantizeLinear" | "DequantizeLinear"))
            .filter(|_| before_flatten.len() < 2)
            .ok_or("the Flatten node does not read the pool's output")?;
        before_flatten.push(producer);
        at = first(&producer.inputs, "a quantize node's input")?;
    }

    // Flatten goes, with the quantize pair behind it when there is one. That pair
    // requantizes what the pair before Flatten already quantized; it may only be
    // removed when it does so with the same scale and zero point.
    let mut removed: Vec<&NodeInfo> = vec![flatten];
    let mut renamed = (flatten_output.clone(), flatten_input);
    if let [quantize] = info.readers(&flatten_output).as_slice()
        && quantize.op == "QuantizeLinear"
        && let Some(quantized) = quantize.outputs.first()
        && let [dequantize] = info.readers(quantized).as_slice()
        && dequantize.op == "DequantizeLinear"
    {
        let before = before_flatten
            .first()
            .filter(|node| node.op == "DequantizeLinear")
            .ok_or(
                "a quantize pair follows the Flatten node and none precedes it: removing it \
                 would change the arithmetic",
            )?;
        for at in 1..=2 {
            let (was, behind, back) = (
                before.inputs.get(at),
                quantize.inputs.get(at),
                dequantize.inputs.get(at),
            );
            if !same_stored(was, behind)? || !same_stored(behind, back)? {
                return Err(format!(
                    "the quantize pair behind the Flatten node has another {} than the pair \
                     before it ({was:?}, {behind:?}, {back:?}): removing it would change the \
                     arithmetic",
                    if at == 1 { "scale" } else { "zero point" }
                ));
            }
        }
        removed.extend([*quantize, *dequantize]);
        renamed.0 = first(&dequantize.outputs, "a DequantizeLinear node's output")?;
    }
    if gemm.inputs.first() != Some(&renamed.0) || gemm.inputs.len() != 3 {
        return Err(
            "the Gemm node does not read the flattened tensor with a weight and a bias".into(),
        );
    }
    let weight = stored_behind(&gemm.inputs[1], "the Gemm's weight")?;
    let weight_dims = stored[&weight].0.clone();
    let [out_features, in_features] = weight_dims.as_slice() else {
        return Err(format!(
            "the Gemm's weight has the dimensions {weight_dims:?}"
        ));
    };
    // A convolution's bias is one value per output channel.
    let bias = stored_behind(&gemm.inputs[2], "the Gemm's bias")?;
    if stored[&bias].0 != [*out_features] {
        return Err(format!(
            "the Gemm's bias has the dimensions {:?}, not [{out_features}]: it cannot be the \
             bias of a convolution",
            stored[&bias].0
        ));
    }
    // The tensors that carry the texts: a quantize node on that path must not have one
    // scale per text.
    let carrying = batch_tensors(&info, &input.name);

    let mut out = Vec::with_capacity(graph.len());
    for field in &fields {
        if field.wire != 2 {
            out.extend_from_slice(field.raw);
            continue;
        }
        match field.number {
            GRAPH_NODE => {
                let node = parse_node(field.payload)?;
                if !BATCH_FREE_OPERATORS.contains(&node.op.as_str()) {
                    return Err(format!("the operator `{}` is not the encoder's", node.op));
                }
                if removed.iter().any(|gone| **gone == node) {
                    if node.op == "Flatten"
                        && int_attribute(field.payload, "axis")?.unwrap_or(1) != 1
                    {
                        return Err("the Flatten node is not at axis 1".into());
                    }
                    continue;
                }
                if node.op == "Conv" {
                    let dims = node
                        .inputs
                        .get(1)
                        .and_then(|weight| stored_behind(weight, "a weight").ok())
                        .map(|weight| stored[&weight].0.as_slice());
                    if let Some(why) = conv_mixes_rows(field.payload, dims)? {
                        return Err(format!(
                            "the Conv node `{}` would not keep the rows of an image apart: {why}",
                            node.name
                        ));
                    }
                }
                if matches!(node.op.as_str(), "QuantizeLinear" | "DequantizeLinear")
                    && node
                        .inputs
                        .first()
                        .is_some_and(|data| carrying.contains(data))
                {
                    let scalar = node
                        .inputs
                        .get(1)
                        .and_then(|scale| stored.get(scale))
                        .is_some_and(|(dims, _)| dims.iter().product::<i64>() == 1);
                    if !scalar && int_attribute(field.payload, "axis")?.unwrap_or(1) != 1 {
                        return Err(format!(
                            "the {} node `{}` has one scale per entry of an axis other than \
                             the channels",
                            node.op, node.name
                        ));
                    }
                }
                if node == *pool {
                    let pooled = NodeInfo {
                        op: "AveragePool".into(),
                        ..node
                    };
                    // The strides are ONNX's default, written out: the provider's
                    // compiler refuses an average pool without them.
                    let attributes = [
                        ints_attribute("kernel_shape", &[1, pooled_length]),
                        ints_attribute("strides", &[1, 1]),
                    ];
                    put_bytes_field(&mut out, GRAPH_NODE, &node_bytes(&pooled, &attributes));
                } else if node == *gemm {
                    let scaled = |name: &str| float_attribute(field.payload, name);
                    if int_attribute(field.payload, "transB")? != Some(1)
                        || int_attribute(field.payload, "transA")?.unwrap_or(0) != 0
                        || scaled("alpha")?.unwrap_or(1.0) != 1.0
                        || scaled("beta")?.unwrap_or(1.0) != 1.0
                    {
                        return Err("the Gemm node is not y = x W^T + b".into());
                    }
                    let mut conv = NodeInfo {
                        op: "Conv".into(),
                        ..node
                    };
                    conv.inputs[0] = renamed.1.clone();
                    put_bytes_field(&mut out, GRAPH_NODE, &node_bytes(&conv, &[]));
                } else {
                    out.extend_from_slice(field.raw);
                }
            }
            GRAPH_INITIALIZER if parse_initializer(field.payload)?.name == weight => {
                let dims = [*out_features, *in_features, 1, 1];
                put_bytes_field(
                    &mut out,
                    GRAPH_INITIALIZER,
                    &with_dims(field.payload, &dims)?,
                );
            }
            GRAPH_INPUT if parse_value_info(field.payload)?.name == input.name => {
                let tensor = TensorInfo {
                    shape: vec![1, input.shape[1], i64::from(rows), input.shape[3]],
                    ..input.clone()
                };
                put_bytes_field(&mut out, GRAPH_INPUT, &value_info_bytes(&tensor));
            }
            GRAPH_OUTPUT => {
                let tensor = TensorInfo {
                    shape: vec![1, output.shape[1], i64::from(rows), 1],
                    ..output.clone()
                };
                put_bytes_field(&mut out, GRAPH_OUTPUT, &value_info_bytes(&tensor));
            }
            // Every recorded inner shape is the batch layout's; the runtime infers anew.
            GRAPH_VALUE_INFO => {}
            _ => out.extend_from_slice(field.raw),
        }
    }
    with_graph(model, &out)
}
