//! Rewrites the first dimension of tensors that carry the graph batch.
//! Checks the graph layout and the operators whose outputs carry that dimension.

use l2d_core::L2dError;

use super::graph_records::{
    info_of_graph, int_attribute, parse_node, parse_value_info, value_info_bytes,
};
use super::{
    BATCH_FREE_OPERATORS, GRAPH_INPUT, GRAPH_NODE, GRAPH_OUTPUT, GRAPH_VALUE_INFO, batch_tensors,
    ends, graph_of, put_bytes_field, refused, split, with_graph,
};

/// The same graph for a batch of `batch` texts: the first dimension of the input, of the
/// output and of every inner tensor that carries the batch is rewritten, and a recorded
/// shape of a tensor that no node produces is dropped. Weights, nodes and everything
/// else are copied byte for byte.
///
/// Refused unless the edit is mechanical: one input and one output with fixed shapes and
/// the same first dimension, only operators of [`BATCH_FREE_OPERATORS`], and every
/// `Flatten` at axis 1 (which keeps the batch apart whatever its size).
pub fn with_batch(model: &[u8], batch: u32) -> Result<Vec<u8>, L2dError> {
    batch_edit(model, batch).map_err(refused)
}

fn batch_edit(model: &[u8], batch: u32) -> Result<Vec<u8>, String> {
    if batch == 0 {
        return Err("a batch holds at least one text".into());
    }
    let graph = graph_of(model)?;
    let info = info_of_graph(graph)?;
    let (input, output) = ends(&info)?;
    let old = input.shape[0];
    if output.shape[0] != old {
        return Err(format!(
            "the first dimension of the input ({old}) and of the output ({}) differ: it is \
             not a batch",
            output.shape[0]
        ));
    }
    let fields = split(graph, "the graph")?;
    for field in &fields {
        if field.number != GRAPH_NODE || field.wire != 2 {
            continue;
        }
        let node = parse_node(field.payload)?;
        if !BATCH_FREE_OPERATORS.contains(&node.op.as_str()) {
            return Err(format!(
                "the operator `{}` (node `{}`) is not known to keep the batch apart; the \
                 known ones are {}",
                node.op,
                node.name,
                BATCH_FREE_OPERATORS.join(", ")
            ));
        }
        if node.op == "Flatten" {
            let axis = int_attribute(field.payload, "axis")?.unwrap_or(1);
            if axis != 1 {
                return Err(format!(
                    "the Flatten node `{}` has axis {axis}: only axis 1 keeps the batch apart",
                    node.name
                ));
            }
        }
    }
    let carrying = batch_tensors(&info, &input.name);
    if !carrying.contains(&output.name) {
        return Err(format!(
            "the output `{}` is not reached from the input through first inputs",
            output.name
        ));
    }
    let mut out = Vec::with_capacity(graph.len());
    for field in &fields {
        let declares = matches!(field.number, GRAPH_INPUT | GRAPH_OUTPUT | GRAPH_VALUE_INFO)
            && field.wire == 2;
        if !declares {
            out.extend_from_slice(field.raw);
            continue;
        }
        let mut tensor = parse_value_info(field.payload)?;
        // A record of a tensor no node produces is left over from an earlier rewrite of
        // the graph (the quantizer folds each Relu into its Conv and keeps the record of
        // the Conv's old output). It would state the old batch; it is dropped.
        if field.number == GRAPH_VALUE_INFO && info.producer(&tensor.name).is_none() {
            continue;
        }
        if !carrying.contains(&tensor.name) {
            out.extend_from_slice(field.raw);
            continue;
        }
        if tensor.shape.first() != Some(&old) || tensor.shape.iter().any(|dim| *dim <= 0) {
            return Err(format!(
                "the tensor `{}` carries the batch but its recorded shape is {:?}, not \
                 [{old}, ...]",
                tensor.name, tensor.shape
            ));
        }
        tensor.shape[0] = i64::from(batch);
        put_bytes_field(&mut out, field.number, &value_info_bytes(&tensor));
    }
    with_graph(model, &out)
}
