//! Makes an internal tensor the graph output.
//! Retains the nodes and initializers needed to produce that tensor.

use std::collections::{HashMap, HashSet};

use l2d_core::L2dError;

use super::graph_records::{info_of_graph, parse_initializer, parse_value_info, value_info_bytes};
use super::{
    GRAPH_INITIALIZER, GRAPH_NODE, GRAPH_OUTPUT, GRAPH_VALUE_INFO, TensorInfo, graph_of,
    put_bytes_field, refused, split, with_graph,
};

/// The graph up to the inner tensor `tensor`, which becomes the one output: the nodes it
/// does not depend on and the stored tensors only they read are left out. The tensor's
/// type and shape are taken from the file's own record of it (`value_info`), or from
/// `declared` when the file has none.
pub fn with_output_at(
    model: &[u8],
    tensor: &str,
    declared: Option<&TensorInfo>,
) -> Result<Vec<u8>, L2dError> {
    cut_edit(model, tensor, declared).map_err(refused)
}

fn cut_edit(model: &[u8], tensor: &str, declared: Option<&TensorInfo>) -> Result<Vec<u8>, String> {
    let graph = graph_of(model)?;
    let info = info_of_graph(graph)?;
    let new_output = match info.value_info.iter().find(|known| known.name == tensor) {
        Some(known) => known.clone(),
        None => declared
            .filter(|given| given.name == tensor)
            .cloned()
            .ok_or(format!(
                "the file records no type and shape for the tensor `{tensor}`, and none was \
                 given"
            ))?,
    };
    if new_output.shape.is_empty() || new_output.shape.iter().any(|dim| *dim <= 0) {
        return Err(format!(
            "the tensor `{tensor}` has no fixed shape ({:?})",
            new_output.shape
        ));
    }
    // The nodes the tensor depends on, found backwards from it.
    let producer_of: HashMap<&str, usize> = info
        .nodes
        .iter()
        .enumerate()
        .flat_map(|(index, node)| node.outputs.iter().map(move |name| (name.as_str(), index)))
        .collect();
    if !producer_of.contains_key(tensor) {
        return Err(format!("no node produces the tensor `{tensor}`"));
    }
    let mut kept = vec![false; info.nodes.len()];
    let mut wanted = vec![tensor];
    let mut read: HashSet<&str> = HashSet::new();
    while let Some(name) = wanted.pop() {
        if !read.insert(name) {
            continue;
        }
        if let Some(index) = producer_of.get(name) {
            kept[*index] = true;
            wanted.extend(info.nodes[*index].inputs.iter().map(String::as_str));
        }
    }
    let produced: HashSet<&str> = info
        .nodes
        .iter()
        .zip(&kept)
        .filter(|(_, keep)| **keep)
        .flat_map(|(node, _)| node.outputs.iter().map(String::as_str))
        .collect();

    let mut out = Vec::with_capacity(graph.len());
    let mut node_index = 0usize;
    let mut output_written = false;
    for field in split(graph, "the graph")? {
        if field.wire != 2 {
            out.extend_from_slice(field.raw);
            continue;
        }
        match field.number {
            GRAPH_NODE => {
                if kept[node_index] {
                    out.extend_from_slice(field.raw);
                }
                node_index += 1;
            }
            GRAPH_INITIALIZER => {
                if read.contains(parse_initializer(field.payload)?.name.as_str()) {
                    out.extend_from_slice(field.raw);
                }
            }
            GRAPH_OUTPUT => {
                if !output_written {
                    put_bytes_field(&mut out, GRAPH_OUTPUT, &value_info_bytes(&new_output));
                    output_written = true;
                }
            }
            GRAPH_VALUE_INFO => {
                let name = parse_value_info(field.payload)?.name;
                if name != tensor && produced.contains(name.as_str()) {
                    out.extend_from_slice(field.raw);
                }
            }
            _ => out.extend_from_slice(field.raw),
        }
    }
    if !output_written {
        put_bytes_field(&mut out, GRAPH_OUTPUT, &value_info_bytes(&new_output));
    }
    with_graph(model, &out)
}
