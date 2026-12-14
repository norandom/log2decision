//! Reads and rewrites ONNX node, attribute, and tensor records.
//! Assembles a graph summary and exposes integer attributes by node name.

use std::collections::HashSet;

use l2d_core::L2dError;

use super::{
    GRAPH_INITIALIZER, GRAPH_INPUT, GRAPH_NODE, GRAPH_OUTPUT, GRAPH_VALUE_INFO, GraphInfo,
    NodeInfo, TensorInfo, graph_of, put_bytes_field, put_varint_field, read_varint, refused, split,
    text,
};

pub(super) fn parse_node(node: &[u8]) -> Result<NodeInfo, String> {
    let mut info = NodeInfo {
        name: String::new(),
        op: String::new(),
        inputs: Vec::new(),
        outputs: Vec::new(),
    };
    for field in split(node, "a node")? {
        if field.wire != 2 {
            continue;
        }
        match field.number {
            1 => info.inputs.push(text(field.payload, "a node input")?),
            2 => info.outputs.push(text(field.payload, "a node output")?),
            3 => info.name = text(field.payload, "a node name")?,
            4 => info.op = text(field.payload, "an operator name")?,
            _ => {}
        }
    }
    Ok(info)
}

/// The integer attribute `name` of a node, when it has one.
pub(super) fn int_attribute(node: &[u8], name: &str) -> Result<Option<i64>, String> {
    for field in split(node, "a node")? {
        if field.number != 5 || field.wire != 2 {
            continue;
        }
        let mut found_name = false;
        let mut value = None;
        for part in split(field.payload, "an attribute")? {
            match (part.number, part.wire) {
                (1, 2) => found_name = part.payload == name.as_bytes(),
                (3, 0) => value = Some(part.value as i64),
                _ => {}
            }
        }
        if found_name {
            return Ok(Some(value.unwrap_or(0)));
        }
    }
    Ok(None)
}

pub(super) fn parse_value_info(info: &[u8]) -> Result<TensorInfo, String> {
    let mut tensor = TensorInfo {
        name: String::new(),
        element_type: 0,
        shape: Vec::new(),
    };
    for field in split(info, "a tensor description")? {
        match (field.number, field.wire) {
            (1, 2) => tensor.name = text(field.payload, "a tensor name")?,
            (2, 2) => {
                for kind in split(field.payload, "a tensor type")? {
                    if kind.number != 1 || kind.wire != 2 {
                        continue;
                    }
                    for part in split(kind.payload, "a tensor type")? {
                        match (part.number, part.wire) {
                            (1, 0) => tensor.element_type = part.value as i64,
                            (2, 2) => {
                                for dim in split(part.payload, "a tensor shape")? {
                                    if dim.number != 1 || dim.wire != 2 {
                                        continue;
                                    }
                                    let mut size = -1i64;
                                    for value in split(dim.payload, "a dimension")? {
                                        if value.number == 1 && value.wire == 0 {
                                            size = value.value as i64;
                                        }
                                    }
                                    tensor.shape.push(size);
                                }
                            }
                            _ => {}
                        }
                    }
                }
            }
            _ => {}
        }
    }
    Ok(tensor)
}

pub(super) fn parse_initializer(tensor: &[u8]) -> Result<TensorInfo, String> {
    let mut info = TensorInfo {
        name: String::new(),
        element_type: 0,
        shape: Vec::new(),
    };
    for field in split(tensor, "a stored tensor")? {
        match (field.number, field.wire) {
            (1, 0) => info.shape.push(field.value as i64),
            // Packed dimensions.
            (1, 2) => {
                let mut at = 0usize;
                while at < field.payload.len() {
                    let value = read_varint(field.payload, &mut at)
                        .ok_or("a stored tensor's dimensions are cut short")?;
                    info.shape.push(value as i64);
                }
            }
            (2, 0) => info.element_type = field.value as i64,
            (8, 2) => info.name = text(field.payload, "a stored tensor's name")?,
            _ => {}
        }
    }
    Ok(info)
}

/// A `ValueInfoProto` of a tensor with a fixed shape.
pub(super) fn value_info_bytes(tensor: &TensorInfo) -> Vec<u8> {
    let mut shape = Vec::new();
    for dim in &tensor.shape {
        let mut dimension = Vec::new();
        put_varint_field(&mut dimension, 1, *dim as u64);
        put_bytes_field(&mut shape, 1, &dimension);
    }
    let mut tensor_type = Vec::new();
    put_varint_field(&mut tensor_type, 1, tensor.element_type as u64);
    put_bytes_field(&mut tensor_type, 2, &shape);
    let mut kind = Vec::new();
    put_bytes_field(&mut kind, 1, &tensor_type);
    let mut out = Vec::new();
    put_bytes_field(&mut out, 1, tensor.name.as_bytes());
    put_bytes_field(&mut out, 2, &kind);
    out
}

pub(super) fn info_of_graph(graph: &[u8]) -> Result<GraphInfo, String> {
    let mut info = GraphInfo {
        inputs: Vec::new(),
        outputs: Vec::new(),
        value_info: Vec::new(),
        nodes: Vec::new(),
        initializers: Vec::new(),
    };
    for field in split(graph, "the graph")? {
        if field.wire != 2 {
            continue;
        }
        match field.number {
            GRAPH_NODE => info.nodes.push(parse_node(field.payload)?),
            GRAPH_INITIALIZER => info.initializers.push(parse_initializer(field.payload)?),
            GRAPH_INPUT => info.inputs.push(parse_value_info(field.payload)?),
            GRAPH_OUTPUT => info.outputs.push(parse_value_info(field.payload)?),
            GRAPH_VALUE_INFO => info.value_info.push(parse_value_info(field.payload)?),
            _ => {}
        }
    }
    // Old exporters list initializers among the inputs: those are not inputs.
    let stored: HashSet<&str> = info
        .initializers
        .iter()
        .map(|tensor| tensor.name.as_str())
        .collect();
    info.inputs
        .retain(|input| !stored.contains(input.name.as_str()));
    Ok(info)
}

/// What the model file holds: its nodes in order, its inputs and outputs, the inner
/// tensors whose shapes it records, and its stored tensors.
pub fn graph_info(model: &[u8]) -> Result<GraphInfo, L2dError> {
    graph_of(model).and_then(info_of_graph).map_err(refused)
}

/// An attribute holding a list of integers.
pub(super) fn ints_attribute(name: &str, values: &[i64]) -> Vec<u8> {
    let mut attribute = Vec::new();
    put_bytes_field(&mut attribute, 1, name.as_bytes());
    for value in values {
        put_varint_field(&mut attribute, 8, *value as u64);
    }
    // AttributeProto.type = INTS.
    put_varint_field(&mut attribute, 20, 7);
    attribute
}

pub(super) fn node_bytes(node: &NodeInfo, attributes: &[Vec<u8>]) -> Vec<u8> {
    let mut out = Vec::new();
    for input in &node.inputs {
        put_bytes_field(&mut out, 1, input.as_bytes());
    }
    for output in &node.outputs {
        put_bytes_field(&mut out, 2, output.as_bytes());
    }
    put_bytes_field(&mut out, 3, node.name.as_bytes());
    put_bytes_field(&mut out, 4, node.op.as_bytes());
    for attribute in attributes {
        put_bytes_field(&mut out, 5, attribute);
    }
    out
}

/// A float attribute of a node, when it has one.
pub(super) fn float_attribute(node: &[u8], name: &str) -> Result<Option<f32>, String> {
    for field in split(node, "a node")? {
        if field.number != 5 || field.wire != 2 {
            continue;
        }
        let mut found_name = false;
        let mut value = None;
        for part in split(field.payload, "an attribute")? {
            match (part.number, part.wire) {
                (1, 2) => found_name = part.payload == name.as_bytes(),
                (2, 5) => {
                    let bytes: [u8; 4] = part.raw[part.raw.len() - 4..].try_into().unwrap();
                    value = Some(f32::from_le_bytes(bytes));
                }
                _ => {}
            }
        }
        if found_name {
            return Ok(Some(value.unwrap_or(0.0)));
        }
    }
    Ok(None)
}

/// A stored tensor with other dimensions and the same bytes.
pub(super) fn with_dims(tensor: &[u8], dims: &[i64]) -> Result<Vec<u8>, String> {
    let mut out = Vec::with_capacity(tensor.len() + 8);
    for dim in dims {
        put_varint_field(&mut out, 1, *dim as u64);
    }
    for field in split(tensor, "a stored tensor")? {
        if field.number != 1 {
            out.extend_from_slice(field.raw);
        }
    }
    Ok(out)
}

/// The `AttributeProto` named `name` of a node, when it has one.
fn attribute<'a>(node: &'a [u8], name: &str) -> Result<Option<&'a [u8]>, String> {
    for field in split(node, "a node")? {
        if field.number != 5 || field.wire != 2 {
            continue;
        }
        for part in split(field.payload, "an attribute")? {
            if part.number == 1 && part.wire == 2 && part.payload == name.as_bytes() {
                return Ok(Some(field.payload));
            }
        }
    }
    Ok(None)
}

/// The list of integers an attribute holds (`ints`, one per field or packed).
fn ints_of(attribute: &[u8]) -> Result<Vec<i64>, String> {
    let mut values = Vec::new();
    for part in split(attribute, "an attribute")? {
        match (part.number, part.wire) {
            (8, 0) => values.push(part.value as i64),
            (8, 2) => {
                let mut at = 0usize;
                while at < part.payload.len() {
                    let value = read_varint(part.payload, &mut at)
                        .ok_or("an attribute's integers are cut short")?;
                    values.push(value as i64);
                }
            }
            _ => {}
        }
    }
    Ok(values)
}

/// The integers of the attribute `name` of a node, when it has that attribute.
pub(super) fn ints_attribute_of(node: &[u8], name: &str) -> Result<Option<Vec<i64>>, String> {
    attribute(node, name)?.map(ints_of).transpose()
}

/// The text of the string attribute `name` of a node, when it has that attribute.
pub(super) fn string_attribute(node: &[u8], name: &str) -> Result<Option<String>, String> {
    let Some(attribute) = attribute(node, name)? else {
        return Ok(None);
    };
    for part in split(attribute, "an attribute")? {
        if part.number == 4 && part.wire == 2 {
            return text(part.payload, "a string attribute").map(Some);
        }
    }
    Ok(Some(String::new()))
}

/// The integers of the attribute `attribute` of the node named `node` (for example the
/// `kernel_shape` of a pool), `None` when the node has no such attribute. Refused when
/// the file holds no node of that name.
pub fn node_ints_attribute(
    model: &[u8],
    node: &str,
    attribute: &str,
) -> Result<Option<Vec<i64>>, L2dError> {
    let find = || -> Result<Option<Vec<i64>>, String> {
        for field in split(graph_of(model)?, "the graph")? {
            if field.number == GRAPH_NODE
                && field.wire == 2
                && parse_node(field.payload)?.name == node
            {
                return ints_attribute_of(field.payload, attribute);
            }
        }
        Err(format!("the graph holds no node named `{node}`"))
    };
    find().map_err(refused)
}

/// What a stored tensor holds besides its name: type, dimensions and values, as bytes.
pub(super) fn stored_value(tensor: &[u8]) -> Result<Vec<u8>, String> {
    let mut value = Vec::new();
    for field in split(tensor, "a stored tensor")? {
        // 8 is the name, 12 the documentation string.
        if field.number != 8 && field.number != 12 {
            value.extend_from_slice(field.raw);
        }
    }
    Ok(value)
}
