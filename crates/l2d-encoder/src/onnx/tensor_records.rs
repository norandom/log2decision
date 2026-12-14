//! Reads graph, tensor, and initializer records from the protobuf fields.
//! Bounds the recorded names and dimensions before returning tensor specifications.

use std::collections::HashSet;

use super::{
    Dim, Initializer, LISTED_NAMES, MAX_GRAPH_TENSORS, MAX_TENSOR_DIMS, MAX_TENSOR_NAME_BYTES,
    TensorSpec, ValueInfo, Wire, clipped, element_type_name, fields, listed, text, varint,
};

/// `ModelProto.graph` (field 7). Protobuf would merge a second `graph` field into the
/// first; a model file has one, and a file with two is refused rather than read as
/// either.
pub(super) fn graph_of(model: &[u8]) -> Result<&[u8], String> {
    let mut graph = None;
    for field in fields(model, "the model") {
        if let (7, Wire::Bytes(bytes)) = field? {
            if graph.is_some() {
                return Err("it holds more than one graph".into());
            }
            graph = Some(bytes);
        }
    }
    graph.ok_or_else(|| "it holds no graph: not an ONNX model file".to_string())
}

/// The one graph input that is not an initializer and the one graph output
/// (`GraphProto`: initializer 5, input 11, output 12).
pub(super) fn graph_tensors(graph: &[u8]) -> Result<(ValueInfo<'_>, ValueInfo<'_>), String> {
    let mut inputs: Vec<ValueInfo<'_>> = Vec::new();
    let mut outputs: Vec<ValueInfo<'_>> = Vec::new();
    for field in fields(graph, "the graph") {
        let (list, role, info) = match field? {
            (11, Wire::Bytes(info)) => (&mut inputs, "inputs", info),
            (12, Wire::Bytes(info)) => (&mut outputs, "outputs", info),
            _ => continue,
        };
        if list.len() == MAX_GRAPH_TENSORS {
            return Err(format!(
                "the graph lists more than {MAX_GRAPH_TENSORS} {role}; an encoder has one"
            ));
        }
        let info = ValueInfo::parse(info)?;
        // A tensor without a name cannot be fed, read or told from an absent node
        // input; it is refused, so that no pass has to give the empty name a meaning.
        if info.name.is_empty() {
            return Err(format!("one of the graph's {role} has no name"));
        }
        list.push(info);
    }
    // Old exporters list initializers among the inputs: those are not inputs. One
    // look-up per initializer, so the pass is linear in the file whatever the number of
    // initializers and of listed inputs.
    let listed_inputs: HashSet<&str> = inputs.iter().map(|input| input.name).collect();
    let mut initialized: HashSet<&str> = HashSet::new();
    for field in fields(graph, "the graph") {
        if let (5, Wire::Bytes(tensor)) = field? {
            let name = Initializer::name(tensor)?;
            if listed_inputs.contains(name) {
                initialized.insert(name);
            }
        }
    }
    let mut real = inputs
        .into_iter()
        .filter(|input| !initialized.contains(input.name));
    let (Some(input), None) = (real.next(), real.next()) else {
        let (names, count) = graph_tensor_names(graph, 11)?;
        return Err(format!(
            "the graph does not have exactly one input that is not an initializer (it lists \
             {count} inputs, initializers among them: {}); an encoder has one",
            listed(&names, count)
        ));
    };
    let mut outputs = outputs.into_iter();
    let (Some(output), None) = (outputs.next(), outputs.next()) else {
        let (names, count) = graph_tensor_names(graph, 12)?;
        return Err(format!(
            "the graph has {count} outputs ({}), an encoder has one",
            listed(&names, count)
        ));
    };
    Ok((input, output))
}

/// The first names of the graph's inputs (field 11) or outputs (field 12) and their
/// number, for a refusal.
fn graph_tensor_names(graph: &[u8], which: u64) -> Result<(Vec<&str>, usize), String> {
    let mut names = Vec::new();
    let mut count = 0;
    for field in fields(graph, "the graph") {
        if let (found, Wire::Bytes(info)) = field?
            && found == which
        {
            count += 1;
            if names.len() < LISTED_NAMES {
                names.push(ValueInfo::parse(info)?.name);
            }
        }
    }
    Ok((names, count))
}
impl<'a> Initializer<'a> {
    /// Only the name (`TensorProto.name`, field 8).
    pub(super) fn name(tensor: &'a [u8]) -> Result<&'a str, String> {
        let mut name = "";
        for field in fields(tensor, "an initializer") {
            if let (8, Wire::Bytes(bytes)) = field? {
                name = text(bytes, "an initializer's name")?;
            }
        }
        Ok(name)
    }

    /// `TensorProto`: dims 1, data_type 2, float_data 4, int32_data 5, name 8,
    /// raw_data 9, external_data 13, data_location 14. Repeated numbers come packed or
    /// one per field. Nothing is allocated.
    pub(super) fn parse(tensor: &'a [u8]) -> Result<(&'a str, Self), String> {
        let mut name = "";
        let mut parsed = Initializer {
            data_type: 0,
            elements: Some(1),
            raw: None,
            first_float: None,
            first_int: None,
            external: false,
        };
        let dim = |parsed: &mut Initializer<'a>, dim: u64| {
            parsed.elements = parsed
                .elements
                .and_then(|elements| elements.checked_mul(dim));
        };
        for field in fields(tensor, "an initializer") {
            match field? {
                (1, Wire::Varint(value)) => dim(&mut parsed, value),
                (1, Wire::Bytes(mut packed)) => {
                    while !packed.is_empty() {
                        let value = varint(&mut packed)
                            .ok_or("the dimensions of an initializer are cut short")?;
                        dim(&mut parsed, value);
                    }
                }
                (2, Wire::Varint(value)) => parsed.data_type = value as i64,
                (4, Wire::Fixed32(value)) if parsed.first_float.is_none() => {
                    parsed.first_float = Some(f32::from_le_bytes(value));
                }
                (4, Wire::Bytes(packed)) if parsed.first_float.is_none() => {
                    parsed.first_float = packed
                        .first_chunk::<4>()
                        .map(|value| f32::from_le_bytes(*value));
                }
                (5, Wire::Varint(value)) if parsed.first_int.is_none() => {
                    parsed.first_int = Some(i64::from(value as i32));
                }
                (5, Wire::Bytes(mut packed)) if parsed.first_int.is_none() => {
                    parsed.first_int = varint(&mut packed).map(|value| i64::from(value as i32));
                }
                (8, Wire::Bytes(bytes)) => name = text(bytes, "an initializer's name")?,
                (9, Wire::Bytes(bytes)) => parsed.raw = Some(bytes),
                (13, _) => parsed.external = true,
                (14, Wire::Varint(location)) if location != 0 => parsed.external = true,
                _ => {}
            }
        }
        Ok((name, parsed))
    }
}

impl<'a> ValueInfo<'a> {
    /// `ValueInfoProto`: name 1, type 2; `TypeProto.tensor_type` 1 with elem_type 1 and
    /// shape 2; `TensorShapeProto.dim` 1 with dim_value 1 or dim_param 2.
    fn parse(info: &'a [u8]) -> Result<Self, String> {
        let mut parsed = ValueInfo {
            name: "",
            element_type: None,
            shape: None,
        };
        for field in fields(info, "a graph input or output") {
            match field? {
                (1, Wire::Bytes(bytes)) => parsed.name = text(bytes, "a tensor name")?,
                (2, Wire::Bytes(kind)) => {
                    for field in fields(kind, "a type") {
                        let (1, Wire::Bytes(tensor)) = field? else {
                            continue;
                        };
                        // A tensor type: the element type is there even when it is not
                        // written (protobuf leaves out a zero).
                        parsed.element_type = Some(0);
                        for field in fields(tensor, "a tensor type") {
                            match field? {
                                (1, Wire::Varint(value)) => {
                                    parsed.element_type = Some(value as i64);
                                }
                                (2, Wire::Bytes(shape)) => {
                                    parsed.shape = Some(Self::shape(shape)?);
                                }
                                _ => {}
                            }
                        }
                    }
                }
                _ => {}
            }
        }
        Ok(parsed)
    }

    fn shape(shape: &'a [u8]) -> Result<Vec<Dim<'a>>, String> {
        let mut dims = Vec::new();
        for field in fields(shape, "a shape") {
            let (1, Wire::Bytes(one)) = field? else {
                continue;
            };
            if dims.len() == MAX_TENSOR_DIMS {
                return Err(format!(
                    "a graph input or output has more than {MAX_TENSOR_DIMS} dimensions"
                ));
            }
            let mut dim = Dim::Unknown;
            for field in fields(one, "a dimension") {
                match field? {
                    (1, Wire::Varint(value)) => dim = Dim::Fixed(value as i64),
                    (2, Wire::Bytes(name)) => {
                        dim = Dim::Named(text(name, "a dimension's name")?);
                    }
                    _ => {}
                }
            }
            dims.push(dim);
        }
        Ok(dims)
    }

    /// The tensor as the package records it; a tensor without a fixed shape is refused.
    pub(super) fn spec(&self) -> Result<TensorSpec, String> {
        let name = clipped(self.name);
        if self.name.len() > MAX_TENSOR_NAME_BYTES {
            return Err(format!(
                "the tensor `{name}`... has a name of {} bytes, more than \
                 {MAX_TENSOR_NAME_BYTES}",
                self.name.len()
            ));
        }
        let element_type = self
            .element_type
            .ok_or_else(|| format!("`{name}` is not a tensor"))?;
        let dims = self
            .shape
            .as_ref()
            .ok_or_else(|| format!("the tensor `{name}` has no shape"))?;
        let mut shape = Vec::with_capacity(dims.len());
        for (at, dim) in dims.iter().enumerate() {
            match dim {
                Dim::Fixed(value) if *value > 0 => shape.push(*value),
                Dim::Fixed(value) => {
                    return Err(format!(
                        "dimension {at} of the tensor `{name}` is {value}, not a positive number"
                    ));
                }
                Dim::Named(variable) => {
                    return Err(format!(
                        "dimension {at} of the tensor `{name}` is the variable `{}`; an encoder \
                         model has a fixed shape",
                        clipped(variable)
                    ));
                }
                Dim::Unknown => {
                    return Err(format!(
                        "dimension {at} of the tensor `{name}` is not stated; an encoder model \
                         has a fixed shape"
                    ));
                }
            }
        }
        Ok(TensorSpec {
            name: self.name.to_string(),
            element_type: element_type_name(element_type),
            shape,
        })
    }
}
