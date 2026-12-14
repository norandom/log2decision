//! Validates the encoder architecture against its limits and model interface.
//! Derives the input and output shapes from the codec and vector dimensions.

use l2d_core::L2dError;
use serde::{Deserialize, Serialize};

use crate::codec::InputArch;
use crate::onnx::{FLOAT32, ModelInterface, TensorSpec};

use super::MAX_DIMENSION;

/// The architecture description of an encoder: the shape of the model input
/// ([`InputArch`], nested, because it refuses unknown fields) and the output dimension.
///
/// JSON: `{"input":{"input_bytes":256,"channels":64,"batch":32},"dimension":128}`.
/// A value read through serde is validated and unknown fields are refused. Layer
/// definitions are not part of it: the model file is the definition of the layers, and
/// the trainer of task 4.4 has its own description of what it builds.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(try_from = "EncoderArchFields")]
pub struct EncoderArch {
    /// The shape of the model input, as the codec needs it.
    pub input: InputArch,
    /// Values per vector: the output dimension of the encoder identity.
    pub dimension: u16,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields, rename = "EncoderArch")]
struct EncoderArchFields {
    input: InputArch,
    dimension: u16,
}

impl TryFrom<EncoderArchFields> for EncoderArch {
    type Error = L2dError;

    fn try_from(fields: EncoderArchFields) -> Result<Self, L2dError> {
        let arch = EncoderArch {
            input: fields.input,
            dimension: fields.dimension,
        };
        arch.validate()?;
        Ok(arch)
    }
}

impl EncoderArch {
    /// Architecture v1: 256 bytes, 64 values per byte, batches of 32, 128 dimensions.
    pub const V1: EncoderArch = EncoderArch {
        input: InputArch::V1,
        dimension: 128,
    };

    /// Refuses an input architecture that does not validate ([`InputArch::validate`])
    /// and a dimension outside 1 to [`MAX_DIMENSION`].
    pub fn validate(&self) -> Result<(), L2dError> {
        self.input.validate()?;
        if self.dimension == 0 || self.dimension > MAX_DIMENSION {
            return Err(L2dError::InvalidInput {
                detail: format!(
                    "encoder architecture: dimension is {}, outside the range 1 to \
                     {MAX_DIMENSION}",
                    self.dimension
                ),
            });
        }
        Ok(())
    }

    /// The shape the model input must have: `[batch, channels, 1, input_bytes]`.
    pub fn model_input_shape(&self) -> [i64; 4] {
        self.input.dims()
    }

    /// The shape the model output must have: `[batch, dimension]`.
    pub fn model_output_shape(&self) -> [i64; 2] {
        [i64::from(self.input.batch), i64::from(self.dimension)]
    }

    /// The reason a model does not fit this architecture, if it does not: both tensors
    /// must be 32-bit float with the shapes above.
    pub(super) fn misfit(&self, model: &ModelInterface) -> Option<String> {
        let check = |role: &str, tensor: &TensorSpec, shape: &[i64]| {
            (tensor.element_type != FLOAT32 || tensor.shape != shape).then(|| {
                format!(
                    "its {role} `{}` is {} {:?}, the architecture needs {FLOAT32} {shape:?}",
                    tensor.name, tensor.element_type, tensor.shape
                )
            })
        };
        check("input", &model.input, &self.model_input_shape())
            .or_else(|| check("output", &model.output, &self.model_output_shape()))
    }
}
