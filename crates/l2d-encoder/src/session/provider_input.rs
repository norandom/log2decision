//! Prepares the graph and cache name passed to the execution provider.
//! Checks the row-image contract the prepared model must satisfy.

use l2d_core::L2dError;

use crate::encode;
use crate::onnx_edit;
use crate::package::EncoderPackage;

use super::{EncoderError, PROVIDER_OPTIONS, ROWS_PER_IMAGE, failed};

// ---------------------------------------------------------------------------------------
// The model that is handed to the provider
// ---------------------------------------------------------------------------------------

/// The model file a session hands to the provider, with what names its compilation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProviderModel {
    /// The package's 8-bit model with the texts as the rows of one image.
    pub bytes: Vec<u8>,
    /// The name of the provider's cache folder ([`encode::provider_cache_key`]).
    pub cache_key: String,
    /// The name of the model input and of the model output.
    pub input: String,
    pub output: String,
    /// The nodes of the rewritten graph.
    pub nodes: usize,
    pub rows: u32,
}

/// Reads the package's model (its size and hash are checked again), rewrites it with
/// [`onnx_edit::with_rows_as_height`] for [`ROWS_PER_IMAGE`] rows and names its
/// compilation under the runtime release `release`. Nothing is loaded and nothing is
/// written. A model that cannot be rewritten, or whose rewritten form does not take the
/// image and return one vector per row, is [`EncoderError::ModelRefused`].
pub fn provider_model(pkg: &EncoderPackage, release: &str) -> Result<ProviderModel, EncoderError> {
    let refused = |reason: String| EncoderError::ModelRefused { reason };
    let model = pkg.read_model().map_err(|error| match error {
        L2dError::Refused { reason } => refused(reason),
        other => failed("reading the model of the package", other),
    })?;
    let rows = ROWS_PER_IMAGE;
    let bytes = onnx_edit::with_rows_as_height(&model, rows).map_err(|error| {
        refused(format!(
            "the model of {} cannot be rewritten so that the texts are the rows of one image, \
             the layout the NPU computes right: {error}",
            pkg.identity()
        ))
    })?;
    let graph = onnx_edit::graph_info(&bytes)
        .map_err(|error| refused(format!("the rewritten model cannot be read back: {error}")))?;
    let arch = pkg.arch();
    let image = [
        1,
        i64::from(arch.input.channels),
        i64::from(rows),
        i64::from(arch.input.input_bytes),
    ];
    let vectors = [1, i64::from(arch.dimension), i64::from(rows), 1];
    let (input, output) = match (&graph.inputs[..], &graph.outputs[..]) {
        ([input], [output]) if input.shape == image && output.shape == vectors => {
            (input.name.clone(), output.name.clone())
        }
        (inputs, outputs) => {
            let shapes = |tensors: &[onnx_edit::TensorInfo]| {
                tensors
                    .iter()
                    .map(|tensor| format!("`{}` {:?}", tensor.name, tensor.shape))
                    .collect::<Vec<_>>()
                    .join(", ")
            };
            return Err(refused(format!(
                "the rewritten model of {} must take one image {image:?} and return \
                 {vectors:?}; it takes {} and returns {}",
                pkg.identity(),
                shapes(inputs),
                shapes(outputs)
            )));
        }
    };
    Ok(ProviderModel {
        cache_key: encode::provider_cache_key(
            &pkg.identity().revision,
            release,
            &bytes,
            PROVIDER_OPTIONS,
        ),
        nodes: graph.nodes.len(),
        bytes,
        input,
        output,
        rows,
    })
}
