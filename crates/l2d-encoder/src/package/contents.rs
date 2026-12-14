//! Exposes verified package contents and accounts for the bytes they hold.
//! Reads the model again and verifies its hash before returning its bytes.

use std::path::{Path, PathBuf};

use l2d_core::{EncoderIdentity, L2dError};
use sha2::{Digest, Sha256};

use crate::codec::{ByteCodec, InputMode};
use crate::onnx::{ModelInterface, QuantSpec, TensorSpec};

use super::package_files::read_file;
use super::{EncoderArch, EncoderPackage, MODEL_INT8_FILE, PackageFile, hex, not_a_package};

impl EncoderPackage {
    /// Name, revision and output dimension.
    pub fn identity(&self) -> &EncoderIdentity {
        &self.identity
    }

    /// The package directory, as it was given to [`EncoderPackage::open`].
    pub fn dir(&self) -> &Path {
        &self.dir
    }

    pub fn arch(&self) -> &EncoderArch {
        &self.arch
    }

    /// The part of a text the encoder reads.
    pub fn input_mode(&self) -> InputMode {
        self.codec.mode()
    }

    /// The model's input and output and their quantization, as read from the model file.
    pub fn model(&self) -> &ModelInterface {
        &self.model
    }

    /// The codec for this encoder: its architecture, its table and its input mode.
    pub fn codec(&self) -> &ByteCodec {
        &self.codec
    }

    /// The codec, when the package itself is no longer needed.
    pub fn into_codec(self) -> ByteCodec {
        self.codec
    }

    /// The files of the package besides `encoder.json`, with sizes and hashes, in the
    /// order model, table, training record, float model.
    pub fn files(&self) -> &[PackageFile] {
        &self.files
    }

    /// The path of the 8-bit model. The file was verified when the package was opened;
    /// [`EncoderPackage::read_model`] verifies it again at the time of reading.
    pub fn model_path(&self) -> PathBuf {
        self.dir.join(MODEL_INT8_FILE)
    }

    /// The bytes of the 8-bit model, read now and handed out only when their size and
    /// SHA-256 are those the package was opened with. The caller holds them (989,261
    /// bytes for the science gate's model); a session can be created from them in
    /// memory, so that what runs is what was verified.
    pub fn read_model(&self) -> Result<Vec<u8>, L2dError> {
        let recorded = &self.files[0];
        let bytes = read_file(&self.dir, MODEL_INT8_FILE)?;
        let found = hex(&Sha256::digest(&bytes));
        if bytes.len() as u64 != recorded.bytes || found != recorded.sha256 {
            return Err(not_a_package(
                &self.dir,
                format!(
                    "{MODEL_INT8_FILE} changed after the package was opened: it has {} bytes \
                     and the SHA-256 {found}, the package was opened with {} bytes and {}",
                    bytes.len(),
                    recorded.bytes,
                    recorded.sha256
                ),
            ));
        }
        Ok(bytes)
    }

    /// The package's part of the key for the provider's compilation cache: the revision
    /// (40 characters). It is not the whole key. The provider compiles a model for one
    /// release of the runtime and under its options, so the session (task 2.6) adds the
    /// runtime release and a digest of the provider options that change compilation.
    pub fn cache_key(&self) -> &str {
        &self.identity.revision
    }

    /// The heap bytes an open package holds for as long as it lives: the codec's table
    /// ([`ByteCodec::held_bytes`], 65,536 bytes for architecture v1) and the names,
    /// shapes, hashes and the path (under 1 KiB). It does not grow with the model.
    pub fn held_bytes(&self) -> u64 {
        let tensor = |tensor: &TensorSpec| {
            tensor.name.len() + tensor.element_type.len() + tensor.shape.len() * 8
        };
        let quant = |quant: &QuantSpec| quant.tensor.len() + quant.element_type.len();
        let small = self.dir.as_os_str().len()
            + self.identity.name.len()
            + self.identity.revision.len()
            + tensor(&self.model.input)
            + tensor(&self.model.output)
            + quant(&self.model.input_quantization)
            + quant(&self.model.output_quantization)
            + self
                .files
                .iter()
                .map(|file| std::mem::size_of::<PackageFile>() + file.sha256.len())
                .sum::<usize>();
        self.codec.held_bytes() + small as u64
    }
}
