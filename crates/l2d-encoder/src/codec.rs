//! `ByteCodec`: a log text becomes the encoder's input (task 2.5, requirements 1.5, 3.1).
//!
//! # The mapping
//!
//! The encoder reads bytes. Of the part of the text the [`InputMode`] selects, the first
//! `input_bytes` UTF-8 bytes are the byte ids; the rest of the ids is [`PAD_BYTE`] (0).
//! The graph input of one text is `x[c, 0, t] = table[id[t]][c]`: channel after channel,
//! `input_bytes` values each. A batch is `batch` such inputs one after the other, which
//! is the layout `[batch, channels, 1, input_bytes]` in row-major order that the model
//! takes (`[32, 64, 1, 256]` float32 for architecture v1, [`InputArch::V1`]).
//!
//! This is the mapping the trained model was fitted with (`byte_ids` and `table_input`
//! in `tools/science/l2dsci.py`); `tests/byte_codec/` holds the two together bit for
//! bit.
//!
//! # Truncation (requirement 1.5)
//!
//! A text is **truncated** when the part that is encoded is longer than `input_bytes`
//! **bytes**: the bytes after any input mode, not characters and not the bytes of the
//! whole text. In [`InputMode::Payload`] a long routing part therefore never truncates,
//! and a text of exactly `input_bytes` payload bytes is not truncated.
//!
//! That flag alone would leave a long text unmarked whose routing part the encoder does
//! not read. So there is a second flag, [`TextInput::text_longer_than_input`]: the
//! **whole** text has more than `input_bytes` bytes, whatever the mode (owner,
//! 2026-11-13). The two flags only describe a text; neither changes a byte of the input,
//! so neither touches what the package revision covers.
//!
//! The cut is at the byte. When it falls inside a multi-byte UTF-8 character, the bytes
//! of that character before the cut stay in the input and the others are dropped; the
//! codec does not back up to a character boundary, because the model was trained on raw
//! bytes cut this way.
//!
//! # Input modes
//!
//! The mode is given when the codec is made; there is no default. It is part of what an
//! encoder is: a model fitted in one mode must be fed in that mode, so the mode belongs
//! in the encoder identity (task 2.4).
//!
//! - [`InputMode::Whole`]: every byte of the text.
//! - [`InputMode::Payload`]: the payload part only, as the baseline's strip mode:
//!   everything after the first `?` or line feed
//!   ([`l2d_core::adapters::csic2010::split_routing`]). **A text without `?` and without
//!   line feed has no payload: its input is empty.** That is every ordinary log line
//!   outside the CSIC text layout.
//!
//! # The empty input
//!
//! [`TextInput::empty`] says that no byte other than padding reaches the model: the part
//! is empty, or every byte that is read is a NUL byte. The input is then all zeros, the
//! same for every such text, and so is the vector the model returns for it. Callers
//! count these logs as the baseline counts its logs without features.
//!
//! # NUL bytes
//!
//! A NUL byte in a text has the id of the padding byte, so the model sees padding at
//! its position (a trailing NUL byte is indistinguishable from a shorter text). The
//! codec does not refuse such a text (the store does); it counts the NUL bytes it read
//! in [`TextInput::nul_bytes`].
//!
//! # Memory and speed
//!
//! Nothing is allocated per text or per batch. A codec holds the table
//! ([`ByteCodec::held_bytes`]: 65,536 bytes for v1). An [`InputBatch`] is allocated once
//! and reused for every batch ([`InputBatch::held_bytes`]: 2 MiB of values for v1, plus
//! the flags of its texts, about 1 KiB). Neither grows with the number or the length of
//! the texts. [`InputBatch::values`] is one contiguous slice in the model's layout, so
//! a session can lend it to the runtime as the input tensor without a copy.
//!
//! # Determinism and untrusted data
//!
//! The input is a pure function of the text bytes, the table and the mode: values are
//! copied from the table, no arithmetic is done on them. Log text can hold attack
//! payloads; its bytes are used as table indices only.

use l2d_core::L2dError;
use l2d_core::adapters::csic2010::split_routing;
use serde::{Deserialize, Serialize};

mod byte_table;
mod text_encoding;

pub use text_encoding::{ByteCodec, InputBatch};

/// The number of rows of a byte table: one per byte value.
pub const BYTE_VALUES: usize = 256;

/// The id that fills an input after the last byte of the text. Row 0 of a byte table is
/// all zeros, so padding is zero input.
pub const PAD_BYTE: u8 = 0;

/// Largest accepted input length in bytes.
pub const MAX_INPUT_BYTES: u32 = 65_536;
/// Largest accepted number of values per byte.
pub const MAX_CHANNELS: u32 = 4_096;
/// Largest accepted batch size.
pub const MAX_BATCH: u32 = 4_096;
/// Largest accepted size of one batch of inputs ([`InputArch::batch_bytes`]): 256 MiB.
///
/// The three maxima above bound each field alone; together they would allow a batch of
/// 4 TiB. This ceiling bounds the buffer [`ByteCodec::new_batch`] allocates. It is 128
/// times the 2 MiB of architecture v1, which leaves room for v1 batches up to
/// [`MAX_BATCH`] texts (exactly 256 MiB) when larger batches are tried.
pub const MAX_BATCH_BYTES: u64 = 256 * 1024 * 1024;

/// Which part of a text the encoder reads (see the module documentation).
///
/// The names `whole` and `payload` ([`InputMode::as_str`], and the JSON form) are what an
/// encoder identity records.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum InputMode {
    /// The whole text.
    Whole,
    /// The payload part only: what follows the first `?` or line feed. A text without
    /// either is an empty input.
    Payload,
}

impl InputMode {
    /// Both modes.
    pub const ALL: [InputMode; 2] = [InputMode::Whole, InputMode::Payload];

    /// `whole` or `payload`.
    pub fn as_str(self) -> &'static str {
        match self {
            InputMode::Whole => "whole",
            InputMode::Payload => "payload",
        }
    }

    /// The mode with exactly this name; any other name is [`L2dError::InvalidInput`].
    pub fn parse(name: &str) -> Result<Self, L2dError> {
        Self::ALL
            .into_iter()
            .find(|mode| mode.as_str() == name)
            .ok_or_else(|| L2dError::InvalidInput {
                detail: format!(
                    "unknown encoder input mode `{name}`: the modes are `whole` and `payload`"
                ),
            })
    }

    /// The part of `text` that is encoded in this mode.
    pub fn select(self, text: &str) -> &str {
        match self {
            InputMode::Whole => text,
            InputMode::Payload => split_routing(text).payload,
        }
    }
}

/// The part of an encoder's architecture the codec needs: the shape of the model input.
///
/// The byte table belongs to it as a file of `256 x channels` values ([`ByteTable`]).
/// Task 2.4 makes this description part of the encoder package and its revision.
///
/// A value read through serde is validated ([`InputArch::validate`]) and refuses unknown
/// fields, so a description that comes out of a file is usable or an error. A value
/// written as a struct literal is checked when a [`ByteTable`] or a [`ByteCodec`] is made
/// from it. Because unknown fields are refused, it cannot be flattened into a larger
/// structure with `#[serde(flatten)]`: nest it, or build it from the fields.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(try_from = "InputArchFields")]
pub struct InputArch {
    /// Bytes of a text the encoder reads; the last dimension of the model input.
    pub input_bytes: u32,
    /// Values per byte in the byte table; the channel dimension of the model input.
    pub channels: u32,
    /// Texts per inference; the model's batch dimension is fixed.
    pub batch: u32,
}

/// The serialized form of [`InputArch`], before validation.
#[derive(Deserialize)]
#[serde(deny_unknown_fields, rename = "InputArch")]
struct InputArchFields {
    input_bytes: u32,
    channels: u32,
    batch: u32,
}

impl TryFrom<InputArchFields> for InputArch {
    type Error = L2dError;

    fn try_from(fields: InputArchFields) -> Result<Self, L2dError> {
        let arch = InputArch {
            input_bytes: fields.input_bytes,
            channels: fields.channels,
            batch: fields.batch,
        };
        arch.validate()?;
        Ok(arch)
    }
}

impl InputArch {
    /// Architecture v1: 256 bytes, 64 values per byte, batches of 32.
    pub const V1: InputArch = InputArch {
        input_bytes: 256,
        channels: 64,
        batch: 32,
    };

    /// Refuses a description with a zero or a value above the accepted maximum
    /// ([`MAX_INPUT_BYTES`], [`MAX_CHANNELS`], [`MAX_BATCH`]), naming the field, and one
    /// whose batch of inputs would be larger than [`MAX_BATCH_BYTES`].
    pub fn validate(&self) -> Result<(), L2dError> {
        for (name, value, max) in [
            ("input_bytes", self.input_bytes, MAX_INPUT_BYTES),
            ("channels", self.channels, MAX_CHANNELS),
            ("batch", self.batch, MAX_BATCH),
        ] {
            if value == 0 || value > max {
                return Err(L2dError::InvalidInput {
                    detail: format!(
                        "encoder input architecture: {name} is {value}, outside the range 1 to \
                         {max}"
                    ),
                });
            }
        }
        // Each factor is at most 65,536, so the product fits in 64 bits.
        let bytes =
            u64::from(self.batch) * u64::from(self.channels) * u64::from(self.input_bytes) * 4;
        if bytes > MAX_BATCH_BYTES {
            return Err(L2dError::InvalidInput {
                detail: format!(
                    "encoder input architecture: a batch of {} x {} x {} 32-bit values is \
                     {bytes} bytes, above the ceiling of {MAX_BATCH_BYTES} bytes (256 MiB)",
                    self.batch, self.channels, self.input_bytes
                ),
            });
        }
        Ok(())
    }

    /// The size of the byte table file: 256 rows of `channels` 32-bit floats.
    pub fn table_file_bytes(&self) -> u64 {
        BYTE_VALUES as u64 * self.channels as u64 * 4
    }

    /// The number of values of one text's input: `channels x input_bytes`.
    pub fn row_values(&self) -> usize {
        self.channels as usize * self.input_bytes as usize
    }

    /// The number of values of a batch: `batch x channels x input_bytes`.
    pub fn batch_values(&self) -> usize {
        self.batch as usize * self.row_values()
    }

    /// The bytes of a batch of inputs (32-bit floats): 2,097,152 for v1.
    pub fn batch_bytes(&self) -> u64 {
        self.batch_values() as u64 * 4
    }

    /// The dimensions of the model input: `[batch, channels, 1, input_bytes]`.
    pub fn dims(&self) -> [i64; 4] {
        [
            i64::from(self.batch),
            i64::from(self.channels),
            1,
            i64::from(self.input_bytes),
        ]
    }
}

/// The byte table of an encoder: for each of the 256 byte values, `channels` values.
///
/// The file is 256 rows of `channels` little-endian 32-bit floats in byte order. Row 0,
/// the row of the padding byte, must be all positive zeros; every value must be finite.
#[derive(Debug, Clone, PartialEq)]
pub struct ByteTable {
    channels: u32,
    /// `by_channel[c * 256 + byte]`: one 256-entry lookup row per channel, the order in
    /// which an input is written.
    by_channel: Box<[f32]>,
}

/// What the codec did with one text.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct TextInput {
    /// Bytes of the part of the text the input mode selects.
    pub part_bytes: usize,
    /// Bytes of that part that are in the input: at most the input length.
    pub read_bytes: usize,
    /// NUL bytes among the bytes read; each reads as padding at its position.
    pub nul_bytes: usize,
    /// The part is longer than the input length, so its end is not in the input
    /// (requirement 1.5).
    pub truncated: bool,
    /// The whole log text is longer than the input length, whatever the input mode
    /// (requirement 1.5, the second flag). In [`InputMode::Whole`] it equals `truncated`.
    /// In [`InputMode::Payload`] it is also true for a long text whose payload fits, or
    /// that has no payload at all: bytes of such a text are outside the input although
    /// nothing of the part that is read was cut.
    pub text_longer_than_input: bool,
    /// No byte other than padding is in the input: it is all zeros.
    pub empty: bool,
}
