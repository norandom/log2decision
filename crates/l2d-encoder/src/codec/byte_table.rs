//! Byte-table file loading and validation.
//! Also exposes the table's dimensions, values, and held-byte count.

use std::path::Path;

use l2d_core::L2dError;

use super::{BYTE_VALUES, ByteTable, InputArch, PAD_BYTE};

impl ByteTable {
    /// The table held in the bytes of a table file, for the architecture `arch`.
    ///
    /// [`L2dError::Refused`], naming the reason, when the size is not
    /// [`InputArch::table_file_bytes`], when row 0 holds anything but positive zeros, or
    /// when a value is not a finite number.
    pub fn from_le_bytes(bytes: &[u8], arch: &InputArch) -> Result<Self, L2dError> {
        Self::parse(bytes, arch, "byte table")
    }

    /// Reads a table file. A file that does not exist is [`L2dError::Missing`]; a file
    /// of the wrong size is refused before it is read.
    pub fn read(path: &Path, arch: &InputArch) -> Result<Self, L2dError> {
        arch.validate()?;
        let what = format!("byte table {}", path.display());
        let failed = |error: std::io::Error| L2dError::Runtime {
            detail: format!("reading the {what}: {error}"),
        };
        let metadata = match std::fs::metadata(path) {
            Ok(metadata) => metadata,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
                return Err(L2dError::Missing {
                    item: "byte table of the encoder".into(),
                    expected_at: path.to_path_buf(),
                });
            }
            Err(error) => return Err(failed(error)),
        };
        if metadata.len() != arch.table_file_bytes() {
            return Err(wrong_size(&what, metadata.len(), arch));
        }
        let bytes = std::fs::read(path).map_err(failed)?;
        Self::parse(&bytes, arch, &what)
    }

    fn parse(bytes: &[u8], arch: &InputArch, what: &str) -> Result<Self, L2dError> {
        arch.validate()?;
        if bytes.len() as u64 != arch.table_file_bytes() {
            return Err(wrong_size(what, bytes.len() as u64, arch));
        }
        let channels = arch.channels as usize;
        let mut by_channel = vec![0.0f32; BYTE_VALUES * channels].into_boxed_slice();
        for (at, value) in bytes.as_chunks::<4>().0.iter().enumerate() {
            let value = f32::from_le_bytes(*value);
            let (row, channel) = (at / channels, at % channels);
            if row == PAD_BYTE as usize && value.to_bits() != 0 {
                return Err(L2dError::Refused {
                    reason: format!(
                        "{what}: row 0 is the row of the padding byte and must be all zeros, \
                         so that padding is zero input, but its channel {channel} holds {value}"
                    ),
                });
            }
            if !value.is_finite() {
                return Err(L2dError::Refused {
                    reason: format!(
                        "{what}: row {row}, channel {channel} holds {value}, which is not a \
                         finite number"
                    ),
                });
            }
            by_channel[channel * BYTE_VALUES + row] = value;
        }
        Ok(Self {
            channels: arch.channels,
            by_channel,
        })
    }

    /// Values per byte.
    pub fn channels(&self) -> u32 {
        self.channels
    }

    /// `table[byte][channel]`.
    ///
    /// # Panics
    /// When `channel` is not below [`ByteTable::channels`].
    pub fn value(&self, byte: u8, channel: usize) -> f32 {
        assert!(
            channel < self.channels as usize,
            "channel {channel} of a byte table with {} channels",
            self.channels
        );
        self.by_channel[channel * BYTE_VALUES + byte as usize]
    }

    /// The heap bytes the table holds: the size of its file.
    pub fn held_bytes(&self) -> u64 {
        self.by_channel.len() as u64 * 4
    }
}

fn wrong_size(what: &str, found: u64, arch: &InputArch) -> L2dError {
    L2dError::Refused {
        reason: format!(
            "{what}: {found} bytes, but {BYTE_VALUES} rows of {} little-endian 32-bit floats \
             are {} bytes",
            arch.channels,
            arch.table_file_bytes()
        ),
    }
}
