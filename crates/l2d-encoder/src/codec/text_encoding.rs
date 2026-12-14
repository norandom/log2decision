//! Selects and encodes texts through the byte table.
//! Owns the reusable batch buffer and its row accounting.

use l2d_core::L2dError;

use super::{BYTE_VALUES, ByteTable, InputArch, InputMode, PAD_BYTE, TextInput};

/// Maps texts to model inputs (see the module documentation).
#[derive(Debug, Clone)]
pub struct ByteCodec {
    arch: InputArch,
    table: ByteTable,
    mode: InputMode,
}

impl ByteCodec {
    /// A codec for the architecture, its table and the input mode the encoder was fitted
    /// with. A table of another width than `arch.channels` is [`L2dError::Refused`].
    pub fn new(arch: InputArch, table: ByteTable, mode: InputMode) -> Result<Self, L2dError> {
        arch.validate()?;
        if table.channels != arch.channels {
            return Err(L2dError::Refused {
                reason: format!(
                    "the byte table has {} values per byte, the encoder input has {} channels",
                    table.channels, arch.channels
                ),
            });
        }
        Ok(Self { arch, table, mode })
    }

    pub fn arch(&self) -> &InputArch {
        &self.arch
    }

    pub fn mode(&self) -> InputMode {
        self.mode
    }

    pub fn table(&self) -> &ByteTable {
        &self.table
    }

    /// The heap bytes the codec holds for as long as it lives: the table.
    pub fn held_bytes(&self) -> u64 {
        self.table.held_bytes()
    }

    /// The bytes of `text` that are read, and the flags.
    pub(crate) fn read<'t>(&self, text: &'t str) -> (&'t [u8], TextInput) {
        let part = self.mode.select(text).as_bytes();
        let read = &part[..part.len().min(self.arch.input_bytes as usize)];
        let nul_bytes = read.iter().filter(|byte| **byte == PAD_BYTE).count();
        let flags = TextInput {
            part_bytes: part.len(),
            read_bytes: read.len(),
            nul_bytes,
            truncated: part.len() > read.len(),
            text_longer_than_input: text.len() > self.arch.input_bytes as usize,
            empty: nul_bytes == read.len(),
        };
        (read, flags)
    }

    /// The flags of a text, without producing its input.
    pub fn describe(&self, text: &str) -> TextInput {
        self.read(text).1
    }

    /// Writes the byte ids of `text` into `ids`: the bytes read, then padding.
    ///
    /// # Panics
    /// When `ids` is not `input_bytes` long.
    pub fn byte_ids(&self, text: &str, ids: &mut [u8]) -> TextInput {
        assert_eq!(
            ids.len(),
            self.arch.input_bytes as usize,
            "the id buffer must hold the {} bytes of one input",
            self.arch.input_bytes
        );
        let (read, flags) = self.read(text);
        ids[..read.len()].copy_from_slice(read);
        ids[read.len()..].fill(PAD_BYTE);
        flags
    }

    /// Writes the input of `text` into `row`, `[channels, 1, input_bytes]` in row-major
    /// order. Every value of `row` is written.
    ///
    /// # Panics
    /// When `row` is not [`InputArch::row_values`] long.
    pub fn encode_text(&self, text: &str, row: &mut [f32]) -> TextInput {
        assert_eq!(
            row.len(),
            self.arch.row_values(),
            "the row buffer must hold the {} x {} values of one input",
            self.arch.channels,
            self.arch.input_bytes
        );
        let (read, flags) = self.read(text);
        self.write_row(read, row);
        flags
    }

    /// The table lookup: for each channel, one value per byte read, then zeros.
    fn write_row(&self, read: &[u8], row: &mut [f32]) {
        let length = self.arch.input_bytes as usize;
        let lookups = self.table.by_channel.as_chunks::<BYTE_VALUES>().0;
        for (lookup, out) in lookups.iter().zip(row.chunks_exact_mut(length)) {
            let (text, padding) = out.split_at_mut(read.len());
            for (value, byte) in text.iter_mut().zip(read) {
                *value = lookup[*byte as usize];
            }
            padding.fill(0.0);
        }
    }

    /// A batch buffer for this codec: all-zero inputs, no text. Allocate it once and
    /// reuse it; this is the only allocation of encoding.
    pub fn new_batch(&self) -> InputBatch {
        InputBatch {
            arch: self.arch,
            values: vec![0.0; self.arch.batch_values()].into_boxed_slice(),
            texts: vec![TextInput::default(); self.arch.batch as usize].into_boxed_slice(),
            rows: 0,
            written: 0,
        }
    }

    /// Adds `text` as the next row of `batch`. `None`, and nothing written, when the
    /// batch is full.
    ///
    /// # Panics
    /// When `batch` was made for another architecture.
    pub fn push(&self, batch: &mut InputBatch, text: &str) -> Option<TextInput> {
        assert_eq!(
            batch.arch, self.arch,
            "the batch was made for another architecture"
        );
        if batch.is_full() {
            return None;
        }
        let (read, flags) = self.read(text);
        let row = self.arch.row_values();
        let at = batch.rows;
        self.write_row(read, &mut batch.values[at * row..(at + 1) * row]);
        batch.texts[at] = flags;
        batch.rows += 1;
        batch.written = batch.written.max(batch.rows);
        Some(flags)
    }

    /// Starts `batch` anew and fills it with the next texts of `texts`, at most
    /// `batch` of them; returns how many it took (also [`InputBatch::rows`]). Fewer than
    /// a full batch means the texts ran out: the rest of the batch is all-zero inputs.
    /// Zero means there was no text left.
    ///
    /// Only the rows that held a text before and hold none now are zeroed, so a full
    /// batch costs nothing beyond its texts.
    ///
    /// # Panics
    /// When `batch` was made for another architecture.
    pub fn fill<'t, I>(&self, batch: &mut InputBatch, texts: &mut I) -> usize
    where
        I: Iterator<Item = &'t str>,
    {
        assert_eq!(
            batch.arch, self.arch,
            "the batch was made for another architecture"
        );
        // Rows up to `written` may hold values of the previous batch until the end of
        // this call; nothing reads them in between.
        batch.rows = 0;
        while !batch.is_full() {
            let Some(text) = texts.next() else { break };
            self.push(batch, text);
        }
        batch.zero_unused();
        batch.rows
    }
}

/// The reusable buffer of one batch of model inputs, with the flags of its texts.
///
/// Between calls, every row from [`InputBatch::rows`] on is an all-zero input, which is
/// how the last batch of a run is padded: the caller drops the model's output for those
/// rows.
#[derive(Debug, Clone)]
pub struct InputBatch {
    arch: InputArch,
    values: Box<[f32]>,
    texts: Box<[TextInput]>,
    /// Rows that hold a text.
    rows: usize,
    /// Rows that may hold non-zero values; at least `rows`.
    written: usize,
}

impl InputBatch {
    /// The architecture the batch was made for.
    pub fn arch(&self) -> &InputArch {
        &self.arch
    }

    /// The number of texts in the batch; rows from here on are padding.
    pub fn rows(&self) -> usize {
        self.rows
    }

    /// The batch size of the architecture.
    pub fn capacity(&self) -> usize {
        self.texts.len()
    }

    pub fn is_empty(&self) -> bool {
        self.rows == 0
    }

    pub fn is_full(&self) -> bool {
        self.rows == self.texts.len()
    }

    /// Removes the texts: every row is an all-zero input again.
    pub fn clear(&mut self) {
        self.rows = 0;
        self.zero_unused();
    }

    /// Zeroes the rows that hold no text but may hold values.
    fn zero_unused(&mut self) {
        let row = self.arch.row_values();
        self.values[self.rows * row..self.written * row].fill(0.0);
        self.written = self.rows;
    }

    /// The whole batch, always [`InputArch::batch_values`] values: the model input
    /// `[batch, channels, 1, input_bytes]` in row-major order, ready to be lent to the
    /// runtime as it is.
    pub fn values(&self) -> &[f32] {
        &self.values
    }

    /// The dimensions of [`InputBatch::values`].
    pub fn dims(&self) -> [i64; 4] {
        self.arch.dims()
    }

    /// The flags of the texts in the batch, in the order they were added.
    pub fn texts(&self) -> &[TextInput] {
        &self.texts[..self.rows]
    }

    /// The heap bytes the buffer holds, whatever it contains: the values
    /// ([`InputArch::batch_bytes`]) and the flags of a full batch.
    pub fn held_bytes(&self) -> u64 {
        self.arch.batch_bytes() + std::mem::size_of_val::<[TextInput]>(&self.texts) as u64
    }
}
