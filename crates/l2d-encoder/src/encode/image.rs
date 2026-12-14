//! Input and output layouts for an image with one text per row.
//! Includes the reusable image buffer and extraction of normalized output vectors.

use crate::codec::{ByteCodec, TextInput};

use super::{l2_normalize, quantize_uint8};

/// Writes log texts as the rows of one image `[1, channels, rows, input_bytes]`:
/// `image[c * rows * input_bytes + n * input_bytes + t] = table[byte[n, t]][c]` for the
/// text in row `n`, and zero for padding. With one row this is [`ByteCodec::encode_text`]'s
/// layout. `T` is `f32` for the model's float input ([`ImageInput::float`]) or `u8` for
/// its quantized input fed directly ([`ImageInput::quantized`]).
///
/// The byte ids, the truncation rule and the flags are the codec's
/// ([`ByteCodec::byte_ids`]); this type only lays the looked-up values out differently.
#[derive(Debug, Clone)]
pub struct ImageInput<T> {
    /// `lookups[c * 256 + byte]`.
    lookups: Box<[T]>,
    channels: usize,
    input_bytes: usize,
    zero: T,
    ids: Box<[u8]>,
}

impl ImageInput<f32> {
    /// The float input, as the model's `QuantizeLinear` node reads it.
    pub fn float(codec: &ByteCodec) -> Self {
        Self::build(codec, 0.0, |value| value)
    }
}

impl ImageInput<u8> {
    /// The input in the bytes the model's `QuantizeLinear` node would produce with
    /// `scale` and `zero_point`: for a model whose input is those bytes
    /// (`onnx_edit::with_quantized_ends`).
    pub fn quantized(codec: &ByteCodec, scale: f32, zero_point: u8) -> Self {
        Self::build(codec, quantize_uint8(0.0, scale, zero_point), |value| {
            quantize_uint8(value, scale, zero_point)
        })
    }
}

impl<T: Copy> ImageInput<T> {
    fn build(codec: &ByteCodec, zero: T, convert: impl Fn(f32) -> T) -> Self {
        let arch = codec.arch();
        let channels = arch.channels as usize;
        let mut lookups = Vec::with_capacity(channels * 256);
        for channel in 0..channels {
            for byte in 0..=255u8 {
                lookups.push(convert(codec.table().value(byte, channel)));
            }
        }
        Self {
            lookups: lookups.into_boxed_slice(),
            channels,
            input_bytes: arch.input_bytes as usize,
            zero,
            ids: vec![0u8; arch.input_bytes as usize].into_boxed_slice(),
        }
    }

    /// The values of an image of `rows` texts.
    pub fn image_values(&self, rows: usize) -> usize {
        self.channels * rows * self.input_bytes
    }

    /// The value an all-zero (padding) input is made of.
    pub fn zero(&self) -> T {
        self.zero
    }

    /// Writes `text` as row `row` of an image of `rows` rows. Every value of that row is
    /// written, in every channel; the other rows are not touched. The flags are the
    /// codec's.
    ///
    /// # Panics
    /// When `image` is not [`ImageInput::image_values`] long or `row` is not below `rows`.
    pub fn write(
        &mut self,
        codec: &ByteCodec,
        text: &str,
        rows: usize,
        row: usize,
        image: &mut [T],
    ) -> TextInput {
        assert_eq!(image.len(), self.image_values(rows), "the image buffer");
        assert!(row < rows, "row {row} of an image of {rows} rows");
        let flags = codec.byte_ids(text, &mut self.ids);
        let read = &self.ids[..flags.read_bytes];
        let plane = rows * self.input_bytes;
        let lookups = self.lookups.as_chunks::<256>().0;
        for (lookup, plane) in lookups.iter().zip(image.chunks_exact_mut(plane)) {
            let line = &mut plane[row * self.input_bytes..(row + 1) * self.input_bytes];
            let (text, padding) = line.split_at_mut(read.len());
            for (value, byte) in text.iter_mut().zip(read) {
                *value = lookup[*byte as usize];
            }
            padding.fill(self.zero);
        }
        flags
    }

    /// Makes row `row` of an image an empty input (padding only).
    pub fn clear_row(&self, rows: usize, row: usize, image: &mut [T]) {
        assert_eq!(image.len(), self.image_values(rows), "the image buffer");
        for plane in image.chunks_exact_mut(rows * self.input_bytes) {
            plane[row * self.input_bytes..(row + 1) * self.input_bytes].fill(self.zero);
        }
    }
}

/// The image buffer of a session (task 2.6): `[1, channels, rows, input_bytes]` float
/// values, allocated once and written again for every image of a run.
///
/// It holds the same values [`ImageInput::write`] and [`ImageInput::clear_row`] produce,
/// bit for bit (a test holds the two together), and differs in the order of the work:
///
/// - the bytes of all texts of an image are taken first, then the image is written
///   channel by channel, each channel's plane from its first row to its last. The buffer
///   is walked once from start to end. [`ImageInput::write`] goes text by text and
///   touches one line in each of the channel planes per text, lines that lie a whole
///   plane apart (64 KiB at 64 rows);
/// - it remembers how many bytes each row holds, so that after a text only the positions
///   the previous text of that row filled and this one does not are set back to zero. A
///   row that holds no text any more is emptied the same way.
///
/// The other order was tried for speed (task 2.12 had measured its writer at 13.8 us per
/// log inside a run against 3 to 4 us for the codec's batch layout) and gains nothing:
/// on CSIC's 25,608 distinct texts, writers alone on one thread, 15 alternating passes,
/// 3.14 us per log against 3.21 us in `payload` mode and 3.75 against 3.71 in `whole`
/// mode, with the batch layout at 3.00 and 3.58
/// (`tests/byte_codec_speed/throughput.rs`, `csic_throughput_of_the_image_writers_on_one_thread`).
/// The layout of the image is not what made the writer slow in that measurement. The
/// type is kept as the session's buffer because it owns the image and the flags of its
/// texts and allocates nothing after it is made.
#[derive(Debug, Clone)]
pub struct RowImage {
    codec: ByteCodec,
    /// `lookups[c * 256 + byte]`.
    lookups: Box<[f32]>,
    rows: usize,
    input_bytes: usize,
    values: Box<[f32]>,
    /// The bytes read of each row's text, `rows * input_bytes`.
    ids: Box<[u8]>,
    /// `lengths[n]`: the values of row `n` from this position on are zero in every channel.
    lengths: Box<[usize]>,
    flags: Box<[TextInput]>,
    /// Rows that hold a text.
    used: usize,
}

impl RowImage {
    /// An all-zero image of `rows` rows for the codec's architecture.
    ///
    /// # Panics
    /// When `rows` is zero.
    pub fn new(codec: ByteCodec, rows: usize) -> Self {
        assert!(rows > 0, "an image has at least one row");
        let arch = *codec.arch();
        let channels = arch.channels as usize;
        let input_bytes = arch.input_bytes as usize;
        let mut lookups = Vec::with_capacity(channels * 256);
        for channel in 0..channels {
            for byte in 0..=255u8 {
                lookups.push(codec.table().value(byte, channel));
            }
        }
        Self {
            codec,
            lookups: lookups.into_boxed_slice(),
            rows,
            input_bytes,
            values: vec![0.0; channels * rows * input_bytes].into_boxed_slice(),
            ids: vec![0u8; rows * input_bytes].into_boxed_slice(),
            lengths: vec![0usize; rows].into_boxed_slice(),
            flags: vec![TextInput::default(); rows].into_boxed_slice(),
            used: 0,
        }
    }

    /// The codec whose mapping the image holds.
    pub fn codec(&self) -> &ByteCodec {
        &self.codec
    }

    /// The rows of the image.
    pub fn rows(&self) -> usize {
        self.rows
    }

    /// The shape of the image as a tensor: `[1, channels, rows, input_bytes]`.
    pub fn dims(&self) -> [i64; 4] {
        [
            1,
            i64::from(self.codec.arch().channels),
            self.rows as i64,
            self.input_bytes as i64,
        ]
    }

    /// Makes `texts` the rows of the image, text `n` as row `n`; the rows after them are
    /// empty inputs. Returns the flags of the texts, in order.
    ///
    /// # Panics
    /// When there are more texts than rows.
    pub fn fill(&mut self, texts: &[&str]) -> &[TextInput] {
        assert!(
            texts.len() <= self.rows,
            "{} texts for an image of {} rows",
            texts.len(),
            self.rows
        );
        let width = self.input_bytes;
        for (row, text) in texts.iter().enumerate() {
            let (read, flags) = self.codec.read(text);
            self.ids[row * width..row * width + read.len()].copy_from_slice(read);
            self.flags[row] = flags;
        }
        let used = texts.len();
        let lookups = self.lookups.as_chunks::<256>().0;
        for (lookup, plane) in lookups
            .iter()
            .zip(self.values.chunks_exact_mut(self.rows * width))
        {
            for row in 0..used {
                let new = self.flags[row].read_bytes;
                let old = self.lengths[row];
                let line = &mut plane[row * width..(row + 1) * width];
                let ids = &self.ids[row * width..row * width + new];
                for (value, id) in line[..new].iter_mut().zip(ids) {
                    *value = lookup[*id as usize];
                }
                if old > new {
                    line[new..old].fill(0.0);
                }
            }
            for row in used..self.used {
                plane[row * width..row * width + self.lengths[row]].fill(0.0);
            }
        }
        for row in 0..used {
            self.lengths[row] = self.flags[row].read_bytes;
        }
        for row in used..self.used {
            self.lengths[row] = 0;
        }
        self.used = used;
        &self.flags[..used]
    }

    /// The values of the image, one contiguous slice in the tensor's order.
    pub fn values(&self) -> &[f32] {
        &self.values
    }

    /// The flags of the texts the image holds.
    pub fn flags(&self) -> &[TextInput] {
        &self.flags[..self.used]
    }

    /// The heap bytes the buffer holds for as long as it lives, whatever the texts: the
    /// values (`channels * rows * input_bytes` floats), the codec's table and its copy in
    /// channel order, the bytes of one image's texts, and a length and the flags per row.
    pub fn held_bytes(&self) -> u64 {
        (std::mem::size_of_val(&*self.values)
            + std::mem::size_of_val(&*self.lookups)
            + std::mem::size_of_val(&*self.ids)
            + std::mem::size_of_val(&*self.lengths)
            + std::mem::size_of_val(&*self.flags)) as u64
            + self.codec.held_bytes()
    }
}

/// The vectors of an image's output `[1, dimension, rows, 1]`: for each of the first
/// `used` rows, `vector[d] = output[d * rows + n]`, L2-normalized, written to `vectors`
/// one after the other (`used * dimension` values).
///
/// Returns the first of those rows whose output cannot be made a unit vector, with the
/// length it had: zero, or not finite (a value that is not a number or infinite). All
/// rows are written either way; none when every row is a unit vector.
///
/// # Panics
/// When the lengths do not fit.
pub fn read_rows(
    output: &[f32],
    rows: usize,
    used: usize,
    vectors: &mut [f32],
) -> Option<(usize, f32)> {
    assert!(used <= rows && rows > 0, "{used} of {rows} rows");
    assert_eq!(
        output.len() % rows,
        0,
        "the output is not an image of {rows} rows"
    );
    let dimension = output.len() / rows;
    assert_eq!(vectors.len(), used * dimension, "the vector buffer");
    let mut no_unit_vector = None;
    for (n, vector) in vectors.chunks_exact_mut(dimension).enumerate() {
        for (d, value) in vector.iter_mut().enumerate() {
            *value = output[d * rows + n];
        }
        let length = l2_normalize(vector);
        if no_unit_vector.is_none() && !(length.is_finite() && length > 0.0) {
            no_unit_vector = Some((n, length));
        }
    }
    no_unit_vector
}
