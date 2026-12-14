//! Batches texts into reusable images around an image model.
//! Collects normalized vectors, input flags, and encoding timings.

use std::time::Instant;

use crate::codec::{ByteCodec, TextInput};
use crate::encode::{self, RowImage};

use super::{EncoderError, ImageEncoder};

// ---------------------------------------------------------------------------------------
// Encoding, without the device
// ---------------------------------------------------------------------------------------

/// Whatever computes the model on one image. The tool has one implementation, the
/// session on the NPU; the trait is the seam that lets everything around the model (the
/// images, the order, the flags, the last image that is not full, the normalisation) be
/// tested on a host without the device.
pub trait ImageModel {
    /// Runs the model on `image` (`[1, channels, rows, input_bytes]`) and writes its
    /// output `[1, dimension, rows, 1]` to `output`: `output[d * rows + n]` is element
    /// `d` of row `n`.
    fn run(&mut self, image: &RowImage, output: &mut [f32]) -> Result<(), EncoderError>;
}

/// One encoded text.
#[derive(Debug, Clone, PartialEq)]
pub struct Encoded {
    /// The L2-normalized vector, of the encoder identity's dimension.
    pub vector: Vec<f32>,
    /// What the codec did with the text: both truncation flags of requirement 1.5
    /// ([`TextInput::truncated`], [`TextInput::text_longer_than_input`]) and whether the
    /// input was empty.
    pub input: TextInput,
}

/// What an encoder did so far.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct EncodeStats {
    /// Texts encoded.
    pub texts: u64,
    /// Images run; the last image of a call may hold fewer texts than rows.
    pub images: u64,
    /// Seconds inside the encoding calls, from the texts to the unit vectors in the
    /// caller's hands: the end-to-end time of the logs per second.
    pub seconds: f64,
    /// Of those: writing the images, the runs, and reading and normalising the output.
    pub write_seconds: f64,
    pub run_seconds: f64,
    pub read_seconds: f64,
}

impl EncodeStats {
    /// Texts per second of encoding, end to end; none before the first text.
    pub fn logs_per_second(&self) -> Option<f64> {
        (self.texts > 0 && self.seconds > 0.0).then(|| self.texts as f64 / self.seconds)
    }
}

impl<M: ImageModel> ImageEncoder<M> {
    /// # Panics
    /// When `dimension` or `rows` is zero.
    pub fn new(codec: ByteCodec, dimension: usize, rows: usize, model: M) -> Self {
        assert!(dimension > 0, "a vector has at least one element");
        Self {
            model,
            image: RowImage::new(codec, rows),
            dimension,
            output: vec![0.0; dimension * rows].into_boxed_slice(),
            vectors: vec![0.0; rows * dimension].into_boxed_slice(),
            stats: EncodeStats::default(),
        }
    }

    pub fn rows(&self) -> usize {
        self.image.rows()
    }

    pub fn dimension(&self) -> usize {
        self.dimension
    }

    pub fn codec(&self) -> &ByteCodec {
        self.image.codec()
    }

    pub fn stats(&self) -> &EncodeStats {
        &self.stats
    }

    /// The heap bytes the encoder's own buffers hold for as long as it lives, whatever
    /// the texts: the image buffer ([`RowImage::held_bytes`]), one image's output and one
    /// image's vectors. What the model holds is not counted.
    pub fn held_bytes(&self) -> u64 {
        self.image.held_bytes()
            + (std::mem::size_of_val(&*self.output) + std::mem::size_of_val(&*self.vectors)) as u64
    }

    /// Runs the model once on an image without a text and drops the output. Not counted
    /// in the statistics.
    pub(super) fn probe(&mut self) -> Result<(), EncoderError> {
        self.image.fill(&[]);
        self.model.run(&self.image, &mut self.output)
    }

    /// Encodes `texts` and hands each text's unit vector and flags to `each`, in the
    /// order of the texts. When a run fails, or the model's output for a text is all
    /// zeros or not finite, the texts of the images before it were handed over already.
    pub fn encode_each(
        &mut self,
        texts: &[&str],
        mut each: impl FnMut(&[f32], TextInput),
    ) -> Result<(), EncoderError> {
        let started = Instant::now();
        let rows = self.image.rows();
        let mut outcome = Ok(());
        for (index, image) in texts.chunks(rows).enumerate() {
            let begun = Instant::now();
            self.image.fill(image);
            let written = Instant::now();
            self.stats.write_seconds += (written - begun).as_secs_f64();
            if let Err(error) = self.model.run(&self.image, &mut self.output) {
                outcome = Err(error);
                break;
            }
            let ran = Instant::now();
            self.stats.run_seconds += (ran - written).as_secs_f64();
            let vectors = &mut self.vectors[..image.len() * self.dimension];
            let no_unit_vector = encode::read_rows(&self.output, rows, image.len(), vectors);
            self.stats.read_seconds += ran.elapsed().as_secs_f64();
            // An output that is all zeros or not finite has no direction: it is an
            // error of the run, not a vector, and no text of its image is handed over.
            if let Some((row, length)) = no_unit_vector {
                outcome = Err(EncoderError::Failed {
                    detail: format!(
                        "the model's output for text {} of this call (from 0; row {row} of \
                         its image) has the length {length} and cannot be a unit vector",
                        index * rows + row
                    ),
                });
                break;
            }
            for (vector, flags) in vectors.chunks_exact(self.dimension).zip(self.image.flags()) {
                each(vector, *flags);
            }
            self.stats.images += 1;
            self.stats.texts += image.len() as u64;
        }
        self.stats.seconds += started.elapsed().as_secs_f64();
        outcome
    }

    /// One entry per text, in the order of the texts.
    pub fn encode(&mut self, texts: &[&str]) -> Result<Vec<Encoded>, EncoderError> {
        let mut encoded = Vec::with_capacity(texts.len());
        self.encode_each(texts, |vector, input| {
            encoded.push(Encoded {
                vector: vector.to_vec(),
                input,
            })
        })?;
        Ok(encoded)
    }

    /// Appends the vectors of `texts` to `vectors`, one after the other
    /// ([`ImageEncoder::dimension`] values per text), and their flags to `flags`. When a
    /// run fails, both are left as long as they were.
    pub fn encode_into(
        &mut self,
        texts: &[&str],
        vectors: &mut Vec<f32>,
        flags: &mut Vec<TextInput>,
    ) -> Result<(), EncoderError> {
        let (vectors_before, flags_before) = (vectors.len(), flags.len());
        vectors.reserve(texts.len() * self.dimension);
        flags.reserve(texts.len());
        let outcome = self.encode_each(texts, |vector, input| {
            vectors.extend_from_slice(vector);
            flags.push(input);
        });
        if outcome.is_err() {
            vectors.truncate(vectors_before);
            flags.truncate(flags_before);
        }
        outcome
    }
}
