//! An image encoder and its stage measurements for NPU tests.
//! Handles floats in the height-layout images.

use super::*;

/// Seconds spent in each stage of encoding, summed over the images of a pass.
#[derive(Debug, Clone, Copy, Default)]
pub struct Stages {
    /// Text to bytes and table lookup, into the image buffer.
    pub codec: f64,
    /// Handing the buffer to the runtime (building the tensor that borrows it).
    pub hand: f64,
    /// The run: the provider's two CPU nodes and the NPU.
    pub run: f64,
    /// Reading the output: de-interleaving the rows and normalising.
    pub read: f64,
}

impl Stages {
    pub fn total(&self) -> f64 {
        self.codec + self.hand + self.run + self.read
    }
}

/// The encoder as task 2.12 found it right and fast: the model rewritten so that the
/// texts are the rows of one image (`onnx_edit::with_rows_as_height`), opened on the NPU
/// from memory, the float image lent to the runtime without a copy, one buffer reused.
/// This is what task 2.6 turns into `EncoderSession`.
pub struct HeightEncoder {
    pub session: Session,
    pub codec: l2d_encoder::ByteCodec,
    pub rows: usize,
    pub width: usize,
    pub ready_seconds: f64,
    pub compiled: bool,
    pub placement: Option<Placement>,
    image: l2d_encoder::encode::ImageInput<f32>,
    values: Vec<f32>,
    /// Rows of the buffer that hold a text from the previous image.
    written: usize,
    input: String,
}

impl HeightEncoder {
    /// `model` is the trained 8-bit model in its batch layout; `how.cache_key` names the
    /// compiled model.
    pub fn open(
        rig: &Rig,
        model: &[u8],
        codec: &l2d_encoder::ByteCodec,
        rows: usize,
        how: &Open<'_>,
    ) -> Result<Self, String> {
        let interface =
            l2d_encoder::ModelInterface::from_onnx(model).map_err(|error| error.to_string())?;
        let edited = l2d_encoder::onnx_edit::with_rows_as_height(model, rows as u32)
            .map_err(|error| error.to_string())?;
        let opened = rig.open(Model::Bytes(&edited), how)?;
        let image = l2d_encoder::encode::ImageInput::float(codec);
        Ok(Self {
            session: opened.session,
            codec: codec.clone(),
            rows,
            width: interface.output.shape[1] as usize,
            ready_seconds: opened.seconds,
            compiled: opened.compiled,
            placement: opened.placement,
            values: vec![0.0; image.image_values(rows)],
            image,
            written: 0,
            input: interface.input.name,
        })
    }

    fn dims(&self) -> Vec<i64> {
        let arch = self.codec.arch();
        vec![
            1,
            i64::from(arch.channels),
            self.rows as i64,
            i64::from(arch.input_bytes),
        ]
    }

    fn fill(&mut self, texts: &[&str]) {
        assert!(texts.len() <= self.rows);
        for (row, text) in texts.iter().enumerate() {
            self.image
                .write(&self.codec, text, self.rows, row, &mut self.values);
        }
        for row in texts.len()..self.written {
            self.image.clear_row(self.rows, row, &mut self.values);
        }
        self.written = texts.len();
    }

    /// The model's own output for up to `rows` texts, one row after the other, not
    /// normalised: for comparing bit for bit.
    pub fn raw(&mut self, texts: &[&str]) -> Vec<f32> {
        self.fill(texts);
        let dims = self.dims();
        let tensor = ort::value::TensorRef::from_array_view((dims, &self.values[..])).unwrap();
        let outputs = self
            .session
            .run(ort::inputs![self.input.as_str() => tensor])
            .unwrap_or_else(|error| panic!("inference failed: {error}"));
        let (_, out) = outputs[0].try_extract_tensor::<f32>().unwrap();
        let mut rows = vec![0f32; texts.len() * self.width];
        for (n, row) in rows.chunks_exact_mut(self.width).enumerate() {
            for (d, value) in row.iter_mut().enumerate() {
                *value = out[d * self.rows + n];
            }
        }
        rows
    }

    /// Runs the image that is in the buffer once more and returns the first values of
    /// its output: the cost of a run without any text being encoded.
    pub fn raw_again(&mut self) -> [f32; 4] {
        let dims = self.dims();
        let tensor = ort::value::TensorRef::from_array_view((dims, &self.values[..])).unwrap();
        let outputs = self
            .session
            .run(ort::inputs![self.input.as_str() => tensor])
            .unwrap_or_else(|error| panic!("inference failed: {error}"));
        let (_, out) = outputs[0].try_extract_tensor::<f32>().unwrap();
        [out[0], out[1], out[2], out[3]]
    }

    /// The L2-normalised vectors of `texts`, in order, appended to `vectors`.
    pub fn encode(&mut self, texts: &[&str], vectors: &mut Vec<f32>, stages: &mut Stages) {
        let dims = self.dims();
        for image in texts.chunks(self.rows) {
            let started = Instant::now();
            self.fill(image);
            let filled = Instant::now();
            let tensor =
                ort::value::TensorRef::from_array_view((dims.clone(), &self.values[..])).unwrap();
            let handed = Instant::now();
            let outputs = self
                .session
                .run(ort::inputs![self.input.as_str() => tensor])
                .unwrap_or_else(|error| panic!("inference failed: {error}"));
            let ran = Instant::now();
            let (_, out) = outputs[0].try_extract_tensor::<f32>().unwrap();
            let at = vectors.len();
            vectors.resize(at + image.len() * self.width, 0.0);
            l2d_encoder::encode::read_rows(out, self.rows, image.len(), &mut vectors[at..]);
            let read = Instant::now();
            stages.codec += (filled - started).as_secs_f64();
            stages.hand += (handed - filled).as_secs_f64();
            stages.run += (ran - handed).as_secs_f64();
            stages.read += (read - ran).as_secs_f64();
        }
    }
}
