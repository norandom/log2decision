//! Patch boundaries, pooling and inference across the two graphs.
//! Uses the intermediate image buffers and timers from the binary root.

use super::*;

// ---------------------------------------------------------------------------------------
// The patchers and the pooling: plain arithmetic between the two graphs
// ---------------------------------------------------------------------------------------

/// Splits patches longer than `max_patch` into chunks of that length and keeps the first
/// `limit` starts (the bytes of later patches fall into the last one). `starts` holds
/// the start of every patch of a line of `n` bytes, the first being 0.
fn finish_starts(
    starts: &mut Vec<usize>,
    n: usize,
    max_patch: usize,
    limit: usize,
    scratch: &mut Vec<usize>,
) {
    scratch.clear();
    for (index, &start) in starts.iter().enumerate() {
        let end = starts.get(index + 1).copied().unwrap_or(n);
        let mut at = start;
        while at < end {
            scratch.push(at);
            at += max_patch;
        }
    }
    scratch.truncate(limit);
    std::mem::swap(starts, scratch);
}

fn starts_of(
    layout: &Layout,
    text: &[u8],
    entropy: &[f64],
    starts: &mut Vec<usize>,
    scratch: &mut Vec<usize>,
) {
    let n = text.len();
    starts.clear();
    if n == 0 {
        return;
    }
    starts.push(0);
    match layout.patcher.as_str() {
        "fixed" => starts.extend((layout.stride..n).step_by(layout.stride)),
        "delimiter" => {
            let min_len = layout.setting as usize;
            let mut last = 0;
            for (t, byte) in text.iter().enumerate().take(n - 1) {
                if layout.delimiter[usize::from(*byte)] && t + 1 - last >= min_len {
                    starts.push(t + 1);
                    last = t + 1;
                }
            }
        }
        // `entropy[t]` is the entropy of the prediction of byte t + 1.
        "entropy-jump" => {
            for t in 1..n.saturating_sub(1) {
                if entropy[t] - entropy[t - 1] > layout.setting {
                    starts.push(t + 1);
                }
            }
        }
        "entropy-global" => {
            for (t, value) in entropy.iter().enumerate().take(n - 1) {
                if *value > layout.setting {
                    starts.push(t + 1);
                }
            }
        }
        other => panic!("unknown patcher {other}"),
    }
    finish_starts(starts, n, layout.max_patch, layout.patch_limit, scratch);
}

impl Seconds {
    pub(super) fn total(&self) -> f64 {
        self.write + self.byte_run + self.between + self.line_run + self.read
    }
}

impl ByteImage {
    pub(super) fn write(&mut self, layout: &Layout, table: &[f32], texts: &[&[u8]]) {
        let (rows, width, channels) = (layout.byte_rows, layout.input_bytes, layout.table_width);
        for row in 0..rows {
            let text: &[u8] = texts.get(row).copied().unwrap_or(&[]);
            let stale = self.written[row];
            for channel in 0..channels {
                let at = channel * rows * width + row * width;
                let line = &mut self.values[at..at + width];
                for (value, byte) in line.iter_mut().zip(text) {
                    *value = table[usize::from(*byte) * channels + channel];
                }
                if stale > text.len() {
                    line[text.len()..stale].fill(0.0);
                }
            }
            self.written[row] = text.len();
        }
    }
}

impl Between {
    /// The entropy (natural log) of the softmax of the 256 logits at each of the first
    /// `n` positions of row `row`. The graph gives the logits as relu(logit + 12) in 8
    /// bits with zero point 0, so a value is a whole number of steps from 0 to 255 and
    /// the exponentials come from a table of 256 entries: with q the steps of a class,
    /// s the step and Z the sum of exp(q s), the entropy is ln Z - s sum(q exp(q s)) / Z.
    fn entropies(&mut self, logits: &[f32], row: usize, n: usize) {
        let (rows, width) = (self.layout.byte_rows, self.layout.input_bytes);
        let scale = self
            .layout
            .logit_scale
            .expect("the layout names the step of the logits");
        let inverse = 1.0 / scale;
        let total = &mut self.total[..n];
        let weighted = &mut self.weighted[..n];
        total.fill(0.0);
        weighted.fill(0.0);
        for class in 0..256 {
            let at = class * rows * width + row * width;
            let values = &logits[at..at + n];
            for ((value, total), weighted) in
                values.iter().zip(total.iter_mut()).zip(weighted.iter_mut())
            {
                let [exp, exp_times_steps] =
                    self.exp_table[((value * inverse + 0.5) as usize).min(255)];
                *total += exp;
                *weighted += exp_times_steps;
            }
        }
        for t in 0..n {
            self.entropy[t] = total[t].ln() - f64::from(scale) * weighted[t] / total[t];
        }
    }

    /// The patch boundaries of `text` (its entropies are in `self.entropy`).
    fn cut(&mut self, text: &[u8]) {
        let mut starts = std::mem::take(&mut self.starts);
        let mut scratch = std::mem::take(&mut self.scratch);
        starts_of(
            &self.layout,
            text,
            &self.entropy[..text.len()],
            &mut starts,
            &mut scratch,
        );
        self.starts = starts;
        self.scratch = scratch;
    }

    /// The mean of the byte features of each patch of the line in row `byte_row` of the
    /// byte graph's output, written as row `patch_row` of the patch image. Returns the
    /// number of patches.
    fn pool(&mut self, features: &[f32], byte_row: usize, patch_row: usize, n: usize) -> usize {
        let (rows, width) = (self.layout.byte_rows, self.layout.input_bytes);
        let (patch_rows, limit) = (self.layout.patch_rows, self.layout.patch_limit);
        let patches = self.starts.len();
        let stale = self.patch_written[patch_row];
        for channel in 0..self.layout.features {
            let from = channel * rows * width + byte_row * width;
            let to = channel * patch_rows * limit + patch_row * limit;
            for patch in 0..patches {
                let start = self.starts[patch];
                let end = self.starts.get(patch + 1).copied().unwrap_or(n);
                let sum: f64 = features[from + start..from + end]
                    .iter()
                    .map(|value| f64::from(*value))
                    .sum();
                self.patch_image[to + patch] = (sum / (end - start) as f64) as f32;
            }
            if stale > patches {
                self.patch_image[to + patches..to + stale].fill(0.0);
            }
        }
        self.patch_written[patch_row] = patches;
        patches
    }
}

impl Hierarchy {
    pub(super) fn open(fixture: &Fixture, fresh: bool) -> Self {
        let layout = fixture.layout.clone();
        let byte = open_graph(&fixture.rig, "byte", &fixture.byte_model, fresh)
            .unwrap_or_else(|error| panic!("{error}"));
        let line = open_graph(&fixture.rig, "line", &fixture.line_model, fresh)
            .unwrap_or_else(|error| panic!("{error}"));
        assert_eq!(
            byte.dims,
            [
                1,
                layout.table_width as i64,
                layout.byte_rows as i64,
                layout.input_bytes as i64
            ]
        );
        assert_eq!(
            line.dims,
            [
                1,
                layout.features as i64,
                layout.patch_rows as i64,
                layout.patch_limit as i64
            ]
        );
        let with_entropy = layout.patcher.starts_with("entropy");
        assert_eq!(byte.outputs.len(), if with_entropy { 2 } else { 1 });
        let scale = f64::from(layout.logit_scale.unwrap_or(1.0));
        let exp_table = layout.exp_table.clone().unwrap_or_else(|| {
            (0..256)
                .map(|q| {
                    let exp = (f64::from(q) * scale).exp();
                    [exp, f64::from(q) * exp]
                })
                .collect()
        });
        Self {
            record_starts: false,
            recorded_starts: Vec::new(),
            table: fixture.table.clone(),
            byte,
            line,
            byte_image: ByteImage {
                values: vec![0.0; layout.table_width * layout.byte_rows * layout.input_bytes],
                written: vec![0; layout.byte_rows],
            },
            between: Between {
                patch_image: vec![0.0; layout.features * layout.patch_rows * layout.patch_limit],
                patch_written: vec![0; layout.patch_rows],
                exp_table,
                total: vec![0.0; layout.input_bytes],
                weighted: vec![0.0; layout.input_bytes],
                entropy: vec![0.0; layout.input_bytes],
                starts: Vec::new(),
                scratch: Vec::new(),
                layout,
            },
        }
    }

    /// Unit vectors and patch counts of `texts`, appended, from text to unit vector.
    pub(super) fn encode(
        &mut self,
        texts: &[&[u8]],
        vectors: &mut Vec<f32>,
        patches: &mut Vec<u32>,
        seconds: &mut Seconds,
    ) {
        let Self {
            table,
            byte,
            line,
            byte_image,
            between,
            record_starts,
            recorded_starts,
        } = self;
        let layout = between.layout.clone();
        let (byte_rows, patch_rows, dimension) =
            (layout.byte_rows, layout.patch_rows, layout.dimension);
        let with_entropy = layout.patcher.starts_with("entropy");
        for image in texts.chunks(patch_rows) {
            for (part_index, part) in image.chunks(byte_rows).enumerate() {
                let begun = Instant::now();
                byte_image.write(&layout, table, part);
                let written = Instant::now();
                let tensor =
                    TensorRef::from_array_view((byte.dims.clone(), &byte_image.values[..]))
                        .unwrap();
                let outputs = byte
                    .session
                    .run(ort::inputs![byte.input.as_str() => tensor])
                    .unwrap_or_else(|error| panic!("the byte graph failed: {error}"));
                let ran = Instant::now();
                // The outputs are read in place, not copied.
                let (_, features) = outputs[0].try_extract_tensor::<f32>().unwrap();
                let logits =
                    with_entropy.then(|| outputs[1].try_extract_tensor::<f32>().unwrap().1);
                for (row, text) in part.iter().enumerate() {
                    if let Some(logits) = logits {
                        between.entropies(logits, row, text.len());
                    }
                    between.cut(text);
                    if *record_starts {
                        recorded_starts.extend(between.starts.iter().map(|s| *s as u32));
                    }
                    let count =
                        between.pool(features, row, part_index * byte_rows + row, text.len());
                    patches.push(count as u32);
                }
                let pooled = Instant::now();
                seconds.write += (written - begun).as_secs_f64();
                seconds.byte_run += (ran - written).as_secs_f64();
                seconds.between += (pooled - ran).as_secs_f64();
            }
            let begun = Instant::now();
            // Rows of the patch image after this image's last line hold no line.
            for row in image.len()..patch_rows {
                between.starts.clear();
                between.pool(&[], 0, row, 0);
            }
            let cleared = Instant::now();
            let at = vectors.len();
            vectors.resize(at + image.len() * dimension, 0.0);
            let tensor =
                TensorRef::from_array_view((line.dims.clone(), &between.patch_image[..])).unwrap();
            let outputs = line
                .session
                .run(ort::inputs![line.input.as_str() => tensor])
                .unwrap_or_else(|error| panic!("the line graph failed: {error}"));
            let ran = Instant::now();
            let (_, out) = outputs[0].try_extract_tensor::<f32>().unwrap();
            if layout.line_positions {
                // Task 2.17: `[1, D, rows, P]`; the mean over the line's real patches,
                // float64 sums in position order, the raw vector kept.
                let limit = layout.patch_limit;
                let counts = &patches[patches.len() - image.len()..];
                for (n, vector) in vectors[at..].chunks_exact_mut(dimension).enumerate() {
                    let count = counts[n] as usize;
                    for (d, value) in vector.iter_mut().enumerate() {
                        let from = d * patch_rows * limit + n * limit;
                        let mut sum = 0f64;
                        for position in &out[from..from + count] {
                            sum += f64::from(*position);
                        }
                        *value = (sum / count.max(1) as f64) as f32;
                    }
                }
            } else {
                for (n, vector) in vectors[at..].chunks_exact_mut(dimension).enumerate() {
                    for (d, value) in vector.iter_mut().enumerate() {
                        *value = out[d * patch_rows + n];
                    }
                    l2_normalize(vector);
                }
            }
            seconds.between += (cleared - begun).as_secs_f64();
            seconds.line_run += (ran - cleared).as_secs_f64();
            seconds.read += ran.elapsed().as_secs_f64();
        }
    }
}

pub(super) fn refs(texts: &[Vec<u8>]) -> Vec<&[u8]> {
    texts.iter().map(Vec::as_slice).collect()
}
