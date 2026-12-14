//! Hardware gate of task 2.12, part 1: is every row right on the NPU (requirement 4.6)?
//!
//! Found with the trained model of task 2.1 on AMD Ryzen AI 1.9.0:
//!
//! - In the model's own layout, a batch along the first dimension, only the first text
//!   of a batch is computed right. The other rows are wrong from the first convolution
//!   on, by as much as different texts differ. A row's vector changed when all other
//!   rows changed (seen once, in an exploration that is not committed), while row 1
//!   keeps its vector when only rows 2 to 31 are exchanged (printed here): which rows
//!   a row depends on was not worked out.
//!   `in_the_batch_layout_only_the_first_row_is_right` records this and fails when it
//!   stops being true, so that a runtime release that repairs it is noticed.
//! - With the texts laid along the height of one image
//!   (`onnx_edit::with_rows_as_height`, no retraining), every row is bit-identical to
//!   the text encoded alone. `every_row_is_right_when_the_texts_are_rows_of_an_image` is
//!   the gate: identical rows in give identical rows out, and a text's vector depends
//!   neither on its row nor on the other texts. The tolerance is zero.
//!
//! Run on request, in release, one test at a time (see `npu_support` for the variables):
//!
//! ```text
//! $env:L2D_RUNTIME_DIR = "D:\Source\log2decision\runtime\ryzenai"
//! $env:L2D_SCIENCE_DIR = "D:\Source\log2decision\models\science-2.1"
//! $env:L2D_NPU_WORK_DIR = "D:\BuildArtifacts\log2decision\task-2.12"
//! cargo test --release -p l2d-encoder --test npu_rows -- --ignored --nocapture --test-threads=1
//! ```

#![cfg(windows)]

#[path = "../npu_support/mod.rs"]
mod npu_support;

use l2d_encoder::onnx_edit::{self, ELEMENT_FLOAT32, TensorInfo};
use l2d_encoder::{ByteCodec, EncoderPackage};
use npu_support::*;
use ort::session::Session;
use ort::value::TensorRef;

mod row_correctness;

const TAG: &str = "npu_rows";
/// The rows of an image in the gate: the size task 2.12 recommends for the session.
const ROWS: usize = 64;

fn run(session: &mut Session, name: &str, dims: &[i64], values: &[f32]) -> Vec<f32> {
    let tensor = TensorRef::from_array_view((dims.to_vec(), values)).unwrap();
    let outputs = session.run(ort::inputs![name => tensor]).unwrap();
    let (_, out) = outputs[0].try_extract_tensor::<f32>().unwrap();
    out.to_vec()
}

struct Fixture {
    rig: Rig,
    package: EncoderPackage,
    model: Vec<u8>,
    codec: ByteCodec,
    /// CSIC texts with a non-empty input.
    texts: Vec<String>,
    /// Output step of the model.
    step: f32,
}

fn fixture() -> Option<Fixture> {
    let rig = Rig::prepare(TAG)?;
    let science = directory_from(TAG, "L2D_SCIENCE_DIR", "the published model of task 2.1")?;
    let package = published_package(&rig, &science);
    // The bytes the package verified: the session is created from memory.
    let model = package
        .read_model()
        .unwrap_or_else(|error| panic!("{error}"));
    let codec = package.codec().clone();
    let texts: Vec<String> = csic_logs()
        .into_iter()
        .filter(|log| !codec.describe(&log.text).empty)
        .map(|log| log.text)
        .collect();
    println!(
        "{TAG}: encoder {}, {} CSIC texts with a non-empty input",
        package.identity(),
        texts.len()
    );
    let step = package.model().output_quantization.scale;
    Some(Fixture {
        rig,
        package,
        model,
        codec,
        texts,
        step,
    })
}

impl Fixture {
    fn probes(&self, count: usize, offset: usize) -> Vec<&str> {
        (0..count)
            .map(|i| {
                self.texts[(offset + i * (self.texts.len() / count)) % self.texts.len()].as_str()
            })
            .collect()
    }

    /// Each text alone through the batch-of-one model: the reference of both tests.
    fn alone(&self, texts: &[&str]) -> Vec<Vec<f32>> {
        let model = onnx_edit::with_batch(&self.model, 1).unwrap();
        let opened = self
            .rig
            .open(
                Model::Bytes(&model),
                &Open {
                    cache_key: "rows-batch-of-one",
                    fresh: true,
                    ..Open::default()
                },
            )
            .unwrap_or_else(|error| panic!("{error}"));
        let placement = opened.placement.expect("a placement report");
        assert_eq!((placement.npu_nodes, placement.cpu_nodes), (36, 2));
        let mut session = opened.session;
        let arch = self.codec.arch();
        let dims = [1, i64::from(arch.channels), 1, i64::from(arch.input_bytes)];
        let mut row = vec![0f32; arch.row_values()];
        texts
            .iter()
            .map(|text| {
                self.codec.encode_text(text, &mut row);
                run(&mut session, &self.package.model().input.name, &dims, &row)
            })
            .collect()
    }
}

/// (rows that are not bit-identical, largest element difference in output steps, lowest
/// cosine) of `rows` against their references.
fn against(rows: &[f32], reference: &[&Vec<f32>], step: f32) -> (usize, f32, f64) {
    let width = reference[0].len();
    let mut differing = 0;
    let mut largest = 0f32;
    let mut lowest = 1f64;
    for (row, right) in rows.chunks_exact(width).zip(reference) {
        if row != right.as_slice() {
            differing += 1;
        }
        for (a, b) in row.iter().zip(right.iter()) {
            largest = largest.max((a - b).abs() / step);
        }
        lowest = lowest.min(cosine(row, right));
    }
    (differing, largest, lowest)
}

fn quantiles(values: &mut [f64]) -> String {
    values.sort_by(f64::total_cmp);
    format!(
        "min {:.5}, 1 % {:.5}, 10 % {:.5}, median {:.5}, 90 % {:.5}, max {:.5}",
        values[0],
        quantile(values, 0.01),
        quantile(values, 0.10),
        quantile(values, 0.50),
        quantile(values, 0.90),
        values[values.len() - 1]
    )
}

fn unit(row: &[f32]) -> Vec<f32> {
    let mut vector = row.to_vec();
    l2d_encoder::encode::l2_normalize(&mut vector);
    vector
}
