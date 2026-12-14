//! Task 2.12, part 2: logs per second on the NPU from log text to L2-normalised vector,
//! with the trained model of task 2.1 on CSIC's distinct texts, in the layout in which
//! every row is right (the texts as rows of one image, `npu_rows/`).
//!
//! `throughput_from_text_to_vector` measures one setting after the other and prints a
//! table row for each: logs per second (median and range over the passes), where the
//! time goes, CPU seconds beside the NPU, memory. `L2D_NPU_SETTINGS` (comma-separated
//! parts of setting names) selects settings, `L2D_NPU_PASSES` the timed passes (default
//! 5). `start_up_and_the_provider_cache` measures cold and warm starts and what the
//! cache key must hold. Run on request, in release:
//!
//! ```text
//! cargo test --release -p l2d-encoder --test npu_throughput -- --ignored --nocapture --test-threads=1
//! ```

#![cfg(windows)]

#[path = "../npu_support/mod.rs"]
mod npu_support;

use std::time::Instant;

use l2d_encoder::encode::{ImageInput, dequantize_uint8, read_rows};
use l2d_encoder::onnx_edit::{self, QuantizedEnds};
use l2d_encoder::{ByteCodec, ModelInterface};
use npu_support::*;
use ort::memory::Allocator;
use ort::value::{Tensor, TensorRef};

mod provider_cache;
mod throughput;

const TAG: &str = "npu_throughput";
/// The rows per image the other settings are compared at.
const ROWS: usize = 64;

struct Fixture {
    rig: Rig,
    model: Vec<u8>,
    interface: ModelInterface,
    codec: ByteCodec,
    texts: Vec<String>,
}

fn fixture() -> Option<Fixture> {
    let rig = Rig::prepare(TAG)?;
    let science = directory_from(TAG, "L2D_SCIENCE_DIR", "the published model of task 2.1")?;
    let package = published_package(&rig, &science);
    let model = package
        .read_model()
        .unwrap_or_else(|error| panic!("{error}"));
    let texts: Vec<String> = csic_logs().into_iter().map(|log| log.text).collect();
    println!(
        "{TAG}: encoder {}, {} distinct CSIC texts ({} bytes)",
        package.identity(),
        texts.len(),
        texts.iter().map(String::len).sum::<usize>()
    );
    Some(Fixture {
        rig,
        interface: package.model().clone(),
        codec: package.codec().clone(),
        model,
        texts,
    })
}

/// One measured setting: what a pass over the texts cost.
struct Measured {
    name: String,
    ready_seconds: f64,
    placement: String,
    /// Logs per second of each timed pass.
    rates: Vec<f64>,
    stages: Stages,
    cpu_seconds_per_million: f64,
    checksum: f64,
}

fn report(measured: &Measured, logs_per_pass: usize) {
    let mut rates = measured.rates.clone();
    rates.sort_by(f64::total_cmp);
    let (working, peak, commit) = process_memory();
    let share = |part: f64| 100.0 * part / measured.stages.total().max(1e-12);
    println!(
        "{TAG}: | {} | {:.0} | {:.0} to {:.0} | {:.0} | {:.1} / {:.1} / {:.1} / {:.1} | {:.1} | \
         {} | {:.2} | {:.0} / {:.0} / {:.0} | {:.4} |",
        measured.name,
        rates[rates.len() / 2],
        rates[0],
        rates[rates.len() - 1],
        measured.stages.total() * 1e9 / (logs_per_pass * measured.rates.len()) as f64,
        share(measured.stages.codec),
        share(measured.stages.hand),
        share(measured.stages.run),
        share(measured.stages.read),
        measured.cpu_seconds_per_million,
        measured.placement,
        measured.ready_seconds,
        mib(working),
        mib(peak),
        mib(commit),
        measured.checksum
    );
}

fn passes() -> usize {
    std::env::var("L2D_NPU_PASSES")
        .ok()
        .and_then(|value| value.parse().ok())
        .unwrap_or(5)
}

fn selected(name: &str) -> bool {
    match std::env::var("L2D_NPU_SETTINGS") {
        Ok(list) if !list.is_empty() => list.split(',').any(|part| name.contains(part.trim())),
        _ => true,
    }
}

fn placement_text(placement: &Option<Placement>) -> String {
    placement
        .as_ref()
        .map(|p| format!("{} NPU, {} CPU", p.npu_nodes, p.cpu_nodes))
        .unwrap_or_else(|| "no report".into())
}

/// Times `pass` (one pass over all texts; it returns the vectors' checksum) after one
/// untimed pass.
fn timed(
    name: &str,
    ready_seconds: f64,
    placement: String,
    logs: usize,
    mut pass: impl FnMut(&mut Stages) -> f64,
) -> Measured {
    let checksum = pass(&mut Stages::default());
    let mut stages = Stages::default();
    let mut rates = Vec::new();
    let cpu_before = process_cpu_seconds();
    for _ in 0..passes() {
        let started = Instant::now();
        let again = pass(&mut stages);
        rates.push(logs as f64 / started.elapsed().as_secs_f64());
        assert_eq!(again, checksum, "{name}: a pass gave other vectors");
    }
    let cpu = process_cpu_seconds() - cpu_before;
    Measured {
        name: name.to_string(),
        ready_seconds,
        placement,
        cpu_seconds_per_million: cpu * 1e6 / (logs * rates.len()) as f64,
        rates,
        stages,
        checksum,
    }
}

fn checksum(vectors: &[f32]) -> f64 {
    vectors
        .iter()
        .enumerate()
        .map(|(at, value)| f64::from(*value) * (1.0 + (at % 97) as f64))
        .sum()
}

fn repeated_image(fixture: &Fixture, texts: &[&str], logs: usize) -> String {
    // --- The run alone: the same image again and again, no text encoded in between. ---
    let name = format!("rows {ROWS}, float input, the run alone (one image repeated)");
    if selected(&name) {
        let key = format!("throughput-h{ROWS}");
        let mut encoder = HeightEncoder::open(
            &fixture.rig,
            &fixture.model,
            &fixture.codec,
            ROWS,
            &Open {
                cache_key: &key,
                ..Open::default()
            },
        )
        .unwrap_or_else(|error| panic!("{name}: {error}"));
        // `raw_again` runs the image that `raw` wrote last.
        encoder.raw(&texts[..ROWS]);
        let images = logs / ROWS;
        let placement = placement_text(&encoder.placement);
        let ready = encoder.ready_seconds;
        let measured = timed(&name, ready, placement, images * ROWS, |stages| {
            let mut sum = 0.0;
            let started = Instant::now();
            for _ in 0..images {
                sum += f64::from(encoder.raw_again()[0]);
            }
            stages.run += started.elapsed().as_secs_f64();
            sum
        });
        report(&measured, images * ROWS);
    }
    name
}
