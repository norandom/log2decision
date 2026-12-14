//! Reference-vector and throughput checks from The tests section.
//! The section banner is in `graph_checks.rs`.

use super::*;

/// Encodes every text of the fixture, writes the vectors and patch counts for the
/// comparison with the Python 8-bit reference (`hg_run.py npu-compare`), compares them
/// here as well, and measures logs per second from text to unit vector.
#[test]
#[ignore = "needs the NPU and the fixture of task 2.16; run on request"]
fn vectors_against_the_reference_and_throughput() {
    let _resources =
        npu_support::resources::Measurement::start("hierarchical NPU throughput", true)
            .with_process_memory(npu_support::process_memory);
    let Some(fixture) = fixture() else { return };
    let layout = &fixture.layout;
    let images = layout.table_width * layout.byte_rows * layout.input_bytes
        + layout.features * layout.patch_rows * layout.patch_limit
        + 8 * layout.input_bytes
        + layout.byte_rows
        + layout.patch_rows;
    npu_support::resources::reserve(
        4 * images as u64 * 8
            + fixture.texts.len() as u64
                * (8 * layout.dimension as u64 * 4 + 8 * layout.patch_limit as u64 * 8 + 128)
            + 4 * 1024 * 1024,
        "hierarchical images, patch scratch, recorded starts and output copies",
    );
    let mut hierarchy = Hierarchy::open(&fixture, false);
    let dimension = fixture.layout.dimension;
    let texts = refs(&fixture.texts);

    let (mut vectors, mut patches) = (Vec::new(), Vec::new());
    let mut seconds = Seconds::default();
    hierarchy.record_starts = true;
    hierarchy.encode(&texts, &mut vectors, &mut patches, &mut seconds);
    hierarchy.record_starts = false;
    println!(
        "{TAG}: first pass (untimed for the range): {:.0} logs/s",
        texts.len() as f64 / seconds.total()
    );
    let write = |name: &str, bytes: Vec<u8>| {
        let path = fixture.dir.join(name);
        std::fs::write(&path, bytes).unwrap_or_else(|error| panic!("{}: {error}", path.display()));
    };
    let raw = fixture.layout.line_positions;
    write(
        "npu-starts.u32",
        hierarchy
            .recorded_starts
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect(),
    );
    write(
        if raw { "npu-raw.f32" } else { "npu.f32" },
        vectors
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect(),
    );
    write(
        "npu-patches.u32",
        patches
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect(),
    );

    let reference = floats(&read(&fixture.dir.join(if raw {
        "reference-raw.f32"
    } else {
        "reference.f32"
    })));
    assert_eq!(reference.len(), vectors.len());
    let mut cosines: Vec<f64> = vectors
        .chunks_exact(dimension)
        .zip(reference.chunks_exact(dimension))
        .map(|(a, b)| cosine(a, b))
        .collect();
    let identical = vectors
        .chunks_exact(dimension)
        .zip(reference.chunks_exact(dimension))
        .filter(|(a, b)| a == b)
        .count();
    cosines.sort_by(f64::total_cmp);
    println!(
        "{TAG}: RESULT reference: {} texts; bit-identical to the Python 8-bit reference {identical}; \
         cosine min {:.6}, p01 {:.6}, median {:.6}; below 0.999: {}, below 0.99: {}",
        texts.len(),
        cosines[0],
        quantile(&cosines, 0.01),
        quantile(&cosines, 0.5),
        cosines.iter().filter(|c| **c < 0.999).count(),
        cosines.iter().filter(|c| **c < 0.99).count()
    );

    // A second pass must give the same bits.
    let (mut again, mut again_patches) = (Vec::new(), Vec::new());
    let mut passes = Vec::new();
    for pass in 0..5 {
        again.clear();
        again_patches.clear();
        let mut seconds = Seconds::default();
        let cpu = process_cpu_seconds();
        hierarchy.encode(&texts, &mut again, &mut again_patches, &mut seconds);
        let cpu = process_cpu_seconds() - cpu;
        let rate = texts.len() as f64 / seconds.total();
        let share = |part: f64| 100.0 * part / seconds.total();
        println!(
            "{TAG}: pass {pass}: {rate:.0} logs/s ({:.1} us per log: writing the byte image {:.0} %, \
             byte graph {:.0} %, entropy, patches and pooling {:.0} %, line graph {:.0} %, reading \
             {:.0} %); process CPU {:.1} s per million logs",
            1e6 / rate,
            share(seconds.write),
            share(seconds.byte_run),
            share(seconds.between),
            share(seconds.line_run),
            share(seconds.read),
            cpu / texts.len() as f64 * 1e6
        );
        passes.push(rate);
        assert!(
            again == vectors && again_patches == patches,
            "pass {pass} gave other bits"
        );
    }
    passes.sort_by(f64::total_cmp);
    let (working_set, peak, private) = process_memory();
    println!(
        "{TAG}: RESULT throughput: {:.0} to {:.0} logs/s over 5 passes of {} texts (median {:.0}); \
         requirement 4.2 asks for 1,000; working set {:.0} MiB, peak {:.0} MiB, private {:.0} MiB",
        passes[0],
        passes[4],
        texts.len(),
        passes[2],
        mib(working_set),
        mib(peak),
        mib(private)
    );
    assert!(
        passes[0] >= 1000.0 || cfg!(debug_assertions),
        "below 1,000 logs per second"
    );
}
