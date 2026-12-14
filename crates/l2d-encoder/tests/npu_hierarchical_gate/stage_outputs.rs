//! Stage-output checks from The tests section.
//! The section banner is in `graph_checks.rs`.

use super::*;

/// Writes what each stage gives on the NPU for the first lines of the fixture, so that
/// `hg_run.py npu-stages` can say at which stage the NPU and the Python 8-bit reference
/// part: the byte graph's outputs for the first image, the patch image of the first
/// lines, and the line graph's raw output for it.
#[test]
#[ignore = "needs the NPU and the fixture of task 2.16; run on request"]
fn stage_outputs_for_the_comparison() {
    let Some(fixture) = fixture() else { return };
    let mut hierarchy = Hierarchy::open(&fixture, false);
    let layout = fixture.layout.clone();
    // Task 2.17: `L2D_HG_STAGE_START` moves the window to the texts from that index on.
    let start: usize = std::env::var("L2D_HG_STAGE_START")
        .ok()
        .and_then(|value| value.parse().ok())
        .unwrap_or(0);
    let texts = &refs(&fixture.texts)[start..];
    let write = |name: &str, values: &[f32]| {
        let path = fixture.dir.join(name);
        let bytes: Vec<u8> = values
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect();
        std::fs::write(&path, bytes).unwrap_or_else(|error| panic!("{}: {error}", path.display()));
    };
    {
        let Hierarchy {
            table,
            byte,
            byte_image,
            ..
        } = &mut hierarchy;
        byte_image.write(&layout, table, &texts[..layout.byte_rows]);
        let tensor =
            TensorRef::from_array_view((byte.dims.clone(), &byte_image.values[..])).unwrap();
        let outputs = byte
            .session
            .run(ort::inputs![byte.input.as_str() => tensor])
            .unwrap_or_else(|error| panic!("the byte graph failed: {error}"));
        write(
            "npu-stage-h.f32",
            outputs[0].try_extract_tensor::<f32>().unwrap().1,
        );
        if byte.outputs.len() > 1 {
            write(
                "npu-stage-y.f32",
                outputs[1].try_extract_tensor::<f32>().unwrap().1,
            );
        }
    }
    let (mut vectors, mut patches) = (Vec::new(), Vec::new());
    hierarchy.encode(
        &texts[..layout.patch_rows],
        &mut vectors,
        &mut patches,
        &mut Seconds::default(),
    );
    write("npu-stage-p.f32", &hierarchy.between.patch_image);
    let Hierarchy { line, between, .. } = &mut hierarchy;
    let tensor = TensorRef::from_array_view((line.dims.clone(), &between.patch_image[..])).unwrap();
    let outputs = line
        .session
        .run(ort::inputs![line.input.as_str() => tensor])
        .unwrap_or_else(|error| panic!("the line graph failed: {error}"));
    write(
        "npu-stage-e.f32",
        outputs[0].try_extract_tensor::<f32>().unwrap().1,
    );
    println!(
        "{TAG}: wrote the stage outputs of the first {} and {} lines to {}",
        layout.byte_rows,
        layout.patch_rows,
        fixture.dir.display()
    );
}
