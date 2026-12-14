//! Package memory use and facts read from quantized models.
//! Includes packaging the tracked model fixture with its table.

use super::*;

// ---------------------------------------------------------------------------------------
// Memory.

fn budget(limit: u64) -> MemoryBudget {
    MemoryBudget::observe_with(
        &MemorySettings {
            memory_limit_bytes: Some(limit),
            ..MemorySettings::default()
        },
        || Ok(64 << 30),
    )
    .unwrap()
}

#[test]
fn an_open_package_holds_the_table_and_small_things_but_not_the_model() {
    let project = Project::new("memory");
    let paths = project.paths();
    // A model of 4 MiB of weights.
    let model = Model {
        weights: 1 << 20,
        ..Model::tiny()
    };
    let parts = Parts {
        model_int8: model.bytes(),
        model_f32: None,
        ..Parts::tiny()
    };
    assert!(parts.model_int8.len() > 4 << 20);
    let written = write(&paths, &parts.parts()).unwrap();
    let opened = EncoderPackage::open(&paths, written.dir()).unwrap();

    // Held: the codec's table (256 x 3 x 4 bytes here) and under 4 KiB of names, hashes
    // and paths.
    let table = opened.codec().held_bytes();
    assert_eq!(table, 3_072);
    assert!(opened.held_bytes() >= table);
    assert!(
        opened.held_bytes() < table + 4_096,
        "{}",
        opened.held_bytes()
    );

    // While it is opened: the model once, the table twice, `encoder.json` and a buffer.
    let estimate = EncoderPackage::open_bytes(written.dir()).unwrap();
    assert!(estimate >= parts.model_int8.len() as u64 + 2 * parts.table.len() as u64);
    assert!(
        estimate < parts.model_int8.len() as u64 + (3 << 20),
        "{estimate}"
    );

    // Under a budget that leaves less, the package is not opened; with enough, it is.
    let small = budget((32 << 20) + (1 << 20));
    match EncoderPackage::open_with(&paths, written.dir(), &small) {
        Err(L2dError::Refused { reason }) => {
            assert!(reason.contains("memory limit"), "{reason}");
            assert!(reason.contains("encoder package"), "{reason}");
        }
        other => panic!("expected a refusal, got {other:?}"),
    }
    let enough = budget((32 << 20) + estimate);
    let opened = EncoderPackage::open_with(&paths, written.dir(), &enough).unwrap();
    assert_eq!(opened.identity(), written.identity());
}

// ---------------------------------------------------------------------------------------
// The model reader.

#[test]
fn the_quantization_facts_are_read_from_every_storage_form() {
    use common::Storage;
    let reference = l2d_encoder::ModelInterface::from_onnx(&Model::tiny().bytes()).unwrap();
    for storage in [Storage::Typed, Storage::TypedUnpacked] {
        let model = Model {
            storage,
            ..Model::tiny()
        };
        let read = l2d_encoder::ModelInterface::from_onnx(&model.bytes()).unwrap();
        assert_eq!(read, reference, "{storage:?}");
    }
    // Signed 8-bit zero points, negative.
    for storage in [Storage::Raw, Storage::Typed, Storage::TypedUnpacked] {
        let model = Model {
            zero_type: common::INT8,
            input_zero: -3,
            output_zero: -128,
            storage,
            ..Model::tiny()
        };
        let read = l2d_encoder::ModelInterface::from_onnx(&model.bytes()).unwrap();
        assert_eq!(read.input_quantization.element_type, "int8", "{storage:?}");
        assert_eq!(read.input_quantization.zero_point, -3, "{storage:?}");
        assert_eq!(read.output_quantization.zero_point, -128, "{storage:?}");
    }
    // A scale that is not a positive finite number is not a scale.
    for scale in [0.0f32, -0.5, f32::NAN, f32::INFINITY] {
        let model = Model {
            input_scale: scale,
            ..Model::tiny()
        };
        let error = l2d_encoder::ModelInterface::from_onnx(&model.bytes()).unwrap_err();
        assert!(error.to_string().contains("scale"), "{error}");
    }
}

#[test]
fn the_tracked_model_fixture_packages_with_the_science_table() {
    // The hardware gate's fixture has the interface of the trained model (2.2 notes):
    // input `x` float32 [32, 64, 1, 256], output `e` float32 [32, 128].
    let project = Project::new("fixture");
    let paths = project.paths();
    let model = std::fs::read(fixture("spike-enc-b32-int8.onnx")).unwrap();
    let table = std::fs::read(fixture("science-2.1.table.bin")).unwrap();
    let parts = PackageParts {
        name: "spike",
        arch: EncoderArch::V1,
        input_mode: InputMode::Whole,
        model_int8: &model,
        table: &table,
        training_record: b"{}",
        model_f32: None,
    };
    let written = write(&paths, &parts).unwrap();
    let opened = EncoderPackage::open(&paths, written.dir()).unwrap();
    assert_eq!(opened.identity().dimension, 128);
    assert_eq!(opened.arch().input, InputArch::V1);
    assert_eq!(opened.model().input.name, "x");
    assert_eq!(opened.model().input.shape, [32, 64, 1, 256]);
    assert_eq!(opened.model().output.name, "e");
    assert_eq!(opened.model().output.shape, [32, 128]);
    assert_eq!(opened.model().input_quantization.element_type, "uint8");
    assert!(opened.model().input_quantization.scale > 0.0);
    assert_eq!(opened.codec().held_bytes(), 65_536);
    assert!(opened.held_bytes() < 65_536 + 4_096);
    assert_eq!(opened.codec().mode(), InputMode::Whole);
}
