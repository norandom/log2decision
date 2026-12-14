//! The Round trip section, including package identity and JSON shape.
//! Repeated and concurrent writes are in `existing_packages.rs`.

use super::*;

// ---------------------------------------------------------------------------------------
// Round trip.

#[test]
fn a_written_package_opens_with_the_same_identity() {
    let (_project, paths, parts, written) = written("round-trip");
    let identity = written.identity().clone();
    assert_eq!(identity.name, "tiny");
    assert_eq!(identity.dimension, 4);
    assert_eq!(identity.revision.len(), 40);

    let dir = paths.encoder_dir("tiny", &identity.revision);
    assert_eq!(written.dir(), dir);
    assert_eq!(
        dir.file_name().unwrap().to_str().unwrap(),
        format!("tiny-{}", &identity.revision[..12])
    );
    assert_eq!(dir.parent().unwrap(), paths.encoders_dir());

    let mut names: Vec<String> = std::fs::read_dir(&dir)
        .unwrap()
        .map(|entry| entry.unwrap().file_name().into_string().unwrap())
        .collect();
    names.sort();
    assert_eq!(
        names,
        [
            ENCODER_JSON,
            MODEL_F32_FILE,
            MODEL_INT8_FILE,
            TABLE_FILE,
            TRAINING_RECORD_FILE
        ]
    );
    assert_eq!(
        std::fs::read(dir.join(MODEL_INT8_FILE)).unwrap(),
        parts.model_int8
    );
    assert_eq!(std::fs::read(dir.join(TABLE_FILE)).unwrap(), parts.table);
    assert_eq!(
        std::fs::read(dir.join(TRAINING_RECORD_FILE)).unwrap(),
        parts.training_record
    );
    assert_eq!(
        std::fs::read(dir.join(MODEL_F32_FILE)).unwrap(),
        parts.model_f32.clone().unwrap()
    );
    // Nothing else is left in `models/encoders/`.
    assert_eq!(std::fs::read_dir(paths.encoders_dir()).unwrap().count(), 1);

    let opened = EncoderPackage::open(&paths, &dir).unwrap();
    assert_eq!(opened.identity(), &identity);
    assert_eq!(opened.arch(), &tiny_arch());
    assert_eq!(opened.input_mode(), InputMode::Payload);
    assert_eq!(opened.dir(), dir);
    assert_eq!(opened.model_path(), dir.join(MODEL_INT8_FILE));
    assert_eq!(opened.cache_key(), identity.revision);

    let model = opened.model();
    assert_eq!(model.input.name, "x");
    assert_eq!(model.input.element_type, "float32");
    assert_eq!(model.input.shape, [2, 3, 1, 8]);
    assert_eq!(model.output.name, "e");
    assert_eq!(model.output.element_type, "float32");
    assert_eq!(model.output.shape, [2, 4]);
    assert_eq!(model.input_quantization.tensor, "x_q");
    assert_eq!(model.input_quantization.element_type, "uint8");
    assert_eq!(model.input_quantization.scale, 0.015_625);
    assert_eq!(model.input_quantization.zero_point, 128);
    assert_eq!(model.output_quantization.tensor, "e_q");
    assert_eq!(model.output_quantization.scale, 0.031_372_55);
    assert_eq!(model.output_quantization.zero_point, 121);
    assert_eq!(written.model(), model);

    let files = opened.files();
    assert_eq!(
        files.iter().map(|file| file.name).collect::<Vec<_>>(),
        [
            MODEL_INT8_FILE,
            TABLE_FILE,
            TRAINING_RECORD_FILE,
            MODEL_F32_FILE
        ]
    );
    assert_eq!(files[0].bytes, parts.model_int8.len() as u64);
    assert_eq!(files[0].sha256, hex(&Sha256::digest(&parts.model_int8)));
    assert_eq!(files[1].sha256, hex(&Sha256::digest(&parts.table)));
    assert_eq!(
        files[2].sha256,
        hex(&Sha256::digest(&parts.training_record))
    );
}

#[test]
fn encoder_json_has_the_documented_shape() {
    let (_project, _paths, parts, written) = written("json-shape");
    let text = std::fs::read_to_string(written.dir().join(ENCODER_JSON)).unwrap();
    let json: serde_json::Value = serde_json::from_str(&text).unwrap();
    let revision = written.identity().revision.clone();
    let file = |bytes: &[u8]| serde_json::json!({ "bytes": bytes.len(), "sha256": hex(&Sha256::digest(bytes)) });
    let expected = serde_json::json!({
        "format": 1,
        "kind": "l2d-encoder",
        "identity": { "name": "tiny", "revision": revision, "dimension": 4 },
        "arch": {
            "input": { "input_bytes": 8, "channels": 3, "batch": 2 },
            "dimension": 4
        },
        "input_mode": "payload",
        "model": {
            "input": { "name": "x", "element_type": "float32", "shape": [2, 3, 1, 8] },
            "output": { "name": "e", "element_type": "float32", "shape": [2, 4] }
        },
        "quantization": {
            "input": {
                "tensor": "x_q", "element_type": "uint8",
                "scale": 0.015625, "zero_point": 128
            },
            "output": {
                "tensor": "e_q", "element_type": "uint8",
                "scale": 0.03137255, "zero_point": 121
            }
        },
        "files": {
            "model.int8.onnx": file(&parts.model_int8),
            "table.bin": file(&parts.table),
            "training-record.json": file(&parts.training_record),
            "model.f32.onnx": file(parts.model_f32.as_ref().unwrap())
        }
    });
    // The output scale is a 32-bit float; compare it as one.
    let scale =
        |json: &serde_json::Value| json["quantization"]["output"]["scale"].as_f64().unwrap() as f32;
    assert_eq!(scale(&json), scale(&expected));
    let mut json = json;
    json["quantization"]["output"]["scale"] = expected["quantization"]["output"]["scale"].clone();
    assert_eq!(json, expected);
    // The keys come in the order of the documentation, and the file ends with a line feed.
    let order: Vec<usize> = [
        "\"format\"",
        "\"kind\"",
        "\"identity\"",
        "\"arch\"",
        "\"input_mode\"",
        "\"model\"",
        "\"quantization\"",
        "\"files\"",
    ]
    .iter()
    .map(|key| text.find(key).unwrap())
    .collect();
    assert!(order.is_sorted(), "{text}");
    assert!(text.ends_with("}\n"));
}

#[test]
fn a_package_without_a_float_model_round_trips() {
    let project = Project::new("no-float");
    let paths = project.paths();
    let parts = Parts {
        model_f32: None,
        ..Parts::tiny()
    };
    let written = write(&paths, &parts.parts()).unwrap();
    assert!(!written.dir().join(MODEL_F32_FILE).exists());
    let text = std::fs::read_to_string(written.dir().join(ENCODER_JSON)).unwrap();
    assert!(!text.contains(MODEL_F32_FILE), "{text}");
    let opened = EncoderPackage::open(&paths, written.dir()).unwrap();
    assert_eq!(opened.identity(), written.identity());
    assert_eq!(opened.files().len(), 3);

    // A float model that appears later is a stray file.
    std::fs::write(written.dir().join(MODEL_F32_FILE), b"late").unwrap();
    let reason = refusal(EncoderPackage::open(&paths, written.dir()));
    assert!(reason.contains(MODEL_F32_FILE), "{reason}");
}

#[test]
fn the_package_hands_out_a_ready_codec() {
    let (_project, paths, parts, written) = written("codec");
    let opened = EncoderPackage::open(&paths, written.dir()).unwrap();
    let codec = opened.codec();
    assert_eq!(codec.arch(), &parts.arch.input);
    assert_eq!(codec.mode(), InputMode::Payload);

    let by_hand = ByteCodec::new(
        parts.arch.input,
        ByteTable::from_le_bytes(&parts.table, &parts.arch.input).unwrap(),
        InputMode::Payload,
    )
    .unwrap();
    for text in [
        "GET /a?id=1",
        "GET /a",
        "",
        "POST /b\nname=a+very+long+value",
    ] {
        let mut row = vec![0.0f32; parts.arch.input.row_values()];
        let mut expected = row.clone();
        let flags = codec.encode_text(text, &mut row);
        let expected_flags = by_hand.encode_text(text, &mut expected);
        assert_eq!(flags, expected_flags, "{text:?}");
        assert_eq!(row, expected, "{text:?}");
    }
    // `GET /a` has no payload part: the mode of the package is in force.
    assert!(codec.describe("GET /a").empty);
    assert!(!codec.describe("GET /a?id=1").empty);

    let batch = codec.new_batch();
    assert_eq!(batch.dims(), opened.model().input.shape.as_slice());
    let owned: ByteCodec = opened.into_codec();
    assert_eq!(owned.mode(), InputMode::Payload);
}
