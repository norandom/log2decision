//! File formats and limits from the first review round.
//! Covers the literal JSON, oversized files and malformed model graphs.

use super::*;

// ---------------------------------------------------------------------------------------
// Review round 1.

/// The bytes of `encoder.json` for the tiny package, as a literal. A change in how
/// `serde_json` indents or prints a 32-bit float, or in the order of the keys, would make
/// every existing package unopenable (the file must be byte for byte what the tool
/// writes); this test fails first.
#[test]
fn encoder_json_is_this_file_byte_for_byte() {
    let (_project, _paths, _parts, written) = written("literal");
    let text = std::fs::read_to_string(written.dir().join(ENCODER_JSON)).unwrap();
    assert_eq!(text, TINY_ENCODER_JSON);
}

/// Written line by line with explicit line feeds, so that a checkout that converts line
/// endings does not change it.
const TINY_ENCODER_JSON: &str = concat!(
    "{\n",
    "  \"format\": 1,\n",
    "  \"kind\": \"l2d-encoder\",\n",
    "  \"identity\": {\n",
    "    \"name\": \"tiny\",\n",
    "    \"revision\": \"6e0cad4ec57168576a2a1000a45513035a5f2764\",\n",
    "    \"dimension\": 4\n",
    "  },\n",
    "  \"arch\": {\n",
    "    \"input\": {\n",
    "      \"input_bytes\": 8,\n",
    "      \"channels\": 3,\n",
    "      \"batch\": 2\n",
    "    },\n",
    "    \"dimension\": 4\n",
    "  },\n",
    "  \"input_mode\": \"payload\",\n",
    "  \"model\": {\n",
    "    \"input\": {\n",
    "      \"name\": \"x\",\n",
    "      \"element_type\": \"float32\",\n",
    "      \"shape\": [\n",
    "        2,\n",
    "        3,\n",
    "        1,\n",
    "        8\n",
    "      ]\n",
    "    },\n",
    "    \"output\": {\n",
    "      \"name\": \"e\",\n",
    "      \"element_type\": \"float32\",\n",
    "      \"shape\": [\n",
    "        2,\n",
    "        4\n",
    "      ]\n",
    "    }\n",
    "  },\n",
    "  \"quantization\": {\n",
    "    \"input\": {\n",
    "      \"tensor\": \"x_q\",\n",
    "      \"element_type\": \"uint8\",\n",
    "      \"scale\": 0.015625,\n",
    "      \"zero_point\": 128\n",
    "    },\n",
    "    \"output\": {\n",
    "      \"tensor\": \"e_q\",\n",
    "      \"element_type\": \"uint8\",\n",
    "      \"scale\": 0.03137255,\n",
    "      \"zero_point\": 121\n",
    "    }\n",
    "  },\n",
    "  \"files\": {\n",
    "    \"model.int8.onnx\": {\n",
    "      \"bytes\": 647,\n",
    "      \"sha256\": \"dc81af85a73f0a8d4950f34d8eb80ec5f78110a699a631bbeb7e4d6979555774\"\n",
    "    },\n",
    "    \"table.bin\": {\n",
    "      \"bytes\": 3072,\n",
    "      \"sha256\": \"ef9b6a451d22ee077307318f5f951e0574d0685cbcea22ba1275919e1bc51f2a\"\n",
    "    },\n",
    "    \"training-record.json\": {\n",
    "      \"bytes\": 25,\n",
    "      \"sha256\": \"c2dbcbd0e39fc4ef96b1b3b1d9cfe1a21fd78326e47510babf7892eb2a9f484d\"\n",
    "    },\n",
    "    \"model.f32.onnx\": {\n",
    "      \"bytes\": 441,\n",
    "      \"sha256\": \"3cb8f97fb0e2cd41dae78a72ec23e3113b44cb488c7646ae69a182da662fb179\"\n",
    "    }\n",
    "  }\n",
    "}\n",
);

#[test]
fn a_directory_in_the_place_of_encoder_json_is_refused() {
    let (_project, paths, _parts, written) = written("json-directory");
    std::fs::remove_file(written.dir().join(ENCODER_JSON)).unwrap();
    std::fs::create_dir(written.dir().join(ENCODER_JSON)).unwrap();
    let reason = refusal(EncoderPackage::open(&paths, written.dir()));
    assert!(
        reason.contains(&format!("{ENCODER_JSON} is not a plain file")),
        "{reason}"
    );
}

#[test]
fn an_encoder_json_above_the_size_that_is_read_is_refused() {
    let (_project, paths, _parts, written) = written("json-size");
    let path = written.dir().join(ENCODER_JSON);
    let mut bytes = std::fs::read(&path).unwrap();
    // White space after the document: still JSON, and one byte above 1 MiB.
    bytes.resize((1 << 20) + 1, b' ');
    std::fs::write(&path, &bytes).unwrap();
    let reason = refusal(EncoderPackage::open(&paths, written.dir()));
    assert!(reason.contains(ENCODER_JSON), "{reason}");
    assert!(reason.contains("1048577 bytes"), "{reason}");
    assert!(reason.contains("1048576"), "{reason}");

    // At exactly 1 MiB it is read, and refused for what it is.
    bytes.truncate(1 << 20);
    std::fs::write(&path, &bytes).unwrap();
    let reason = refusal(EncoderPackage::open(&paths, written.dir()));
    assert!(reason.contains("byte for byte"), "{reason}");
}

#[test]
fn a_model_file_with_two_graphs_is_refused() {
    let model = Model {
        graphs: 2,
        ..Model::tiny()
    };
    let error = l2d_encoder::ModelInterface::from_onnx(&model.bytes()).unwrap_err();
    assert!(error.to_string().contains("more than one graph"), "{error}");
    let parts = Parts {
        model_int8: model.bytes(),
        ..Parts::tiny()
    };
    match write_error(&parts) {
        L2dError::Refused { reason } => {
            assert!(reason.contains(MODEL_INT8_FILE), "{reason}");
            assert!(reason.contains("more than one graph"), "{reason}");
        }
        other => panic!("expected a refusal, got {other:?}"),
    }
}

#[test]
fn a_scale_or_zero_point_defined_twice_and_a_tensor_without_a_name_are_refused() {
    use common::{Storage, byte_scalar, float_scalar};
    let reference = l2d_encoder::ModelInterface::from_onnx(&Model::tiny().bytes()).unwrap();
    // Each of the four scalars a second time, with another value: not read as either.
    for (name, again) in [
        ("x_scale", float_scalar("x_scale", 0.5, Storage::Raw)),
        (
            "x_zero_point",
            byte_scalar("x_zero_point", common::UINT8, 1, Storage::Raw),
        ),
        ("e_scale", float_scalar("e_scale", 0.5, Storage::Raw)),
        (
            "e_zero_point",
            byte_scalar("e_zero_point", common::UINT8, 1, Storage::Raw),
        ),
    ] {
        let model = Model {
            extra_initializers: vec![again],
            ..Model::tiny()
        };
        let error = l2d_encoder::ModelInterface::from_onnx(&model.bytes()).unwrap_err();
        let message = error.to_string();
        assert!(message.contains(&format!("`{name}`")), "{message}");
        assert!(message.contains("defined more than once"), "{message}");
        // And so a package is not written from it.
        let parts = Parts {
            model_int8: model.bytes(),
            ..Parts::tiny()
        };
        assert!(matches!(write_error(&parts), L2dError::Refused { .. }));
    }
    // Another initializer twice is not the reader's concern, and an initializer without
    // a name is passed over by every pass.
    let model = Model {
        extra_initializers: vec![
            common::float_weights("w", 4, 1),
            float_scalar("", 0.5, Storage::Raw),
            float_scalar("", 0.25, Storage::Raw),
        ],
        ..Model::tiny()
    };
    assert_eq!(
        l2d_encoder::ModelInterface::from_onnx(&model.bytes()).unwrap(),
        reference
    );
    // A graph input or output without a name is refused, with or without an unnamed
    // initializer beside it.
    for extra in [vec![], vec![float_scalar("", 0.5, Storage::Raw)]] {
        let model = Model {
            input_name: String::new(),
            extra_initializers: extra,
            ..Model::tiny()
        };
        let error = l2d_encoder::ModelInterface::from_onnx(&model.bytes()).unwrap_err();
        assert!(error.to_string().contains("inputs has no name"), "{error}");
    }
    let model = Model {
        output_name: String::new(),
        ..Model::tiny()
    };
    let error = l2d_encoder::ModelInterface::from_onnx(&model.bytes()).unwrap_err();
    assert!(error.to_string().contains("outputs has no name"), "{error}");
}
