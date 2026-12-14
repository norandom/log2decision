//! Further validation from Review round 1, whose banner is in `review_file_format.rs`.
//! Includes the on-request comparison with the published science model.

use super::*;

#[test]
fn a_float_model_that_is_not_the_8_bit_models_is_refused_when_written() {
    let float = |change: fn(&mut Model)| {
        let mut model = Model {
            quantized: false,
            ..Model::tiny()
        };
        change(&mut model);
        model.bytes()
    };
    let whole = float(|_| {});
    let cases: Vec<(&str, Vec<u8>, &str)> = vec![
        ("empty", Vec::new(), "no graph"),
        // The 8-bit model a second time: the right input and output, but quantized.
        (
            "the 8-bit model itself",
            Model::tiny().bytes(),
            "read by a QuantizeLinear node: this is a quantized model",
        ),
        (
            "not a model",
            b"float model to follow".to_vec(),
            MODEL_F32_FILE,
        ),
        ("cut short", whole[..whole.len() - 9].to_vec(), "cut short"),
        (
            "another input shape",
            float(|model| model.input_shape = vec![2, 3, 1, 16]),
            "[2, 3, 1, 16]",
        ),
        (
            "another output shape",
            float(|model| model.output_shape = vec![2, 8]),
            "[2, 8]",
        ),
        (
            "another input name",
            float(|model| model.input_name = "input".into()),
            "`input`",
        ),
        (
            "another output name",
            float(|model| model.output_name = "out".into()),
            "`out`",
        ),
        (
            "another element type",
            float(|model| model.input_type = common::DOUBLE),
            "float64",
        ),
        (
            "two graphs",
            float(|model| model.graphs = 2),
            "more than one graph",
        ),
    ];
    for (what, bytes, names) in cases {
        let parts = Parts {
            model_f32: Some(bytes),
            ..Parts::tiny()
        };
        match write_error(&parts) {
            L2dError::Refused { reason } => {
                assert!(reason.contains(MODEL_F32_FILE), "{what}: {reason}");
                assert!(reason.contains(names), "{what}: {reason}");
            }
            other => panic!("{what}: expected a refusal, got {other:?}"),
        }
    }
}

#[test]
fn a_refusal_names_a_few_of_many_nodes_and_a_graph_has_a_ceiling() {
    // 100,000 nodes that read the graph input beside the QuantizeLinear.
    let model = Model {
        extra_nodes: 100_000,
        extra_read_input: true,
        ..Model::tiny()
    };
    let error = l2d_encoder::ModelInterface::from_onnx(&model.bytes()).unwrap_err();
    let message = error.to_string();
    assert!(
        message.contains("it is read by 100001 node(s)"),
        "{message}"
    );
    assert!(
        message.contains("(`QuantizeLinear`, `Relu`, `Relu` and 99998 more)"),
        "{message}"
    );
    assert!(message.len() < 400, "{} bytes", message.len());

    // The same number of nodes that do not concern the input or the output: the model
    // reads as the tiny one.
    let model = Model {
        extra_nodes: 100_000,
        ..Model::tiny()
    };
    assert_eq!(
        l2d_encoder::ModelInterface::from_onnx(&model.bytes()).unwrap(),
        l2d_encoder::ModelInterface::from_onnx(&Model::tiny().bytes()).unwrap()
    );

    // More graph inputs than the reader keeps, and more dimensions.
    let mut graph = Vec::new();
    for at in 0..=l2d_encoder::onnx::MAX_GRAPH_TENSORS {
        let info = common::value_info(&format!("input-{at}"), common::FLOAT, &[1]);
        common::bytes_field(&mut graph, 11, &info);
    }
    let mut many = Vec::new();
    common::bytes_field(&mut many, 7, &graph);
    let error = l2d_encoder::ModelInterface::from_onnx(&many).unwrap_err();
    assert!(
        error.to_string().contains("more than 256 inputs"),
        "{error}"
    );
    let model = Model {
        input_shape: vec![1; l2d_encoder::onnx::MAX_TENSOR_DIMS + 1],
        ..Model::tiny()
    };
    let error = l2d_encoder::ModelInterface::from_onnx(&model.bytes()).unwrap_err();
    assert!(
        error.to_string().contains("more than 8 dimensions"),
        "{error}"
    );
    // A name too long to be shown is refused, and not shown whole.
    let model = Model {
        input_name: "n".repeat(100_000),
        ..Model::tiny()
    };
    let error = l2d_encoder::ModelInterface::from_onnx(&model.bytes()).unwrap_err();
    assert!(error.to_string().contains("100000 bytes"), "{error}");
    assert!(error.to_string().len() < 400);
}

/// On a file system that does not tell upper case from lower case, `TINY` beside `tiny`
/// with the same revision is the same directory: the write says so and what to do.
#[test]
fn a_name_that_differs_only_by_case_is_explained_where_the_file_system_merges_them() {
    let (_project, paths, parts, first) = written("case");
    let before = snapshot(&paths.models_dir());
    let shouted = Parts {
        name: "TINY".into(),
        ..parts.clone()
    };
    let shouted_dir = paths.encoder_dir("TINY", &first.identity().revision);
    if shouted_dir.is_dir() {
        let reason = refusal(write(&paths, &shouted.parts()));
        assert!(reason.contains("upper case"), "{reason}");
        assert!(
            reason.contains(&format!("`tiny-{}`", &first.identity().revision[..12])),
            "{reason}"
        );
        assert!(reason.contains("a name that differs"), "{reason}");
        assert!(reason.contains("left unchanged"), "{reason}");
        assert_eq!(snapshot(&paths.models_dir()), before);
        // Opening under the other spelling is refused the same way.
        let reason = refusal(EncoderPackage::open(&paths, &shouted_dir));
        assert!(reason.contains("upper case"), "{reason}");
    } else {
        let second = EncoderPackage::write(&paths, &shouted.parts()).unwrap();
        assert_eq!(second.outcome, WriteOutcome::Written);
    }
    EncoderPackage::open(&paths, first.dir()).unwrap();
}

/// On request: packages the model the science gate published (task 2.1) into a temporary
/// project, opens it, builds the codec and encodes a few texts. No model is run. The
/// files are read from the directory the environment variable `L2D_SCIENCE_DIR` names
/// (on the reference host `<main checkout>\models\science-2.1`); without it the test
/// says so and does nothing.
#[test]
#[ignore = "reads the science gate's published files, which are not tracked"]
fn the_science_gate_model_packages_and_opens() {
    let Some(source) = std::env::var_os("L2D_SCIENCE_DIR")
        .filter(|value| !value.is_empty())
        .map(PathBuf::from)
    else {
        println!(
            "SKIPPED: set L2D_SCIENCE_DIR to the directory that holds the science gate's \
             files (split17-f0-s0-strip-bce-norm-unit.int8.onnx, .f32.onnx, .table.bin and \
             record.json); nothing was packaged"
        );
        return;
    };
    let stem = "split17-f0-s0-strip-bce-norm-unit";
    let read = |suffix: &str| {
        let path = source.join(format!("{stem}{suffix}"));
        std::fs::read(&path).unwrap_or_else(|error| panic!("{}: {error}", path.display()))
    };
    let model = read(".int8.onnx");
    let float = read(".f32.onnx");
    let table = read(".table.bin");
    let record = std::fs::read(source.join("record.json")).unwrap();
    println!(
        "source: {} (int8 {} bytes {}, table {} bytes {})",
        source.display(),
        model.len(),
        hex(&Sha256::digest(&model)),
        table.len(),
        hex(&Sha256::digest(&table)),
    );

    let project = Project::new("science");
    let paths = project.paths();
    let parts = PackageParts {
        name: "csic-science-2.1",
        arch: EncoderArch::V1,
        // The gate model was fitted on the payload part (2.1 and 2.5 notes).
        input_mode: InputMode::Payload,
        model_int8: &model,
        table: &table,
        training_record: &record,
        model_f32: Some(&float),
    };
    let written = write(&paths, &parts).unwrap();
    let opened = EncoderPackage::open(&paths, written.dir()).unwrap();
    assert_eq!(opened.identity(), written.identity());
    println!("identity: {}", opened.identity());
    println!("revision: {}", opened.identity().revision);
    println!(
        "directory: {}",
        opened.dir().strip_prefix(&project.root).unwrap().display()
    );
    println!("model: {:?}", opened.model());
    for file in opened.files() {
        println!("file: {} {} bytes {}", file.name, file.bytes, file.sha256);
    }
    println!(
        "held: {} bytes; opening needs about {} bytes",
        opened.held_bytes(),
        EncoderPackage::open_bytes(opened.dir()).unwrap()
    );
    println!(
        "{}",
        std::fs::read_to_string(opened.dir().join(ENCODER_JSON)).unwrap()
    );

    assert_eq!(opened.identity().dimension, 128);
    assert_eq!(opened.model().input.shape, [32, 64, 1, 256]);
    assert_eq!(opened.model().output.shape, [32, 128]);

    let codec = opened.codec();
    let mut batch = codec.new_batch();
    let texts = [
        "GET http://localhost:8080/tienda1/publico/anadir.jsp?id=2&nombre=Jam%F3n+Ib%E9rico&precio=85&cantidad=%27%3B+DROP+TABLE+usuarios%3B+SELECT+*+FROM+datos+WHERE+nombre+LIKE+%27%25&B1=A%F1adir+al+carrito",
        "POST http://localhost:8080/tienda1/publico/entrar.jsp\nmodo=entrar&login=bob&pwd=secret&remember=off&B1=Entrar",
        "GET http://localhost:8080/tienda1/index.jsp",
        "",
    ];
    for text in texts {
        let flags = codec.push(&mut batch, text).unwrap();
        println!("text of {} bytes: {flags:?}", text.len());
    }
    assert_eq!(batch.rows(), texts.len());
    assert_eq!(batch.dims(), [32, 64, 1, 256]);
    assert!(batch.texts()[2].empty, "no payload part in `payload` mode");
    assert!(batch.values().iter().any(|value| *value != 0.0));
}
