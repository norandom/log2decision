//! Model rewriting for the provider and opening without runtime files.
//! Exercises the refusal paths without opening an NPU session.

use super::*;

// --- The model handed to the provider ---------------------------------------------------

#[test]
fn the_model_is_rewritten_for_64_rows_and_its_compilation_is_named() {
    let project = Project::new("session-model");
    let paths = project.paths();
    let written = EncoderPackage::write(&paths, &Parts::spike().parts()).unwrap();
    let package = written.package;
    let before = common::snapshot(&project.root);

    let model = provider_model(&package, "1.9.0").unwrap();
    assert_eq!(model.rows, 64);
    assert_eq!((model.input.as_str(), model.output.as_str()), ("x", "e"));
    // 38 nodes in the file; `Flatten` and its quantize pair are gone.
    assert_eq!(model.nodes, 35);
    let graph = l2d_encoder::onnx_edit::graph_info(&model.bytes).unwrap();
    assert_eq!(graph.inputs[0].shape, [1, 64, 64, 256]);
    assert_eq!(graph.outputs[0].shape, [1, 128, 64, 1]);
    assert_eq!(
        model.bytes,
        l2d_encoder::onnx_edit::with_rows_as_height(&package.read_model().unwrap(), 64).unwrap()
    );

    // The key: revision, release, the bytes handed over, the options.
    let revision = &package.identity().revision;
    assert_eq!(
        model.cache_key,
        provider_cache_key(revision, "1.9.0", &model.bytes, PROVIDER_OPTIONS)
    );
    assert!(
        model
            .cache_key
            .starts_with(&format!("{}-1.9.0-", &revision[..12]))
    );
    assert_eq!(PROVIDER_OPTIONS, [("enable_cache_file_io_in_mem", "0")]);
    let other = provider_model(&package, "1.10.0").unwrap();
    assert_ne!(other.cache_key, model.cache_key);
    assert_eq!(other.bytes, model.bytes);
    // Not the key of the file in the package, and not of another row count.
    let file = package.read_model().unwrap();
    assert_ne!(
        model.cache_key,
        provider_cache_key(revision, "1.9.0", &file, PROVIDER_OPTIONS)
    );
    let rows_32 = l2d_encoder::onnx_edit::with_rows_as_height(&file, 32).unwrap();
    assert_ne!(
        model.cache_key,
        provider_cache_key(revision, "1.9.0", &rows_32, PROVIDER_OPTIONS)
    );

    // Nothing was written: the package is as it was and there is no cache yet.
    assert_eq!(common::snapshot(&project.root), before);
}

#[test]
fn a_model_that_cannot_be_rewritten_is_refused_with_the_reason() {
    let project = Project::new("session-tiny");
    let paths = project.paths();
    // The tiny model of the package tests: a quantize pair around one node, nothing
    // that pools over the length of a text.
    let package = EncoderPackage::write(&paths, &Parts::tiny().parts())
        .unwrap()
        .package;
    let error = provider_model(&package, "1.9.0").unwrap_err();
    let EncoderError::ModelRefused { reason } = &error else {
        panic!("{error:?}");
    };
    assert!(
        reason.contains("cannot be rewritten") && reason.contains("tiny"),
        "{reason}"
    );
    assert!(matches!(L2dError::from(error), L2dError::Refused { .. }));

    // The model file changed after the package was opened.
    let package = EncoderPackage::write(&paths, &Parts::spike().parts())
        .unwrap()
        .package;
    let path = package.model_path();
    let mut bytes = std::fs::read(&path).unwrap();
    let last = bytes.len() - 1;
    bytes[last] ^= 1;
    std::fs::write(&path, bytes).unwrap();
    let error = provider_model(&package, "1.9.0").unwrap_err();
    assert!(
        matches!(&error, EncoderError::ModelRefused { reason } if reason.contains("changed after")),
        "{error:?}"
    );
}

// --- Opening without the runtime --------------------------------------------------------

#[test]
fn opening_fails_with_the_reason_when_the_runtime_files_are_missing() {
    let project = Project::new("session-missing");
    let paths = project.paths();
    let package = EncoderPackage::write(&paths, &Parts::spike().parts())
        .unwrap()
        .package;

    // No runtime directory.
    let dir = paths.ryzenai_dir();
    let error = EncoderSession::open_at(&package, &paths, &dir).unwrap_err();
    let EncoderError::RuntimeMissing { file, expected_at } = &error else {
        panic!("{error:?}");
    };
    assert!(file.contains("runtime"), "{file}");
    assert_eq!(expected_at, &dir);
    let shown = error.to_string();
    assert!(
        shown.contains("cannot run") && shown.contains(&dir.display().to_string()),
        "{shown}"
    );
    assert!(matches!(L2dError::from(error), L2dError::Missing { .. }));

    // A directory without the files: the first missing file is named with its place.
    std::fs::create_dir_all(&dir).unwrap();
    let error = EncoderSession::open_at(&package, &paths, &dir).unwrap_err();
    let first = &RuntimeManifest::expected().files[0].name;
    assert!(
        matches!(&error, EncoderError::RuntimeMissing { file, expected_at }
            if file.contains(first.as_str()) && expected_at.starts_with(&dir)),
        "{error:?}"
    );

    // Files of the right names that are not the release's.
    for file in &RuntimeManifest::expected().files {
        std::fs::write(dir.join(&file.name), b"x").unwrap();
    }
    let error = EncoderSession::open_at(&package, &paths, &dir).unwrap_err();
    assert!(
        matches!(&error, EncoderError::RuntimeRefused { reason } if reason.contains(first.as_str())),
        "{error:?}"
    );

    // Nothing was loaded, compiled or cached on the way.
    assert!(!paths.runtime_cache_dir().exists());
}
