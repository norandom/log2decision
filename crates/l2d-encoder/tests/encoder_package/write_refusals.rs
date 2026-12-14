//! Input validation when writing an encoder package.
//! Covers names, models, tables, architectures and records.

use super::*;

// ---------------------------------------------------------------------------------------
// What is refused when a package is written.

#[test]
fn an_unusable_name_is_invalid_input() {
    for name in [
        "",
        ".hidden",
        "a/b",
        "a\\b",
        "a b",
        "..",
        &"n".repeat(65),
        "ümlaut",
    ] {
        let parts = Parts {
            name: name.into(),
            ..Parts::tiny()
        };
        match write_error(&parts) {
            L2dError::InvalidInput { detail } => assert!(detail.contains("name"), "{detail}"),
            other => panic!("{name:?}: expected invalid input, got {other:?}"),
        }
    }
    let project = Project::new("name-ok");
    let parts = Parts {
        name: "csic-2010_v1.a".into(),
        ..Parts::tiny()
    };
    write(&project.paths(), &parts.parts()).unwrap();
}

#[test]
fn a_model_that_does_not_fit_the_architecture_is_refused() {
    let refused = |parts: &Parts| match write_error(parts) {
        L2dError::Refused { reason } => reason,
        other => panic!("expected a refusal, got {other:?}"),
    };
    let with_model = |model: Model| Parts {
        model_int8: model.bytes(),
        ..Parts::tiny()
    };

    // The input shape against the architecture, field by field.
    for shape in [
        vec![3, 3, 1, 8],
        vec![2, 4, 1, 8],
        vec![2, 3, 2, 8],
        vec![2, 3, 1, 9],
        vec![2, 3, 8],
    ] {
        let reason = refused(&with_model(Model {
            input_shape: shape.clone(),
            ..Model::tiny()
        }));
        assert!(reason.contains(MODEL_INT8_FILE), "{shape:?}: {reason}");
        assert!(reason.contains("[2, 3, 1, 8]"), "{shape:?}: {reason}");
    }
    // The output shape against batch and dimension.
    for shape in [vec![2, 5], vec![3, 4], vec![2, 4, 1]] {
        let reason = refused(&with_model(Model {
            output_shape: shape.clone(),
            ..Model::tiny()
        }));
        assert!(reason.contains("[2, 4]"), "{shape:?}: {reason}");
    }
    // Element types other than 32-bit float.
    let reason = refused(&with_model(Model {
        input_type: common::DOUBLE,
        ..Model::tiny()
    }));
    assert!(reason.contains("float64"), "{reason}");
    let reason = refused(&with_model(Model {
        output_type: common::UINT8,
        ..Model::tiny()
    }));
    assert!(reason.contains("uint8"), "{reason}");

    // The architecture against the model, the other way round.
    let mut parts = Parts::tiny();
    parts.arch.dimension = 5;
    let reason = refused(&parts);
    assert!(reason.contains("[2, 5]"), "{reason}");

    // A float model in the place of the 8-bit one.
    let reason = refused(&with_model(Model {
        quantized: false,
        ..Model::tiny()
    }));
    assert!(reason.contains("QuantizeLinear"), "{reason}");

    // Not a model at all.
    let mut parts = Parts::tiny();
    parts.model_int8 = b"this is not a model".to_vec();
    let reason = refused(&parts);
    assert!(reason.contains(MODEL_INT8_FILE), "{reason}");
    parts.model_int8 = Vec::new();
    refused(&parts);
    // A model cut short.
    let whole = Model::tiny().bytes();
    parts.model_int8 = whole[..whole.len() - 7].to_vec();
    let reason = refused(&parts);
    assert!(reason.contains(MODEL_INT8_FILE), "{reason}");
}

#[test]
fn a_table_or_architecture_or_record_that_is_unusable_is_refused_when_written() {
    // The table of another width.
    let parts = Parts {
        table: table_bytes(4),
        ..Parts::tiny()
    };
    match write_error(&parts) {
        L2dError::Refused { reason } => assert!(reason.contains(TABLE_FILE), "{reason}"),
        other => panic!("expected a refusal, got {other:?}"),
    }
    // Row 0 of the table is not zero.
    let mut parts = Parts::tiny();
    parts.table[4..8].copy_from_slice(&1.0f32.to_le_bytes());
    match write_error(&parts) {
        L2dError::Refused { reason } => assert!(reason.contains("row 0"), "{reason}"),
        other => panic!("expected a refusal, got {other:?}"),
    }
    // An architecture outside the accepted range.
    let mut parts = Parts::tiny();
    parts.arch.input.batch = 0;
    match write_error(&parts) {
        L2dError::InvalidInput { detail } => assert!(detail.contains("batch"), "{detail}"),
        other => panic!("expected invalid input, got {other:?}"),
    }
    let mut parts = Parts::tiny();
    parts.arch.dimension = 0;
    match write_error(&parts) {
        L2dError::InvalidInput { detail } => assert!(detail.contains("dimension"), "{detail}"),
        other => panic!("expected invalid input, got {other:?}"),
    }
    // A training record that is not JSON.
    let parts = Parts {
        training_record: b"seed = 7".to_vec(),
        ..Parts::tiny()
    };
    match write_error(&parts) {
        L2dError::InvalidInput { detail } => {
            assert!(detail.contains(TRAINING_RECORD_FILE), "{detail}")
        }
        other => panic!("expected invalid input, got {other:?}"),
    }
}
