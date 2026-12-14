//! Rewriting the tracked model to put the texts in image rows.
//! Checks the resulting dimensions and parameter changes.

use super::*;

#[test]
fn the_texts_become_the_rows_of_one_image() {
    let model = spike();
    let before = graph_info(&model).unwrap();
    for rows in [1u32, 32, 64, 256] {
        let edited = with_rows_as_height(&model, rows).unwrap();
        // The package's reader reads it: float in, float out, the same quantization.
        let interface = ModelInterface::from_onnx(&edited).unwrap();
        let original = ModelInterface::from_onnx(&model).unwrap();
        assert_eq!(interface.input.shape, [1, 64, i64::from(rows), 256]);
        assert_eq!(interface.output.shape, [1, 128, i64::from(rows), 1]);
        assert_eq!(interface.input.name, original.input.name);
        assert_eq!(interface.output.name, original.output.name);
        assert_eq!(interface.input_quantization, original.input_quantization);
        assert_eq!(interface.output_quantization, original.output_quantization);

        let info = graph_info(&edited).unwrap();
        // Flatten and its quantize pair are gone; the pool and the projection changed
        // their operator and nothing else moved.
        assert_eq!(info.nodes.len(), 35);
        let counts = info.operator_counts();
        let count = |op: &str| counts.iter().find(|(name, _)| name == op).map(|(_, n)| *n);
        assert_eq!(count("Conv"), Some(6));
        assert_eq!(count("AveragePool"), Some(1));
        assert_eq!(count("QuantizeLinear"), Some(8));
        assert_eq!(count("DequantizeLinear"), Some(20));
        assert_eq!(count("GlobalAveragePool"), None);
        assert_eq!(count("Flatten"), None);
        assert_eq!(count("Gemm"), None);
        let pool = info
            .nodes
            .iter()
            .find(|node| node.op == "AveragePool")
            .unwrap();
        let old_pool = before
            .nodes
            .iter()
            .find(|node| node.op == "GlobalAveragePool")
            .unwrap();
        assert_eq!(
            (&pool.inputs, &pool.outputs),
            (&old_pool.inputs, &old_pool.outputs)
        );
        let head = info
            .nodes
            .iter()
            .find(|node| node.name == "/head/Gemm")
            .unwrap();
        assert_eq!(head.op, "Conv");
        assert_eq!(
            head.inputs,
            [
                "/pool/GlobalAveragePool_output_0_DequantizeLinear_Output",
                "head.weight_DequantizeLinear_Output",
                "head.bias"
            ]
        );
        assert_eq!(head.outputs, ["e_QuantizeLinear_Input"]);
        // Every input of every node has a source.
        for node in &info.nodes {
            for input in &node.inputs {
                assert!(
                    info.producer(input).is_some()
                        || info.inputs.iter().any(|t| t.name == *input)
                        || info.initializers.iter().any(|t| t.name == *input),
                    "{input} of {} has no source",
                    node.name
                );
            }
        }
        // The stored tensors are the same but for the dimensions of the projection.
        assert_eq!(info.initializers.len(), before.initializers.len());
        for (after, was) in info.initializers.iter().zip(&before.initializers) {
            assert_eq!(after.name, was.name);
            assert_eq!(after.element_type, was.element_type);
            if after.name == "head.weight_quantized" {
                assert_eq!(after.shape, [128, 256, 1, 1]);
            } else {
                assert_eq!(after.shape, was.shape, "{}", after.name);
            }
        }
        assert!(info.value_info.is_empty());
        assert!(edited.len().abs_diff(model.len()) < 2_500);
    }
    // The rows do not depend on the batch the file was made for.
    assert_eq!(
        with_rows_as_height(&with_batch(&model, 1).unwrap(), 64).unwrap(),
        with_rows_as_height(&model, 64).unwrap()
    );
    // The quantized ends open on an image as on a batch.
    let bytes = with_quantized_ends(
        &with_rows_as_height(&model, 64).unwrap(),
        QuantizedEnds {
            input: true,
            output: true,
        },
    )
    .unwrap();
    let info = graph_info(&bytes).unwrap();
    assert_eq!(info.inputs[0].shape, [1, 64, 64, 256]);
    assert_eq!(info.inputs[0].element_type, ELEMENT_UINT8);
    assert_eq!(info.outputs[0].shape, [1, 128, 64, 1]);
    assert_eq!(info.outputs[0].element_type, ELEMENT_UINT8);

    // Refusals: no rows, an image made twice, a graph without the encoder's pool.
    assert!(reason(with_rows_as_height(&model, 0).unwrap_err()).contains("at least one text"));
    let twice = with_rows_as_height(&with_rows_as_height(&model, 4).unwrap(), 4).unwrap_err();
    assert!(reason(twice).contains("[batch, channels, 1, length]"));
    let tiny = with_rows_as_height(&common::Model::tiny().bytes(), 4).unwrap_err();
    assert!(reason(tiny).contains("GlobalAveragePool"));
}
