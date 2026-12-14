//! Image rewrites checked against synthetic ONNX models.
//! The model builder for this section lives in the binary root.

use super::*;

// ---------------------------------------------------------------------------------------
// A small encoder written by hand, to hold `with_rows_as_height` to what it promises.

#[test]
fn the_pool_of_an_image_averages_over_the_models_own_length() {
    // The fixture pools over 32 positions.
    let edited = with_rows_as_height(&spike(), 64).unwrap();
    let pool = "/pool/GlobalAveragePool";
    assert_eq!(
        node_ints_attribute(&edited, pool, "kernel_shape").unwrap(),
        Some(vec![1, 32])
    );
    assert_eq!(
        node_ints_attribute(&edited, pool, "strides").unwrap(),
        Some(vec![1, 1])
    );
    assert_eq!(node_ints_attribute(&edited, pool, "pads").unwrap(), None);
    assert!(node_ints_attribute(&edited, "no such node", "strides").is_err());
    // The convolutions keep their attributes, and the projection needs none.
    let conv = "/f/f.1/f.1.0/Conv";
    assert_eq!(
        node_ints_attribute(&edited, conv, "pads").unwrap(),
        Some(vec![0, 2, 0, 2])
    );
    assert_eq!(
        node_ints_attribute(&edited, conv, "strides").unwrap(),
        Some(vec![1, 2])
    );
    assert_eq!(
        node_ints_attribute(&edited, "/head/Gemm", "kernel_shape").unwrap(),
        None
    );

    // Hand-written encoders that pool over other lengths: the kernel follows the file.
    for length in [8i64, 20] {
        let model = Encoder::new(length).bytes();
        let edited = with_rows_as_height(&model, 7).unwrap();
        assert_eq!(
            node_ints_attribute(&edited, "pool", "kernel_shape").unwrap(),
            Some(vec![1, length])
        );
        assert_eq!(
            node_ints_attribute(&edited, "pool", "strides").unwrap(),
            Some(vec![1, 1])
        );
        let interface = ModelInterface::from_onnx(&edited).unwrap();
        assert_eq!(interface.input.shape, [1, 3, 7, length]);
        assert_eq!(interface.output.shape, [1, 5, 7, 1]);
        let info = graph_info(&edited).unwrap();
        assert_eq!(info.nodes.len(), 7);
        assert_eq!(
            info.nodes
                .iter()
                .find(|node| node.name == "head")
                .unwrap()
                .op,
            "Conv"
        );
        let shape = |name: &str| {
            &info
                .initializers
                .iter()
                .find(|t| t.name == name)
                .unwrap()
                .shape
        };
        assert_eq!(shape("gw"), &[5, 4, 1, 1]);
        assert_eq!(shape("gb"), &[5]);
        assert_eq!(shape("w"), &[4, 3, 1, 3]);
    }
}

#[test]
fn a_quantize_pair_behind_flatten_is_removed_only_when_it_changes_nothing() {
    // The same scale and zero point as the pair before Flatten, under other names.
    let same = Encoder {
        pair_before: true,
        pair_behind: Some((0.5, 3)),
        ..Encoder::new(8)
    };
    let edited = with_rows_as_height(&same.bytes(), 4).unwrap();
    let info = graph_info(&edited).unwrap();
    assert_eq!(
        info.nodes.len(),
        9,
        "Flatten and the pair behind it are gone"
    );
    assert!(
        info.nodes
            .iter()
            .all(|node| !["flatten", "f_q", "f_dq"].contains(&node.name.as_str()))
    );
    let head = info.nodes.iter().find(|node| node.name == "head").unwrap();
    assert_eq!(head.inputs, ["pdq", "gw", "gb"]);

    // Another scale, another zero point, or no pair before Flatten: refused.
    for (pair_before, behind, expected) in [
        (true, (0.25, 3), "another scale"),
        (true, (0.5, 4), "another zero point"),
        (false, (0.5, 3), "none precedes it"),
    ] {
        let model = Encoder {
            pair_before,
            pair_behind: Some(behind),
            ..Encoder::new(8)
        };
        let error = reason(with_rows_as_height(&model.bytes(), 4).unwrap_err());
        assert!(error.contains(expected), "{error}");
        assert!(error.contains("would change the arithmetic"), "{error}");
    }
    // A pair before Flatten alone stays where it is.
    let before_only = Encoder {
        pair_before: true,
        ..Encoder::new(8)
    };
    let info = graph_info(&with_rows_as_height(&before_only.bytes(), 4).unwrap()).unwrap();
    assert_eq!(info.nodes.len(), 9);
}

#[test]
fn an_image_is_refused_when_its_rows_would_not_stay_apart() {
    let refusal = |model: Encoder| reason(with_rows_as_height(&model.bytes(), 4).unwrap_err());
    let base = Encoder::new(8);
    let with_conv = |attributes: Vec<Vec<u8>>| Encoder {
        conv_attributes: attributes,
        ..base.clone()
    };
    // A kernel higher than one row reads the neighbouring texts.
    let error = refusal(Encoder {
        conv_weight: vec![4, 3, 3, 3],
        conv_attributes: vec![ints_attribute("pads", &[1, 1, 1, 1])],
        ..base.clone()
    });
    assert!(
        error.contains("`conv`") && error.contains("[4, 3, 3, 3]"),
        "{error}"
    );
    let error = refusal(Encoder {
        conv_weight: vec![4, 3, 3],
        ..base.clone()
    });
    assert!(error.contains("[4, 3, 3]"), "{error}");
    for (attributes, expected) in [
        (
            vec![ints_attribute("kernel_shape", &[3, 3])],
            "kernel_shape is [3, 3]",
        ),
        (
            vec![ints_attribute("pads", &[1, 1, 1, 1])],
            "pads are [1, 1, 1, 1]",
        ),
        (
            vec![ints_attribute("pads", &[0, 1, 1, 1])],
            "pads are [0, 1, 1, 1]",
        ),
        (
            vec![ints_attribute("strides", &[2, 1])],
            "strides are [2, 1]",
        ),
        (
            vec![ints_attribute("dilations", &[2, 1])],
            "dilations are [2, 1]",
        ),
        (
            vec![string_attribute("auto_pad", "SAME_UPPER")],
            "auto_pad is `SAME_UPPER`",
        ),
        (
            vec![string_attribute("auto_pad", "VALID")],
            "auto_pad is `VALID`",
        ),
    ] {
        let error = refusal(with_conv(attributes));
        assert!(
            error.contains("would not keep the rows of an image apart"),
            "{error}"
        );
        assert!(error.contains(expected), "{error}");
    }
    // What moves along the width only is the encoder's own and is accepted.
    for attributes in [
        vec![
            ints_attribute("kernel_shape", &[1, 3]),
            ints_attribute("strides", &[1, 2]),
        ],
        vec![
            ints_attribute("dilations", &[1, 2]),
            ints_attribute("pads", &[0, 2, 0, 2]),
        ],
        vec![
            string_attribute("auto_pad", "NOTSET"),
            int_attribute("group", 1),
        ],
        Vec::new(),
    ] {
        with_rows_as_height(&with_conv(attributes).bytes(), 4).unwrap();
    }

    // The projection must be y = x W^T + b with one bias value per output.
    let with_gemm = |attributes: Vec<Vec<u8>>| Encoder {
        gemm_attributes: attributes,
        ..base.clone()
    };
    for attributes in [
        Vec::new(),
        vec![int_attribute("transB", 0)],
        vec![int_attribute("transB", 1), int_attribute("transA", 1)],
        vec![int_attribute("transB", 1), float_attribute("alpha", 0.5)],
        vec![int_attribute("transB", 1), float_attribute("beta", 2.0)],
    ] {
        let error = refusal(with_gemm(attributes));
        assert!(error.contains("not y = x W^T + b"), "{error}");
    }
    with_rows_as_height(
        &with_gemm(vec![
            int_attribute("transB", 1),
            int_attribute("transA", 0),
            float_attribute("alpha", 1.0),
            float_attribute("beta", 1.0),
        ])
        .bytes(),
        4,
    )
    .unwrap();
    for dims in [vec![1, 5], vec![5, 1], vec![4], vec![]] {
        let error = refusal(Encoder {
            gemm_bias: dims.clone(),
            ..base.clone()
        });
        assert!(
            error.contains("bias") && error.contains(&format!("{dims:?}")),
            "{error}"
        );
    }

    // Flatten at another axis does not give one row per text.
    for axis in [0, 2] {
        let error = refusal(Encoder {
            flatten_attributes: vec![int_attribute("axis", axis)],
            ..base.clone()
        });
        assert!(error.contains("Flatten node is not at axis 1"), "{error}");
    }
    with_rows_as_height(
        &Encoder {
            flatten_attributes: vec![int_attribute("axis", 1)],
            ..base.clone()
        }
        .bytes(),
        4,
    )
    .unwrap();
}
