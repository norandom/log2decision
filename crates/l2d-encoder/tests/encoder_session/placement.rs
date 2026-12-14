//! The provider placement report and first-run profile.
//! Checks which nodes must be placed and run on the NPU.

use super::*;

// --- The placement rule -----------------------------------------------------------------

#[test]
fn the_placement_is_read_from_the_providers_report() {
    let placement = PlacementReport::parse(&report(["CPU", "NPU", "NPU", "NPU", "CPU"])).unwrap();
    assert_eq!(
        (
            placement.npu_nodes,
            placement.cpu_nodes,
            placement.all_nodes
        ),
        (3, 2, 5)
    );
    assert_eq!(
        placement.cpu_operators(),
        ["QuantizeLinear", "DequantizeLinear"]
    );
    assert_eq!(placement.cpu[0].inputs[0], "x");
    assert_eq!(placement.cpu[1].outputs, ["e"]);
    assert_eq!(placement.subgraphs, Some(1));
    let counts = placement.placement();
    assert_eq!((counts.npu_nodes, counts.cpu_nodes), (3, 2));
    assert_eq!(counts.source, PlacementSource::ProviderReport);

    for (bad, expected) in [
        ("not json", "not JSON"),
        ("{}", "nodeStat"),
        (
            r#"{"nodeStat": [{"opType": "Conv", "device": "GPU"}]}"#,
            "node 0",
        ),
        (r#"{"nodeStat": [{"opType": "Conv"}]}"#, "node 0"),
    ] {
        let error = PlacementReport::parse(bad).unwrap_err();
        assert!(error.contains(expected), "{bad}: {error}");
    }
}

#[test]
fn only_the_quantize_nodes_at_the_two_ends_may_be_on_the_cpu() {
    let check = |devices: [&str; 5]| {
        PlacementReport::parse(&report(devices))
            .unwrap()
            .npu_only(5, "x", "e")
    };
    // What the provider does with this architecture: the two ends on the CPU.
    assert_eq!(check(["CPU", "NPU", "NPU", "NPU", "CPU"]), Ok(()));
    // Fewer nodes on the CPU are still NPU only.
    assert_eq!(check(["NPU", "NPU", "NPU", "NPU", "CPU"]), Ok(()));
    assert_eq!(check(["NPU"; 5]), Ok(()));

    // The provider's compiler failed and the session runs on the CPU (task 2.12).
    let error = check(["CPU"; 5]).unwrap_err();
    assert!(
        error.contains("no node of the model is on the NPU"),
        "{error}"
    );
    // A convolution on the CPU.
    let error = check(["CPU", "NPU", "CPU", "NPU", "CPU"]).unwrap_err();
    assert!(
        error.contains("3 of 5 nodes are on the CPU") && error.contains("Conv (output `h`)"),
        "{error}"
    );
    // Quantize nodes on the CPU that are not at the ends: the same operators as the
    // ends, but inside the graph.
    let error = check(["CPU", "CPU", "NPU", "NPU", "CPU"]).unwrap_err();
    assert!(
        error.contains("DequantizeLinear (output `x_dq`)"),
        "{error}"
    );
    let error = check(["CPU", "NPU", "NPU", "CPU", "CPU"]).unwrap_err();
    assert!(error.contains("QuantizeLinear (output `h_q`)"), "{error}");

    // A report of another model: other names at the ends, or another number of nodes.
    let placement = PlacementReport::parse(&report(["CPU", "NPU", "NPU", "NPU", "CPU"])).unwrap();
    assert!(placement.npu_only(5, "input", "e").is_err());
    assert!(placement.npu_only(5, "x", "output").is_err());
    let error = placement.npu_only(35, "x", "e").unwrap_err();
    assert!(
        error.contains("lists 5 nodes") && error.contains("has 35"),
        "{error}"
    );
}

/// A profile in ONNX Runtime's shape: one event per executed node, among other events.
fn profile(nodes: &[(&str, &str)]) -> String {
    let mut events = vec![
        serde_json::json!({"cat": "Session", "name": "model_loading_array", "args": {}}),
        serde_json::json!({"cat": "Session", "name": "session_initialization", "args": {}}),
    ];
    for (index, (operator, provider)) in nodes.iter().enumerate() {
        // The time before a node's kernel runs is an event of its own and not a node.
        events.push(serde_json::json!({
            "cat": "Node", "name": format!("node_{index}_fence_before"),
            "args": {"op_name": operator},
        }));
        events.push(serde_json::json!({
            "cat": "Node", "name": format!("node_{index}_kernel_time"), "dur": 12,
            "args": {"op_name": operator, "provider": provider, "thread_scheduling_stats": ""},
        }));
    }
    events.push(serde_json::json!({"cat": "Session", "name": "SequentialExecutor::Execute"}));
    serde_json::Value::Array(events).to_string()
}

const CPU: &str = "CPUExecutionProvider";
const VITIS: &str = "VitisAIExecutionProvider";

#[test]
fn the_first_run_must_have_been_executed_by_the_npu_provider() {
    let read = |nodes: &[(&str, &str)]| ExecutedNodes::parse(&profile(nodes)).unwrap();
    // What a session on the NPU shows on the reference host (`final2-rows.log`): the
    // compiled part as one node of the provider, and the two ends through it as well.
    let on_npu = read(&[
        ("QuantizeLinear", VITIS),
        ("vitis_ai_ep_1", VITIS),
        ("DequantizeLinear", VITIS),
    ]);
    assert_eq!(
        on_npu.on_provider,
        ["QuantizeLinear", "vitis_ai_ep_1", "DequantizeLinear"]
    );
    assert!(on_npu.elsewhere.is_empty());
    assert_eq!(on_npu.npu_only(), Ok(()));
    // The two ends through another provider are a run on the NPU too.
    let ends_on_cpu = read(&[
        ("QuantizeLinear", CPU),
        ("vitis_ai_ep_0", VITIS),
        ("DequantizeLinear", CPU),
    ]);
    assert_eq!(ends_on_cpu.on_provider, ["vitis_ai_ep_0"]);
    assert_eq!(
        ends_on_cpu.elsewhere,
        [
            ("QuantizeLinear".to_string(), CPU.to_string()),
            ("DequantizeLinear".to_string(), CPU.to_string())
        ]
    );
    assert_eq!(ends_on_cpu.npu_only(), Ok(()));
    assert_eq!(read(&[("vitis_ai_ep_0", VITIS)]).npu_only(), Ok(()));
    assert_eq!(
        read(&[("vitis_ai_ep_0", VITIS), ("DequantizeLinear", CPU)]).npu_only(),
        Ok(())
    );

    // The session the reference host opened from a cache folder with a damaged
    // `context.json` and an intact report (`damage-1.log`, `final2-damage.log`): the
    // two ends through the provider, the model itself on the CPU provider.
    let fell_back = read(&[
        ("QuantizeLinear", VITIS),
        ("Transpose", CPU),
        ("QLinearConv", CPU),
        ("QLinearConv", CPU),
        ("QLinearConv", CPU),
        ("QLinearConv", CPU),
        ("QLinearConv", CPU),
        ("QLinearAveragePool", CPU),
        ("QLinearConv", CPU),
        ("Transpose", CPU),
        ("DequantizeLinear", VITIS),
    ]);
    let error = fell_back.npu_only().unwrap_err();
    assert!(
        error.contains("2 node(s) through VitisAIExecutionProvider")
            && error.contains("9 through other providers")
            && error.contains("QLinearConv (CPUExecutionProvider)"),
        "{error}"
    );
    // The provider ran nothing but the two ends, and nothing ran elsewhere: no
    // compiled part was executed.
    let only_ends = read(&[("QuantizeLinear", VITIS), ("DequantizeLinear", VITIS)]);
    assert!(only_ends.npu_only().is_err());
    // Every node on the CPU provider.
    let on_cpu = read(&[
        ("QuantizeLinear", CPU),
        ("Conv", CPU),
        ("AveragePool", CPU),
        ("DequantizeLinear", CPU),
    ]);
    let error = on_cpu.npu_only().unwrap_err();
    assert!(
        error.contains("0 node(s) through VitisAIExecutionProvider")
            && error.contains("4 through other providers")
            && error.contains("Conv (CPUExecutionProvider)"),
        "{error}"
    );
    // The provider ran a part, another provider ran more than the two ends.
    for nodes in [
        &[
            ("QuantizeLinear", CPU),
            ("vitis_ai_ep_0", VITIS),
            ("Conv", CPU),
            ("DequantizeLinear", CPU),
        ][..],
        &[
            ("QuantizeLinear", CPU),
            ("vitis_ai_ep_0", VITIS),
            ("QuantizeLinear", CPU),
        ],
        &[
            ("DequantizeLinear", CPU),
            ("vitis_ai_ep_0", VITIS),
            ("DequantizeLinear", CPU),
        ],
    ] {
        assert!(read(nodes).npu_only().is_err(), "{nodes:?}");
    }
    // Nothing was run at all.
    assert!(read(&[]).npu_only().is_err());

    for (bad, expected) in [
        ("not json", "not JSON"),
        ("{}", "list of events"),
        (
            r#"[{"cat":"Node","name":"a_kernel_time","args":{}}]"#,
            "names no provider",
        ),
    ] {
        let error = ExecutedNodes::parse(bad).unwrap_err();
        assert!(error.contains(expected), "{bad}: {error}");
    }
}

#[test]
fn only_compiled_parts_and_the_two_ends_count_as_a_run_on_the_npu() {
    let read = |nodes: &[(&str, &str)]| ExecutedNodes::parse(&profile(nodes)).unwrap();
    // An operator of the graph executed through the Vitis AI provider is not a part the
    // provider compiled for the NPU: only its own `vitis_ai_ep_<n>` nodes are.
    let conv_alone = read(&[
        ("QuantizeLinear", VITIS),
        ("Conv", VITIS),
        ("DequantizeLinear", VITIS),
    ]);
    let error = conv_alone.npu_only().unwrap_err();
    assert!(
        error.contains("Conv (VitisAIExecutionProvider)") && error.contains("0 of them"),
        "{error}"
    );
    // Also beside a compiled part.
    let conv_beside = read(&[
        ("QuantizeLinear", VITIS),
        ("vitis_ai_ep_0", VITIS),
        ("Conv", VITIS),
        ("DequantizeLinear", VITIS),
    ]);
    let error = conv_beside.npu_only().unwrap_err();
    assert!(
        error.contains("Conv (VitisAIExecutionProvider)") && error.contains("1 of them"),
        "{error}"
    );
    // Several compiled parts are a run on the NPU.
    assert_eq!(
        read(&[
            ("QuantizeLinear", VITIS),
            ("vitis_ai_ep_0", VITIS),
            ("vitis_ai_ep_1", VITIS),
            ("DequantizeLinear", CPU),
        ])
        .npu_only(),
        Ok(())
    );
}

#[test]
fn a_node_on_an_unknown_provider_is_not_a_run_on_the_npu() {
    let read = |nodes: &[(&str, &str)]| ExecutedNodes::parse(&profile(nodes)).unwrap();
    // A node on a provider that is neither the Vitis AI provider nor the CPU provider is
    // refused, whatever its operator: also one of the two ends.
    for nodes in [
        &[
            ("QuantizeLinear", "DmlExecutionProvider"),
            ("vitis_ai_ep_0", VITIS),
            ("DequantizeLinear", CPU),
        ][..],
        &[
            ("QuantizeLinear", VITIS),
            ("vitis_ai_ep_0", VITIS),
            ("DequantizeLinear", "SomeOtherExecutionProvider"),
        ],
        &[
            ("vitis_ai_ep_0", VITIS),
            ("vitis_ai_ep_1", "DmlExecutionProvider"),
        ],
    ] {
        let error = read(nodes).npu_only().unwrap_err();
        assert!(error.contains("ExecutionProvider)"), "{nodes:?}: {error}");
    }
    let error = read(&[
        ("QuantizeLinear", "DmlExecutionProvider"),
        ("vitis_ai_ep_0", VITIS),
    ])
    .npu_only()
    .unwrap_err();
    assert!(
        error.contains("QuantizeLinear (DmlExecutionProvider)"),
        "{error}"
    );
}
