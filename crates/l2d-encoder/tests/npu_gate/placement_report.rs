//! Default test for parsing the provider placement report.
//! Uses report text and opens no runtime session.

use super::*;

#[test]
fn the_placement_is_read_from_a_provider_report() {
    // The shape of the report of Ryzen AI 1.9 (`voe` 1.9.0), cut down to three nodes.
    let report = r#"{"deviceStat":[
        {"name":"all","nodeNum":3,"supportedOpType":["::Conv","::QuantizeLinear"]},
        {"name":"NPU","nodeNum":2,"supportedOpType":["::Conv"]},
        {"name":"VITIS_EP_CPU","nodeNum":1,"supportedOpType":["::QuantizeLinear"]}],
        "nodeStat":[
        {"opType":"QuantizeLinear","device":"CPU"},
        {"opType":"Conv","device":"NPU"},
        {"opType":"Conv","device":"NPU"}],
        "shapeInfo":[],"subgraphStat":[]}"#;
    assert_eq!(
        placement_from_report(report),
        Ok(Placement {
            npu_nodes: 2,
            cpu_nodes: 1,
            all_nodes: 3
        })
    );
    let cpu_only = r#"{"deviceStat":[{"name":"all","nodeNum":2},{"name":"VITIS_EP_CPU","nodeNum":2}],
        "nodeStat":[{"device":"CPU"},{"device":"CPU"}]}"#;
    assert_eq!(
        placement_from_report(cpu_only),
        Ok(Placement {
            npu_nodes: 0,
            cpu_nodes: 2,
            all_nodes: 2
        })
    );
    let disagreeing = r#"{"deviceStat":[{"name":"all","nodeNum":2},{"name":"NPU","nodeNum":2}],
        "nodeStat":[{"device":"NPU"},{"device":"CPU"}]}"#;
    assert!(placement_from_report(disagreeing).is_err());
    // The CPU total is checked as well: here `all` and `NPU` agree with the nodes, but
    // the two devices do not add up to the total.
    let cpu_total_wrong = r#"{"deviceStat":[{"name":"all","nodeNum":2},{"name":"NPU","nodeNum":1},
        {"name":"VITIS_EP_CPU","nodeNum":0}],
        "nodeStat":[{"device":"NPU"},{"device":"CPU"}]}"#;
    let error = placement_from_report(cpu_total_wrong).unwrap_err();
    assert!(error.contains("VITIS_EP_CPU Some(0)"), "{error}");
    let cpu_total_absent = r#"{"deviceStat":[{"name":"all","nodeNum":2},{"name":"NPU","nodeNum":1}],
        "nodeStat":[{"device":"NPU"},{"device":"CPU"}]}"#;
    assert!(placement_from_report(cpu_total_absent).is_err());
    // A device the parser does not know is named, not counted as CPU.
    let unknown_device = r#"{"deviceStat":[{"name":"all","nodeNum":2},{"name":"NPU","nodeNum":1},
        {"name":"VITIS_EP_CPU","nodeNum":1}],
        "nodeStat":[{"device":"NPU"},{"device":"GPU"}]}"#;
    let error = placement_from_report(unknown_device).unwrap_err();
    assert!(error.contains("unknown device `GPU`"), "{error}");

    // The profile: only executed nodes count, each under its provider.
    let profile = r#"[
        {"cat":"Session","name":"model_loading_uri","args":{}},
        {"cat":"Node","name":"a_fence_before","args":{"provider":"VitisAIExecutionProvider"}},
        {"cat":"Node","name":"a_kernel_time","args":{"provider":"VitisAIExecutionProvider"}},
        {"cat":"Node","name":"b_kernel_time","args":{"provider":"VitisAIExecutionProvider"}},
        {"cat":"Node","name":"c_kernel_time","args":{"provider":"CPUExecutionProvider"}},
        {"cat":"Session","name":"model_run","args":{}}]"#;
    let executed = executed_by_provider(profile).unwrap();
    assert_eq!(executed.get(VITIS_PROVIDER), Some(&2));
    assert_eq!(executed.get("CPUExecutionProvider"), Some(&1));
    assert_eq!(executed.len(), 2);
    assert!(executed_by_provider(r#"[{"cat":"Node","name":"a_kernel_time","args":{}}]"#).is_err());
    assert!(executed_by_provider("{}").is_err());
    assert!(placement_from_report(r#"{"deviceStat":[]}"#).is_err());
    assert!(placement_from_report(r#"{"nodeStat":[{"opType":"Conv"}],"deviceStat":[]}"#).is_err());
    assert!(placement_from_report("{}").is_err());
    assert!(placement_from_report("not json").is_err());
}
