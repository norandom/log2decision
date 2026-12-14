//! The encoder fields written to the run record.
//! Uses a synthetic session description.

use super::*;

// --- The run record ---------------------------------------------------------------------

fn info() -> SessionInfo {
    let placement = PlacementReport::parse(&report(["CPU", "NPU", "NPU", "NPU", "CPU"])).unwrap();
    SessionInfo {
        identity: l2d_core::EncoderIdentity {
            name: "csic".into(),
            revision: "099570ec739ce4d0548c2d15629e857cf516664f".into(),
            dimension: 128,
        },
        input_mode: InputMode::Payload,
        rows: 64,
        runtime_release: "1.9.0".into(),
        onnxruntime: "1.30.0".into(),
        runtime_source: "nuget".into(),
        runtime_dir: "runtime/ryzenai".into(),
        npu: ComputeAccelerator {
            instance_id: r"PCI\VEN_1022&DEV_17F0".into(),
            description: "NPU Compute Accelerator Device".into(),
            driver_version: "32.0.203.329".into(),
        },
        npu_match: NpuMatch::KnownDevice,
        driver_version: Some("32.0.203.329".into()),
        placement,
        executed: ExecutedNodes {
            on_provider: vec!["vitis_ai_ep_0".into()],
            elsewhere: vec![
                ("QuantizeLinear".into(), "CPUExecutionProvider".into()),
                ("DequantizeLinear".into(), "CPUExecutionProvider".into()),
            ],
        },
        cache_key: "099570ec739c-1.9.0-0123456789abcdef".into(),
        cache_folder: "runtime/cache/099570ec739c-1.9.0-0123456789abcdef".into(),
        compiled: false,
        open_seconds: 1.0,
        load_seconds: 0.25,
        session_seconds: 0.5,
        started_utc: "2026-11-13T10:11:11Z".into(),
        held_bytes: 4_409_856,
    }
}

#[test]
fn the_run_record_names_encoder_device_driver_runtime_rate_and_placement() {
    let stats = EncodeStats {
        texts: 25_608,
        images: 401,
        seconds: 1.6,
        write_seconds: 0.2,
        run_seconds: 1.3,
        read_seconds: 0.05,
    };
    let info = info();
    let record = info.run_record(&stats, 2_750);
    assert_eq!(record.kind, RunKind::Encode);
    assert_eq!(record.started_utc, "2026-11-13T10:11:11Z");
    assert_eq!(record.duration_ms, 2_750);
    assert_eq!(record.encoder.as_ref(), Some(&info.identity));
    assert_eq!(record.device, Some(Device::Npu));
    assert_eq!(record.driver_version.as_deref(), Some("32.0.203.329"));
    assert_eq!(record.logs_per_second, Some(25_608.0 / 1.6));
    let placement = record.placement.unwrap();
    assert_eq!((placement.npu_nodes, placement.cpu_nodes), (3, 2));
    assert_eq!(placement.source, PlacementSource::ProviderReport);
    assert!(record.inputs.is_empty() && record.seed.is_none());

    let settings = &record.settings;
    assert_eq!(settings["npu"]["matched_by"], "known_device_id");
    assert_eq!(settings["npu"]["instance_id"], r"PCI\VEN_1022&DEV_17F0");
    assert_eq!(settings["runtime"]["release"], "1.9.0");
    assert_eq!(settings["runtime"]["onnxruntime"], "1.30.0");
    assert_eq!(settings["runtime"]["source"], "nuget");
    assert_eq!(settings["input_mode"], "payload");
    assert_eq!(settings["session"]["rows_per_image"], 64);
    assert_eq!(settings["session"]["compiled_now"], false);
    assert_eq!(settings["session"]["held_bytes"], 4_409_856);
    assert_eq!(settings["placement"]["all_nodes"], 5);
    assert_eq!(
        settings["placement"]["cpu_operators"],
        serde_json::json!(["QuantizeLinear", "DequantizeLinear"])
    );
    assert_eq!(
        settings["placement"]["first_run_nodes_on_provider"],
        serde_json::json!(["vitis_ai_ep_0"])
    );
    assert_eq!(
        settings["placement"]["first_run_nodes_elsewhere"],
        serde_json::json!([
            "QuantizeLinear (CPUExecutionProvider)",
            "DequantizeLinear (CPUExecutionProvider)"
        ])
    );
    assert_eq!(settings["encoding"]["texts"], 25_608);
    assert_eq!(settings["encoding"]["images"], 401);

    // The record survives its JSON form, and the settings stay an object, so that the
    // caller can add the batch plan (requirement 12.3).
    let json = record.to_json().unwrap();
    assert_eq!(l2d_core::RunRecord::from_json(&json).unwrap(), record);
    assert!(record.settings.is_object());

    // A device matched by vendor only says so; no text encoded gives no rate.
    let vendor_only = SessionInfo {
        npu_match: NpuMatch::AmdVendorOnly,
        driver_version: None,
        ..info
    };
    let record = vendor_only.run_record(&EncodeStats::default(), 10);
    assert_eq!(record.settings["npu"]["matched_by"], "amd_vendor_only");
    assert_eq!(record.logs_per_second, None);
    assert_eq!(record.driver_version, None);
}
