//! NPU encoding of the tracked model fixture.
//! Compares observed output and session evidence.

use super::*;

#[test]
#[ignore = "hardware test: needs the AMD runtime files and the NPU; run on request"]
fn the_fixture_is_encoded_on_the_npu() {
    let Some(paths) = session_project(TAG) else {
        return;
    };
    let parts = common::Parts::spike();
    let written = EncoderPackage::write(
        &paths,
        &PackageParts {
            name: "spike-fixture",
            ..parts.parts()
        },
    )
    .unwrap_or_else(|error| panic!("{error}"));
    let package = written.package;
    let mut session = open(&package, &paths);
    assert_eq!(session.device(), Device::Npu);
    let info = session.info().clone();
    assert_eq!(
        (
            info.placement.npu_nodes,
            info.placement.cpu_nodes,
            info.placement.all_nodes
        ),
        (33, 2, 35),
        "all nodes but the input's QuantizeLinear and the output's DequantizeLinear on the NPU"
    );
    assert_eq!(
        info.placement.cpu_operators(),
        ["QuantizeLinear", "DequantizeLinear"]
    );
    // And the run itself, by ONNX Runtime's profile of the session's first run.
    assert!(!info.executed.on_provider.is_empty(), "{:?}", info.executed);
    assert_eq!(info.executed.npu_only(), Ok(()));
    // No profile is left behind in the cache directory.
    let left: Vec<String> = std::fs::read_dir(paths.runtime_cache_dir())
        .unwrap()
        .map(|entry| entry.unwrap().file_name().to_string_lossy().into_owned())
        .filter(|name| name.contains("first-run"))
        .collect();
    assert!(left.is_empty(), "profiles left behind: {left:?}");
    assert_eq!(info.rows, 64);
    assert_eq!(info.runtime_release, RuntimeManifest::expected().release);
    assert_eq!(info.held_bytes, 4_409_856);
    // The compiled model and its report are below the project's `runtime/cache/`.
    assert_eq!(
        info.cache_folder,
        paths.runtime_cache_dir().join(&info.cache_key)
    );
    assert!(info.cache_folder.join(REPORT_FILE).is_file());
    assert!(info.open_seconds < 30.0, "requirement 4.7");

    // 70 texts: one full image and one of six rows. Short and long payloads, a text
    // without payload, the empty text, a routing part longer than the input.
    let long_path = format!(
        "GET http://localhost:8080/{}/index.jsp?id=2",
        "tienda1/".repeat(40)
    );
    let mut texts: Vec<String> = (0..66)
        .map(|n| {
            format!(
                "GET http://localhost:8080/tienda1/publico/anadir.jsp?id={n}&nombre=Vino+Rioja&\
                 precio={}&cantidad={}&B1=A%F1adir+al+carrito",
                n * 7,
                "9".repeat(n * 5)
            )
        })
        .collect();
    texts.push(String::new());
    texts.push("Nov 13 10:02:11 host sshd[411]: Failed password for root".into());
    texts.push(long_path.clone());
    texts.push("POST http://localhost:8080/tienda1/login.jsp\nlogin=a' OR '1'='1&pwd=x".into());
    let refs: Vec<&str> = texts.iter().map(String::as_str).collect();
    let encoded = session
        .encode(&refs)
        .unwrap_or_else(|error| panic!("{error}"));
    assert_eq!(encoded.len(), 70);
    for (text, entry) in refs.iter().zip(&encoded) {
        assert_eq!(entry.vector.len(), 128);
        assert_eq!(entry.vector.len(), usize::from(info.identity.dimension));
        let length = length(&entry.vector);
        assert!(
            (length - 1.0).abs() < 1e-6,
            "the vector of {text:?} has length {length}"
        );
        assert_eq!(entry.input, package.codec().describe(text));
    }
    // The two flags of requirement 1.5 (payload mode, 256 bytes).
    let flags = |index: usize| {
        let input: TextInput = encoded[index].input;
        (input.truncated, input.text_longer_than_input, input.empty)
    };
    assert_eq!(flags(0), (false, false, false));
    assert_eq!(
        flags(65),
        (true, true, false),
        "a payload of over 256 bytes"
    );
    assert_eq!(flags(66), (false, false, true), "the empty text");
    assert_eq!(flags(67), (false, false, true), "no payload");
    assert_eq!(flags(68), (false, true, false), "a long routing part");
    assert_eq!(flags(69), (false, false, false));
    // Texts whose input is empty share one vector; other texts do not have it.
    assert_eq!(bits(&encoded[66].vector), bits(&encoded[67].vector));
    // A text has its vector in whatever call, row and company it comes.
    let again = session.encode(&[refs[69], refs[3]]).unwrap();
    assert_eq!(bits(&again[0].vector), bits(&encoded[69].vector));
    assert_eq!(bits(&again[1].vector), bits(&encoded[3].vector));
    let distinct: std::collections::HashSet<Vec<u32>> =
        encoded.iter().map(|entry| bits(&entry.vector)).collect();
    println!(
        "{TAG}: 70 fixture texts gave {} distinct vectors of 128 values, each of length 1 \
         (the spike model has random weights: its vectors lie close together)",
        distinct.len()
    );

    let stats = *session.stats();
    assert_eq!((stats.texts, stats.images), (72, 3));
    let record = session.finish();
    assert_eq!(record.kind, RunKind::Encode);
    assert_eq!(record.encoder.as_ref(), Some(&info.identity));
    assert_eq!(record.device, Some(Device::Npu));
    assert_eq!(record.driver_version, info.driver_version);
    assert!(
        record.driver_version.is_some(),
        "the driver version was not read"
    );
    let placement = record.placement.expect("the placement");
    assert_eq!((placement.npu_nodes, placement.cpu_nodes), (33, 2));
    assert_eq!(placement.source, PlacementSource::ProviderReport);
    assert!(record.logs_per_second.is_some_and(|rate| rate > 0.0));
    assert_eq!(record.settings["runtime"]["release"], "1.9.0");
    assert_eq!(record.settings["npu"]["matched_by"], "known_device_id");
    println!(
        "{TAG}: run record:\n{}",
        record.to_json().unwrap_or_else(|error| panic!("{error}"))
    );
}
