//! The hardware test of task 2.7, the task's done-when on the device and the only test
//! of this binary: ignored, it runs on request, as the file doc of `main.rs` describes.

use super::*;

#[test]
#[ignore = "hardware test: needs the AMD runtime files and the NPU; run on request"]
fn the_fixture_is_encoded_on_the_npu_and_stored() {
    let Some(science) = std::env::var_os("L2D_SCIENCE_DIR")
        .filter(|value| !value.is_empty())
        .map(PathBuf::from)
        .filter(|dir| dir.is_dir())
    else {
        skip("L2D_SCIENCE_DIR does not name a directory (the published model of task 2.1)");
        return;
    };
    let work_dir = std::env::var_os("L2D_NPU_WORK_DIR")
        .filter(|value| !value.is_empty())
        .map(PathBuf::from)
        .unwrap_or_else(|| std::env::temp_dir().join("l2d-npu-work"));
    let project = work_dir.join("encode-store-project");
    std::fs::create_dir_all(&project)
        .unwrap_or_else(|error| panic!("creating {}: {error}", project.display()));
    let paths = ProjectPaths::new(plain(&project));
    println!(
        "{TAG}: scratch project {}; {} build",
        paths.root.display(),
        if cfg!(debug_assertions) {
            "DEBUG (timings mean nothing)"
        } else {
            "release"
        }
    );
    // The stores of an earlier run of this test.
    let _ = std::fs::remove_dir_all(paths.stores_dir());

    let file = |suffix: &str| read(&science.join(format!("{PUBLISHED_STEM}{suffix}")));
    let (model, float, table) = (file(".int8.onnx"), file(".f32.onnx"), file(".table.bin"));
    let record = read(&science.join("record.json"));
    let written = EncoderPackage::write(
        &paths,
        &PackageParts {
            name: "csic-science-2.1",
            arch: EncoderArch::V1,
            input_mode: InputMode::Payload,
            model_int8: &model,
            table: &table,
            training_record: &record,
            model_f32: Some(&float),
        },
    )
    .unwrap_or_else(|error| panic!("packaging the published model: {error}"));
    let package = EncoderPackage::open(&paths, written.package.dir())
        .unwrap_or_else(|error| panic!("{error}"));

    // NPU only: without the device or the runtime files there is no session, the reason
    // is the error's, and nothing is stored.
    let mut session = match EncoderSession::open(&package, &paths) {
        Ok(session) => session,
        Err(
            error @ (EncoderError::RuntimeMissing { .. } | EncoderError::NpuUnavailable { .. }),
        ) => {
            assert!(!paths.stores_dir().exists(), "nothing was stored");
            skip(&error.to_string());
            return;
        }
        Err(error) => panic!("{error}"),
    };
    let identity = session.info().identity.clone();
    let release = session.info().runtime_release.clone();
    let dimension = usize::from(identity.dimension);
    println!(
        "{TAG}: encoder {identity} open on the NPU; AMD Ryzen AI {release}; driver {}; {} of \
         {} nodes on the NPU",
        session
            .info()
            .driver_version
            .as_deref()
            .unwrap_or("unknown"),
        session.info().placement.npu_nodes,
        session.info().placement.all_nodes
    );

    let logs = fixture_logs();
    let rows = logs.len() as u64;
    let origin = VectorOrigin::made_under(&identity, &release);
    let mut store = Store::create(&paths, "fixture", origin).unwrap();
    assert_eq!(store.runtime_release(), Some(release.as_str()));
    assert_eq!(store.identity(), &identity);
    let mut budget = MemoryBudget::observe(&MemorySettings::default()).unwrap();

    // --- Encoded and stored. ---
    let report = encode_into_store(&mut session, &mut store, &logs, SOURCE, &mut budget)
        .unwrap_or_else(|error| panic!("{error}"));
    println!(
        "{TAG}: {} logs: {} encoded, {} added, {} repeated, {} skipped; {} truncated, {} \
         longer than the input, {} empty inputs; {} adds, {} bytes per row planned, {} bytes \
         held by the store per add",
        report.logs,
        report.encoded,
        report.added,
        report.repeated,
        report.skipped.len(),
        report.truncated,
        report.longer_than_input,
        report.empty_inputs,
        report.adds,
        report.plan.bytes_per_row,
        report.add_held_bytes
    );
    assert_eq!(
        (report.encoded, report.added, report.repeated),
        (rows, rows, 0)
    );
    assert!(report.skipped.is_empty());
    assert_eq!(store.len().unwrap(), rows);
    assert_eq!(session.stats().texts, rows);

    // What is stored is what the session gives the same texts, bit for bit.
    let texts: Vec<String> = logs.records().map(|record| record.text).collect();
    let borrowed: Vec<&str> = texts.iter().map(String::as_str).collect();
    let direct = session
        .encode(&borrowed)
        .unwrap_or_else(|error| panic!("{error}"));
    let first = stored(&store, origin);
    assert_eq!(first.len(), texts.len());
    let mut longest_off_unit = 0f64;
    let mut flag_counts = (0u64, 0u64, 0u64);
    for (((text, _, flags, vector), expected_text), encoded) in
        first.iter().zip(&texts).zip(&direct)
    {
        assert_eq!(text, expected_text);
        assert_eq!(vector.len(), dimension);
        let expected: Vec<u32> = encoded.vector.iter().map(|value| value.to_bits()).collect();
        assert_eq!(vector, &expected, "{text}");
        // The three flags are stored as the session reports them for the text.
        assert_eq!(
            *flags,
            (
                encoded.input.truncated,
                encoded.input.text_longer_than_input,
                encoded.input.empty
            ),
            "{text}"
        );
        flag_counts.0 += u64::from(flags.0);
        flag_counts.1 += u64::from(flags.1);
        flag_counts.2 += u64::from(flags.2);
        let length = vector
            .iter()
            .map(|bits| f64::from(f32::from_bits(*bits)).powi(2))
            .sum::<f64>()
            .sqrt();
        longest_off_unit = longest_off_unit.max((length - 1.0).abs());
    }
    assert!(longest_off_unit < 1e-5, "unit vectors: {longest_off_unit}");
    assert_eq!(
        flag_counts,
        (
            report.truncated,
            report.longer_than_input,
            report.empty_inputs
        ),
        "the stored flags are the ones the report counted"
    );
    println!(
        "{TAG}: the three flags are stored as the session reports them: {} truncated, {} \
         longer than the input, {} empty",
        flag_counts.0, flag_counts.1, flag_counts.2
    );
    println!(
        "{TAG}: {} stored vectors of dimension {dimension}, bit-identical to the session's \
         own; furthest from length 1: {longest_off_unit:.2e}",
        first.len()
    );

    // --- The same logs again: only the occurrences. ---
    let again = encode_into_store(&mut session, &mut store, &logs, SOURCE, &mut budget)
        .unwrap_or_else(|error| panic!("{error}"));
    assert_eq!((again.added, again.repeated), (0, rows));
    assert_eq!(store.len().unwrap(), rows);
    let second = stored(&store, origin);
    for (before, after) in first.iter().zip(&second) {
        assert_eq!(after.1, 2 * before.1, "{}", before.0);
        assert_eq!(
            (&after.0, after.2, &after.3),
            (&before.0, before.2, &before.3)
        );
    }
    println!("{TAG}: added again: 0 new logs, {rows} repeated, every count doubled");

    // --- A store of another runtime release refuses the session's vectors. ---
    let other_release = format!("{release}-other");
    let mut other = Store::create(
        &paths,
        "other-release",
        VectorOrigin::made_under(&identity, &other_release),
    )
    .unwrap();
    let encoded_before = session.stats().texts;
    let error = encode_into_store(&mut session, &mut other, &logs, SOURCE, &mut budget)
        .expect_err("a store of another runtime release");
    println!("{TAG}: refused: {error}");
    assert!(
        matches!(
            &*error.cause,
            FillCause::Store(StoreError::ReleaseMismatch { store, given, .. })
                if store.as_deref() == Some(other_release.as_str())
                    && given.as_deref() == Some(release.as_str())
        ),
        "{error}"
    );
    assert_eq!(session.stats().texts, encoded_before, "nothing was encoded");
    assert!(other.is_empty().unwrap());

    // --- Long texts: the flags of requirement 1.5 are stored as the session reports. ---
    // The fixture's texts are short. These are long in their payload, long before it,
    // and short; which flags that sets is the encoder's to say, and is not asserted.
    let long = LogsFrame::from_records(&[
        long_record(&format!("GET /long?q={}", "a".repeat(60_000)), 1),
        long_record(&format!("GET /{}?q=1", "p".repeat(60_000)), 2),
        long_record("GET /short?q=1", 3),
    ])
    .unwrap();
    let long_texts: Vec<String> = long.records().map(|record| record.text).collect();
    let borrowed: Vec<&str> = long_texts.iter().map(String::as_str).collect();
    let direct = session
        .encode(&borrowed)
        .unwrap_or_else(|error| panic!("{error}"));
    let mut long_store = Store::create(&paths, "long", origin).unwrap();
    let long_report = encode_into_store(&mut session, &mut long_store, &long, SOURCE, &mut budget)
        .unwrap_or_else(|error| panic!("{error}"));
    assert_eq!(long_report.added, 3);
    for ((text, _, flags, vector), encoded) in stored(&long_store, origin).iter().zip(&direct) {
        assert_eq!(
            *flags,
            (
                encoded.input.truncated,
                encoded.input.text_longer_than_input,
                encoded.input.empty
            ),
            "a text of {} bytes",
            text.len()
        );
        let expected: Vec<u32> = encoded.vector.iter().map(|value| value.to_bits()).collect();
        assert_eq!(vector, &expected, "a text of {} bytes", text.len());
        println!(
            "{TAG}: a text of {} bytes: stored truncated {}, text_longer_than_input {}, empty \
             {}, as the session reports",
            text.len(),
            flags.0,
            flags.1,
            flags.2
        );
    }

    // --- The run record. ---
    let mut record = session.finish();
    report.record(&store, &mut record).unwrap();
    assert_eq!(record.settings["runtime"]["release"], release.as_str());
    assert_eq!(
        record.settings["store"]["runtime_release"],
        release.as_str()
    );
    assert_eq!(record.settings["store"]["added"], rows);
    println!("{TAG}: run record:\n{}", record.to_json().unwrap());

    // --- The file itself records the session's runtime release. ---
    drop(store);
    let reopened = Store::open(&paths, "fixture").unwrap();
    assert_eq!(reopened.runtime_release(), Some(release.as_str()));
    assert_eq!(reopened.identity(), &identity);
    assert_eq!(stored(&reopened, origin), second);
    println!(
        "{TAG}: opened again: the store records AMD Ryzen AI {release} and holds the same \
         {rows} logs, vectors and flags"
    );
    println!(
        "{TAG}: PASSED: {rows} fixture logs encoded on the NPU and stored under {identity}, \
         AMD Ryzen AI {release}"
    );
}
