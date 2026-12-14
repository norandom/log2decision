//! Session refusal when compiled-cache evidence is missing or damaged.
//! Both tests run on request with the NPU and published model.

use super::*;

/// The placement is read from the report in the cache folder. A folder that holds a
/// compiled model and no report must not give a session: nothing would show that the
/// model runs on the NPU.
#[test]
#[ignore = "hardware test: needs the AMD runtime files and the NPU; run on request"]
fn a_compiled_model_without_its_report_gives_no_session() {
    let Some(paths) = session_project(TAG) else {
        return;
    };
    let parts = common::Parts::spike();
    let package = EncoderPackage::write(
        &paths,
        &PackageParts {
            name: "spike-fixture",
            ..parts.parts()
        },
    )
    .unwrap_or_else(|error| panic!("{error}"))
    .package;
    let first = open(&package, &paths);
    let folder = first.info().cache_folder.clone();
    let report = folder.join(REPORT_FILE);
    drop(first);
    std::fs::remove_file(&report).unwrap_or_else(|error| panic!("{error}"));

    let outcome = EncoderSession::open(&package, &paths);
    match &outcome {
        Ok(session) => println!(
            "{TAG}: without the report the provider wrote a new one: compiled now: {}, {} of {} \
             nodes on the NPU",
            session.info().compiled,
            session.info().placement.npu_nodes,
            session.info().placement.all_nodes
        ),
        Err(error) => println!("{TAG}: without the report: {error}"),
    }
    match outcome {
        Ok(session) => {
            assert!(
                report.is_file(),
                "a session was opened without a placement report"
            );
            assert_eq!(session.info().placement.npu_nodes, 33);
        }
        Err(error) => {
            let shown = error.to_string();
            assert!(
                matches!(error, l2d_encoder::EncoderError::NpuUnavailable { .. })
                    && shown.contains(&folder.display().to_string())
                    && shown.contains("remove the folder"),
                "{shown}"
            );
            // What the message says to do works: without the folder the provider
            // compiles again and the session opens.
            std::fs::remove_dir_all(&folder).unwrap_or_else(|error| panic!("{error}"));
            let again = open(&package, &paths);
            assert!(again.info().compiled && report.is_file());
        }
    }
}

/// The report in a cache folder is the report of the compilation that filled it. What
/// if the compiled model beside it is damaged or gone: does the provider compile again
/// (and write a new report), fail, or run the model somewhere else under the old report?
#[test]
#[ignore = "hardware test: needs the AMD runtime files and the NPU; run on request"]
fn a_damaged_cache_folder_does_not_give_a_session_off_the_npu() {
    let Some(paths) = session_project(TAG) else {
        return;
    };
    let parts = common::Parts::spike();
    let package = EncoderPackage::write(
        &paths,
        &PackageParts {
            name: "spike-fixture",
            ..parts.parts()
        },
    )
    .unwrap_or_else(|error| panic!("{error}"))
    .package;
    let texts: Vec<String> = (0..64)
        .map(|n| format!("GET /tienda1/publico/anadir.jsp?id={n}&precio={}", n * 31))
        .collect();
    let refs: Vec<&str> = texts.iter().map(String::as_str).collect();
    // Vectors and the seconds of 50 images.
    let measure = |session: &mut EncoderSession| {
        let vectors: Vec<Vec<u32>> = session
            .encode(&refs)
            .unwrap_or_else(|error| panic!("{error}"))
            .iter()
            .map(|entry| bits(&entry.vector))
            .collect();
        let started = Instant::now();
        for _ in 0..50 {
            session.encode(&refs).unwrap();
        }
        (vectors, started.elapsed().as_secs_f64())
    };
    // Start from a folder the provider fills now, whatever an earlier run left there.
    let key = provider_model(&package, &RuntimeManifest::expected().release)
        .unwrap_or_else(|error| panic!("{error}"))
        .cache_key;
    let _ = std::fs::remove_dir_all(paths.runtime_cache_dir().join(key));
    let mut first = open(&package, &paths);
    assert!(first.info().compiled);
    let folder = first.info().cache_folder.clone();
    let (right, seconds) = measure(&mut first);
    drop(first);
    let files: Vec<std::path::PathBuf> = std::fs::read_dir(&folder)
        .unwrap()
        .map(|entry| entry.unwrap().path())
        .collect();
    println!(
        "{TAG}: the cache folder holds {:?}; 50 images take {seconds:.3} s",
        files
            .iter()
            .map(|path| path.file_name().unwrap().to_string_lossy().into_owned())
            .collect::<Vec<_>>()
    );
    let compiled: Vec<&std::path::PathBuf> = files
        .iter()
        .filter(|path| path.file_name().unwrap() != REPORT_FILE)
        .collect();
    assert!(!compiled.is_empty(), "nothing but the report in the folder");

    for file in compiled {
        let name = file.file_name().unwrap().to_string_lossy().into_owned();
        let original = std::fs::read(file).unwrap();
        for (damage, content) in [
            ("removed", None),
            ("filled with zeros", Some(vec![0u8; original.len()])),
            (
                "cut to its first half",
                Some(original[..original.len() / 2].to_vec()),
            ),
        ] {
            match &content {
                None => std::fs::remove_file(file).unwrap(),
                Some(content) => std::fs::write(file, content).unwrap(),
            }
            match EncoderSession::open(&package, &paths) {
                Err(error) => {
                    let shown = error.to_string();
                    println!(
                        "{TAG}: {name} {damage}: no session: {}",
                        &shown[..shown.len().min(300)]
                    );
                }
                Ok(mut session) => {
                    let (vectors, took) = measure(&mut session);
                    println!(
                        "{TAG}: {name} {damage}: a session opened; provider compiled now: {}; \
                         vectors bit-identical to the undamaged folder's: {}; 50 images take \
                         {took:.3} s (undamaged {seconds:.3} s)",
                        session.info().compiled,
                        vectors == right
                    );
                    // A session that opened must be the model on the NPU: the provider
                    // compiled again and reported, or the damage did not matter. Either
                    // way the vectors are those of the NPU.
                    assert!(
                        vectors == right,
                        "{name} {damage}: a session opened and gives other vectors than the \
                         NPU's: it does not run the compiled model"
                    );
                }
            }
            // Back to an undamaged folder: the provider compiles anew.
            std::fs::remove_dir_all(&folder).unwrap();
            let fresh = open(&package, &paths);
            assert!(fresh.info().compiled);
        }
    }
}
