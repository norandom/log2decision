//! Windows file-version diagnostics and the on-request check.
//! The latter needs the real runtime directory.

use super::*;

// --- File versions (Windows) ------------------------------------------------------------

/// The version of a real DLL is read, and a refusal names it: on a copy of a system
/// library, which is only read.
#[cfg(windows)]
#[test]
fn the_file_version_of_a_wrong_dll_is_named_in_the_refusal() {
    use l2d_encoder::runtime::file_version;

    let system = PathBuf::from(std::env::var_os("SystemRoot").expect("SystemRoot"))
        .join("System32")
        .join("version.dll");
    let dir = complete("file-version");
    let copy = dir.join("provider.dll");
    std::fs::copy(&system, &copy).unwrap();

    let version = file_version(&copy).expect("a system DLL has a version resource");
    let parts: Vec<&str> = version.split('.').collect();
    assert!(
        (3..=4).contains(&parts.len()) && parts.iter().all(|part| part.parse::<u32>().is_ok()),
        "{version}"
    );
    // The copy is read, not the file in `System32`: for files there Windows reports
    // another major and minor version to a program that does not declare the Windows
    // version it was built for (seen: 6.2.26100.1150 for the original, 10.0.26100.1150
    // for its copy).
    assert!(parts[0] == "10" || parts[0] == "6", "{version}");
    // Text is not a DLL, and a missing file has no version.
    assert_eq!(file_version(&dir.join("onnxruntime.dll")), None);
    assert_eq!(file_version(&dir.join("absent.dll")), None);

    // A file of another release: its version against the manifest's.
    let reason = refusal(fast(&dir));
    assert!(
        reason.contains(&format!(
            "it reports file version {version}, the release has 2.0.0: a file of another release"
        )),
        "{reason}"
    );
    // The same version as the release's: a damaged file, not another release.
    let mut same_version = manifest();
    same_version.files[1].version = version.clone();
    let reason = refusal(RuntimeFiles::check_against(
        &same_version,
        &dir,
        CheckDepth::Fast,
    ));
    assert!(
        reason.contains(&format!(
            "it reports file version {version}, as the release does"
        )),
        "{reason}"
    );
    // A stray DLL is named with its version too.
    std::fs::write(&copy, FILES[1].1).unwrap();
    std::fs::copy(&system, dir.join("stray.dll")).unwrap();
    let reason = refusal(fast(&dir));
    assert!(
        reason.contains(&format!("it reports file version {version}")),
        "{reason}"
    );
    std::fs::remove_dir_all(&dir).unwrap();
}

// --- On request: the real directory -----------------------------------------------------

/// The real runtime directory (`L2D_RUNTIME_DIR`, default `runtime/ryzenai/` of the
/// workspace), with the time the checks take. In a directory without a record the first
/// check hashes everything and writes the record: the directory is written to.
///
/// ```text
/// cargo test -p l2d-encoder --test runtime_files -- --ignored --nocapture
/// ```
#[test]
#[ignore = "needs the AMD runtime files and may write the record; run on request"]
fn the_real_runtime_directory_passes_and_the_checks_are_timed() {
    let dir = ProjectPaths::new(workspace_root())
        .runtime_files_dir(l2d_core::paths::runtime_dir_from_environment().as_deref());
    println!(
        "runtime_files: directory {} (record present: {})",
        dir.display(),
        dir.join(RECEIPT_FILE).exists()
    );

    let mut with_record = Vec::new();
    for _ in 0..6 {
        let started = Instant::now();
        let checked = RuntimeFiles::check(&dir, CheckDepth::Fast)
            .unwrap_or_else(|error| panic!("fast check: {error}"));
        let elapsed = started.elapsed();
        assert_eq!(checked.release, RuntimeManifest::expected().release);
        println!(
            "runtime_files: fast check {elapsed:?}, source `{}`, hashed {}, record: {}",
            checked.source,
            checked.hashed.len(),
            checked.record.describe()
        );
        if matches!(
            checked.record,
            RecordState::Check | RecordState::Provisioning
        ) {
            with_record.push(elapsed);
        }
    }
    let started = Instant::now();
    let checked = RuntimeFiles::check(&dir, CheckDepth::Full)
        .unwrap_or_else(|error| panic!("full check: {error}"));
    let full = started.elapsed();
    assert_eq!(
        checked.hashed.len(),
        RuntimeManifest::expected().files.len()
    );
    let megabytes = RuntimeManifest::expected().total_bytes() as f64 / 1e6;
    println!(
        "runtime_files: full check {full:?} over {megabytes:.1} MB ({:.0} MB/s), release {} \
         (ONNX Runtime {})",
        megabytes / full.as_secs_f64(),
        checked.release,
        checked.onnxruntime
    );
    println!(
        "runtime_files: fast check with a record, lowest and highest of {}: {:?} and {:?}",
        with_record.len(),
        with_record.iter().min(),
        with_record.iter().max()
    );
    #[cfg(windows)]
    for file in &RuntimeManifest::expected().files {
        let reported = l2d_encoder::runtime::file_version(&dir.join(&file.name));
        println!(
            "runtime_files: {} reports file version {reported:?}, the manifest says {}",
            file.name, file.version
        );
        assert_eq!(reported.as_deref(), Some(file.version.as_str()));
    }
}
