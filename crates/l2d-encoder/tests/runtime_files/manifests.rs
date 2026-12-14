//! The manifest section, covering parsing and release agreement.
//! Tests the tracked manifests and README tables.

use super::*;

// --- The manifest -----------------------------------------------------------------------

#[test]
fn the_library_is_the_first_file_of_the_manifest_checked_against() {
    let dir = complete("library");
    assert_eq!(fast(&dir).unwrap().library, "onnxruntime.dll");
    assert_eq!(
        fast(&dir).unwrap().onnxruntime_dll(),
        dir.join("onnxruntime.dll")
    );

    let mut reordered = manifest();
    reordered.files.swap(0, 1);
    let checked = RuntimeFiles::check_against(&reordered, &dir, CheckDepth::Fast).unwrap();
    assert_eq!(checked.library, "provider.dll");
    assert_eq!(checked.onnxruntime_dll(), dir.join("provider.dll"));

    let mut empty = manifest();
    empty.files.clear();
    assert!(matches!(
        RuntimeFiles::check_against(&empty, &dir, CheckDepth::Fast),
        Err(L2dError::InvalidInput { .. })
    ));
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn a_manifest_is_validated_when_parsed() {
    let good = serde_json::to_string(&manifest()).unwrap();
    assert_eq!(RuntimeManifest::parse(&good).unwrap(), manifest());

    let mut other_format = manifest();
    other_format.format = 2;
    let mut no_files = manifest();
    no_files.files.clear();
    let mut path_name = manifest();
    path_name.files[0].name = "..\\onnxruntime.dll".into();
    let mut bad_hash = manifest();
    bad_hash.files[0].sha256 = "ABC".into();
    let mut twice = manifest();
    twice.files[1].name = "ONNXRUNTIME.DLL".into();
    let mut broken_names = Vec::new();
    // Names that are not plainly a file of that name in the directory: a stream of
    // another file, names Windows changes (trailing dot or space), device names with or
    // without an extension, and characters that have a meaning in a path.
    for name in [
        "second.dll:stream",
        "onnxruntime.dll::$DATA",
        "C:onnxruntime.dll",
        "trailing.dll.",
        "trailing.dll ",
        "CON",
        "con.dll",
        "NUL.dll",
        "COM1.dll",
        "lpt9.txt.dll",
        "sub/onnxruntime.dll",
        "what?.dll",
        "star*.dll",
        "pipe|.dll",
        "tab\t.dll",
        ".",
        "..",
        "",
    ] {
        assert!(!l2d_encoder::runtime::is_plain_file_name(name), "{name:?}");
        let mut named = manifest();
        named.files[0].name = name.into();
        broken_names.push(named);
    }
    for name in [
        "onnxruntime.dll",
        "onnxruntime-genai.dll",
        "a b.dll",
        "CONSOLE.dll",
        "x.y.z",
    ] {
        assert!(l2d_encoder::runtime::is_plain_file_name(name), "{name:?}");
    }
    for broken in [other_format, no_files, path_name, bad_hash, twice]
        .into_iter()
        .chain(broken_names)
    {
        let text = serde_json::to_string(&broken).unwrap();
        let error = RuntimeManifest::parse(&text).unwrap_err();
        assert!(
            matches!(error, L2dError::InvalidInput { .. }),
            "{text}: {error:?}"
        );
    }
    assert!(matches!(
        RuntimeManifest::parse("{"),
        Err(L2dError::InvalidInput { .. })
    ));
}

/// The release the tool is built for is AMD Ryzen AI 1.9.0, and everything that names it
/// agrees: the feature of this crate, the manifests compiled in, the tracked manifests,
/// the API level of `ort`, and `runtime/README.md`.
#[test]
fn the_built_release_is_one_choice_that_everything_agrees_on() {
    let expected = RuntimeManifest::expected();
    // The feature `ryzenai-1-9` is on, or the crate would not have compiled.
    assert_eq!(expected.release, "1.9.0");
    // The manifests a directory may match: one per source of the built release.
    let built = vec![
        tracked_manifest("1.9.0", "wheel"),
        tracked_manifest("1.9.0", "nuget"),
    ];
    assert_eq!(RuntimeManifest::built(), built.as_slice());
    // No manifest is tracked that the tool does not compile in.
    let mut tracked: Vec<String> = std::fs::read_dir(workspace_root().join("runtime"))
        .unwrap()
        .map(|entry| entry.unwrap().file_name().into_string().unwrap())
        .filter(|name| name.ends_with(".manifest.json"))
        .collect();
    tracked.sort();
    assert_eq!(
        tracked,
        [
            "ryzenai-1.9.0.nuget.manifest.json",
            "ryzenai-1.9.0.wheel.manifest.json"
        ]
    );
    assert_eq!(expected, &built[0]);
    // The sources of a release differ in the hashes only: same release, same names, same
    // sizes, same file versions (the builds are the same, signed separately).
    for manifest in RuntimeManifest::built() {
        assert_eq!(manifest.release, expected.release);
        assert_eq!(manifest.onnxruntime, expected.onnxruntime);
        let shape = |manifest: &RuntimeManifest| -> Vec<(String, u64, String)> {
            manifest
                .files
                .iter()
                .map(|file| (file.name.clone(), file.bytes, file.version.clone()))
                .collect()
        };
        assert_eq!(shape(manifest), shape(expected));
    }
    let kinds: Vec<&str> = RuntimeManifest::built()
        .iter()
        .map(|manifest| manifest.source.kind.as_str())
        .collect();
    let mut distinct = kinds.clone();
    distinct.dedup();
    assert_eq!(kinds, distinct, "one manifest per source");

    // `ort` asks the runtime for the API level of the release's ONNX Runtime (1.NN.x).
    let minor: u32 = expected
        .onnxruntime
        .split('.')
        .nth(1)
        .unwrap()
        .parse()
        .unwrap();
    assert_eq!(
        ort::MINOR_VERSION,
        minor,
        "the `ort` API level and ONNX Runtime {} of AMD Ryzen AI {}",
        expected.onnxruntime,
        expected.release
    );

    let readme =
        std::fs::read_to_string(workspace_root().join("runtime").join("README.md")).unwrap();
    let stated: Vec<&str> = readme
        .lines()
        .filter(|line| line.starts_with("The tool is built for **AMD Ryzen AI "))
        .collect();
    assert_eq!(
        stated,
        vec![
            format!(
                "The tool is built for **AMD Ryzen AI {}** (ONNX Runtime {}).",
                expected.release, expected.onnxruntime
            )
            .as_str()
        ]
    );
}

/// Every tracked manifest has its table in `runtime/README.md`, and the tables say the
/// same as the manifests.
#[test]
fn the_tracked_manifests_agree_with_the_tables_of_the_readme() {
    let readme =
        std::fs::read_to_string(workspace_root().join("runtime").join("README.md")).unwrap();
    for (release, onnxruntime, kind, count, total) in [
        ("1.9.0", "1.30.0", "wheel", 5, 713_594_768u64),
        ("1.9.0", "1.30.0", "nuget", 5, 713_594_768u64),
    ] {
        let manifest = tracked_manifest(release, kind);
        assert_eq!(manifest.release, release);
        assert_eq!(manifest.onnxruntime, onnxruntime);
        assert_eq!(manifest.source.kind, kind);
        assert_eq!(manifest.files.len(), count);
        assert_eq!(manifest.files[0].name, "onnxruntime.dll");
        assert_eq!(manifest.total_bytes(), total);

        // The section of the release: from its heading to the next heading.
        let heading = format!("### AMD Ryzen AI {release}, {kind}");
        let section: Vec<&str> = readme
            .lines()
            .skip_while(|line| !line.starts_with(&heading))
            .skip(1)
            .take_while(|line| !line.starts_with('#'))
            .collect();
        assert!(!section.is_empty(), "no section {heading:?} in the README");
        // Rows of the table: | `name` | bytes | version | `sha256` |
        let rows: Vec<(String, u64, String, String)> = section
            .iter()
            .filter(|line| line.starts_with("| `") && line.contains(".dll`"))
            .map(|line| {
                let cells: Vec<&str> = line.trim_matches('|').split('|').map(str::trim).collect();
                assert_eq!(cells.len(), 4, "{line}");
                (
                    cells[0].trim_matches('`').to_string(),
                    cells[1].replace(',', "").parse().unwrap(),
                    cells[2].to_string(),
                    cells[3].trim_matches('`').to_string(),
                )
            })
            .collect();
        let manifest_rows: Vec<(String, u64, String, String)> = manifest
            .files
            .iter()
            .map(|file| {
                (
                    file.name.clone(),
                    file.bytes,
                    file.version.clone(),
                    file.sha256.clone(),
                )
            })
            .collect();
        assert_eq!(rows, manifest_rows, "{release} {kind}");
    }
    let wheel = tracked_manifest("1.9.0", "wheel");
    assert_eq!(wheel.source.package, "onnxruntime-vitisai");
    assert!(wheel.source.detail["index"].contains("/1.9.0/"));
    let nuget = tracked_manifest("1.9.0", "nuget");
    assert_eq!(nuget.source.package, "RyzenAI_Deployment");
    assert_eq!(nuget.source.version, "1.9.0");
    assert_eq!(
        nuget.source.detail["nupkg"],
        "RyzenAI_Deployment.1.9.0.nupkg"
    );
    assert_eq!(nuget.source.detail["nupkg_sha256"].len(), 64);
    assert_eq!(nuget.source.detail["nupkg_bytes"], "289269284");
    // The two sources of 1.9.0 have no hash in common.
    for (a, b) in wheel.files.iter().zip(&nuget.files) {
        assert_ne!(a.sha256, b.sha256, "{}", a.name);
    }
}

/// A runtime directory of another release is refused by the real check. The tool has the
/// manifests of its own release only, so what it can name depends on the directory:
/// without a record, the built release and every file that is not that release's (its
/// size against the expected one, or its hash, and each DLL the release does not have);
/// with a record, both releases.
#[test]
fn a_directory_of_another_release_is_refused() {
    let built = RuntimeManifest::expected();
    // The names and sizes of the six files of AMD Ryzen AI 1.8.0 (ONNX Runtime 1.27.0),
    // as a directory provisioned for it holds them. Their content does not matter:
    // nothing of a wrong size is read; the one file that has the size of the built
    // release's is refused by its hash.
    let other_files: [(&str, u64); 6] = [
        ("onnxruntime.dll", 24_030_800),
        ("onnxruntime_providers_shared.dll", 117_840),
        ("onnxruntime_providers_vitisai.dll", 465_488),
        ("onnxruntime_vitisai_ep.dll", 119_166_032),
        ("dyn_dispatch_core.dll", 158_389_328),
        ("aiecompiler_client.dll", 149_486_160),
    ];
    let dir = scratch("other-release-files");
    for (name, bytes) in other_files {
        let handle = std::fs::File::create(dir.join(name)).unwrap();
        handle.set_len(bytes).unwrap();
    }
    let reason = refusal(RuntimeFiles::check(&dir, CheckDepth::Fast));
    assert!(
        reason.contains(&format!(
            "does not hold the files of AMD Ryzen AI {} (ONNX Runtime {})",
            built.release, built.onnxruntime
        )),
        "{reason}"
    );
    for file in &built.files {
        let (_, found) = other_files
            .iter()
            .find(|(name, _)| *name == file.name)
            .unwrap();
        let stated = if *found == file.bytes {
            format!("{} has SHA-256 ", dir.join(&file.name).display())
        } else {
            format!(
                "{} has {found} bytes, the release has {} bytes",
                dir.join(&file.name).display(),
                file.bytes
            )
        };
        assert!(reason.contains(&stated), "{stated}: {reason}");
    }
    assert!(
        reason.contains(&format!(
            "{} is not part of the release",
            dir.join("aiecompiler_client.dll").display()
        )),
        "{reason}"
    );
    assert!(!dir.join(RECEIPT_FILE).exists());

    // With the record a check built for that release wrote, or provisioning did: both
    // releases are named.
    std::fs::write(
        dir.join(RECEIPT_FILE),
        serde_json::json!({
            "format": 1, "release": "1.8.0", "onnxruntime": "1.27.0",
            "written_by": "check", "files": [],
        })
        .to_string(),
    )
    .unwrap();
    let reason = refusal(RuntimeFiles::check(&dir, CheckDepth::Fast));
    for part in [
        built.release.as_str(),
        built.onnxruntime.as_str(),
        "1.8.0",
        "1.27.0",
    ] {
        assert!(reason.contains(part), "{part}: {reason}");
    }
    std::fs::remove_dir_all(&dir).unwrap();
}
