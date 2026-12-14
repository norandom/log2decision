//! On-request export of vectors and metadata from the NPU.
//! Includes the output paths and checks used by the export.

use super::*;

fn export_dir() -> Option<PathBuf> {
    match std::env::var_os("L2D_EXPORT_DIR").filter(|value| !value.is_empty()) {
        Some(dir) => {
            let dir = PathBuf::from(dir);
            assert!(
                dir.parent().is_some() && dir.components().count() > 2,
                "L2D_EXPORT_DIR must not be a drive root: {}",
                dir.display()
            );
            std::fs::create_dir_all(&dir)
                .unwrap_or_else(|error| panic!("creating {}: {error}", dir.display()));
            Some(dir)
        }
        None => {
            skip(
                TAG,
                "L2D_EXPORT_DIR is not set (the directory the vector files go to)",
            );
            None
        }
    }
}

fn write_vectors(path: &Path, vectors: &[f32]) {
    let mut bytes = Vec::with_capacity(vectors.len() * 4);
    for value in vectors {
        bytes.extend_from_slice(&value.to_le_bytes());
    }
    std::fs::write(path, bytes).unwrap_or_else(|error| panic!("{}: {error}", path.display()));
}

fn write_lines(path: &Path, lines: &[serde_json::Value]) {
    let file =
        std::fs::File::create(path).unwrap_or_else(|error| panic!("{}: {error}", path.display()));
    let mut out = std::io::BufWriter::new(file);
    for line in lines {
        writeln!(out, "{line}").unwrap_or_else(|error| panic!("{}: {error}", path.display()));
    }
    out.flush()
        .unwrap_or_else(|error| panic!("{}: {error}", path.display()));
}

fn encode(session: &mut EncoderSession, texts: &[&str]) -> (Vec<f32>, Vec<TextInput>) {
    let dimension = session.info().identity.dimension as usize;
    let mut vectors = Vec::with_capacity(texts.len() * dimension);
    let mut flags = Vec::with_capacity(texts.len());
    session
        .encode_into(texts, &mut vectors, &mut flags)
        .unwrap_or_else(|error| panic!("{error}"));
    (vectors, flags)
}

fn checksum(vectors: &[f32]) -> f64 {
    vectors
        .iter()
        .enumerate()
        .map(|(at, value)| f64::from(*value) * (1.0 + (at % 97) as f64))
        .sum()
}

fn flag_fields(input: &TextInput) -> serde_json::Value {
    json!({
        "truncated": input.truncated,
        "text_longer_than_input": input.text_longer_than_input,
        "empty": input.empty,
        "part_bytes": input.part_bytes,
        "read_bytes": input.read_bytes,
    })
}

fn with(mut fields: serde_json::Value, more: serde_json::Value) -> serde_json::Value {
    let (Some(fields_map), Some(more)) = (fields.as_object_mut(), more.as_object()) else {
        panic!("two JSON objects");
    };
    for (key, value) in more {
        fields_map.insert(key.clone(), value.clone());
    }
    fields
}

#[test]
#[ignore = "hardware run: needs the AMD runtime files, the NPU and the trained model; run on request"]
fn the_vectors_of_csic_and_of_the_probes_are_written() {
    let Some(paths) = session_project(TAG) else {
        return;
    };
    let Some(science) = directory_from(TAG, "L2D_SCIENCE_DIR", "the published model of task 2.1")
    else {
        return;
    };
    let Some(out) = export_dir() else {
        return;
    };
    let package = published_package_in(&paths, &science);
    let logs = csic_logs();
    let probes = probes();
    let mut session =
        EncoderSession::open(&package, &paths).unwrap_or_else(|error| panic!("{error}"));
    let info = session.info().clone();
    let dimension = usize::from(package.identity().dimension);
    println!(
        "{TAG}: encoder {} ({} mode) on the NPU; AMD Ryzen AI {}, driver {}; placement {} of {} \
         nodes on the NPU; first run through the Vitis AI provider {:?}, elsewhere {:?}",
        info.identity,
        info.input_mode.as_str(),
        info.runtime_release,
        info.driver_version.as_deref().unwrap_or("unknown"),
        info.placement.npu_nodes,
        info.placement.all_nodes,
        info.executed.on_provider,
        info.executed.elsewhere
    );

    let texts: Vec<&str> = logs.iter().map(|log| log.text.as_str()).collect();
    let (vectors, flags) = encode(&mut session, &texts);
    assert_eq!(vectors.len(), logs.len() * dimension);
    let sum = checksum(&vectors);
    println!(
        "{TAG}: {} distinct CSIC texts, {dimension} values each; checksum {sum:.4} (tasks 2.12 \
         and 2.6: {PUBLISHED_CHECKSUM}); truncated {}, whole text longer than the input {}, \
         empty input {}",
        logs.len(),
        flags.iter().filter(|input| input.truncated).count(),
        flags
            .iter()
            .filter(|input| input.text_longer_than_input)
            .count(),
        flags.iter().filter(|input| input.empty).count()
    );
    assert_eq!(
        format!("{sum:.4}"),
        PUBLISHED_CHECKSUM,
        "these are not the vectors tasks 2.12 and 2.6 measured for the published model"
    );
    // A second pass gives the same bits: what is written does not depend on the pass.
    let (again, _) = encode(&mut session, &texts);
    let differing = vectors
        .chunks_exact(dimension)
        .zip(again.chunks_exact(dimension))
        .filter(|(a, b)| a.iter().zip(*b).any(|(x, y)| x.to_bits() != y.to_bits()))
        .count();
    println!("{TAG}: second pass over CSIC: {differing} vectors differ in any bit");
    assert_eq!(differing, 0);

    let lines: Vec<serde_json::Value> = logs
        .iter()
        .zip(&flags)
        .enumerate()
        .map(|(i, (log, input))| {
            with(
                json!({
                    "i": i,
                    "label": if log.bad { "bad" } else { "good" },
                    "group": log.group,
                }),
                with(flag_fields(input), json!({ "text": log.text })),
            )
        })
        .collect();
    write_vectors(&out.join("csic.f32"), &vectors);
    write_lines(&out.join("csic.jsonl"), &lines);

    let probe_texts: Vec<&str> = probes.iter().map(|probe| probe.text.as_str()).collect();
    let (probe_vectors, probe_flags) = encode(&mut session, &probe_texts);
    // The probes one at a time give the same bits as the probes together.
    let mut alone = Vec::new();
    for text in &probe_texts {
        alone.extend(encode(&mut session, &[text]).0);
    }
    let differing = probe_vectors
        .iter()
        .zip(&alone)
        .filter(|(a, b)| a.to_bits() != b.to_bits())
        .count();
    println!(
        "{TAG}: {} probe texts; encoded one at a time: {differing} values differ in any bit",
        probes.len()
    );
    assert_eq!(differing, 0);
    let lines: Vec<serde_json::Value> = probes
        .iter()
        .zip(&probe_flags)
        .enumerate()
        .map(|(i, (probe, input))| {
            with(
                json!({
                    "i": i,
                    "name": probe.name,
                    "kind": probe.kind,
                    "base": probe.base,
                    "relation": probe.relation,
                }),
                with(flag_fields(input), json!({ "text": probe.text })),
            )
        })
        .collect();
    write_vectors(&out.join("probes.f32"), &probe_vectors);
    write_lines(&out.join("probes.jsonl"), &lines);

    let record = json!({
        "task": "npu-log-decision 2.15",
        "encoder": info.identity.to_string(),
        "input_mode": info.input_mode.as_str(),
        "dimension": dimension,
        "device": "npu",
        "runtime_release": info.runtime_release.to_string(),
        "driver_version": info.driver_version,
        "placement": {
            "npu_nodes": info.placement.npu_nodes,
            "cpu_nodes": info.placement.cpu_nodes,
            "all_nodes": info.placement.all_nodes,
            "first_run_through_provider": format!("{:?}", info.executed.on_provider),
            "first_run_elsewhere": format!("{:?}", info.executed.elsewhere),
        },
        "csic": { "texts": logs.len(), "checksum": format!("{sum:.4}") },
        "probes": { "texts": probes.len() },
        "layout": "little-endian f32, `dimension` values per text, in the order of the .jsonl file",
    });
    let text = serde_json::to_string_pretty(&record).unwrap_or_else(|error| panic!("{error}"));
    std::fs::write(out.join("export.json"), text).unwrap_or_else(|error| panic!("{error}"));
    println!(
        "{TAG}: wrote csic.f32, csic.jsonl, probes.f32, probes.jsonl and export.json to {}",
        out.display()
    );
}
