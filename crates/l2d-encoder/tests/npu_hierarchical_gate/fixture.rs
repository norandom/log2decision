//! Loading the published hierarchical fixture and its float data.
//! The fixture types and section banner live in the binary root.

use super::*;

/// Little-endian 32-bit floats of a file.
pub(super) fn floats(bytes: &[u8]) -> Vec<f32> {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|value| f32::from_le_bytes(*value))
        .collect()
}

pub(super) fn fixture() -> Option<Fixture> {
    let rig = Rig::prepare(TAG)?;
    let dir = directory_from(
        TAG,
        "L2D_HG_FIXTURE",
        "the fixture of `hg_run.py npu-fixture`",
    )?;
    let json: serde_json::Value =
        serde_json::from_slice(&read(&dir.join("layout.json"))).expect("layout.json");
    let number = |key: &str| json[key].as_u64().unwrap_or_else(|| panic!("layout.{key}")) as usize;
    let mut delimiter = [false; 256];
    for byte in json["delimiters"]
        .as_str()
        .expect("layout.delimiters")
        .bytes()
    {
        delimiter[usize::from(byte)] = true;
    }
    let layout = Layout {
        variant: json["variant"]
            .as_str()
            .expect("layout.variant")
            .to_string(),
        patcher: json["patcher"]
            .as_str()
            .expect("layout.patcher")
            .to_string(),
        setting: json["patcher_setting"].as_f64().unwrap_or(0.0),
        input_bytes: number("input_bytes"),
        patch_limit: number("patch_limit"),
        max_patch: number("max_patch_bytes"),
        stride: number("stride"),
        delimiter,
        table_width: number("table_width"),
        features: number("features"),
        dimension: number("dimension"),
        byte_rows: number("byte_rows"),
        patch_rows: number("patch_rows"),
        csic_texts: number("csic_texts"),
        logit_scale: json["logit_scale"].as_f64().map(|scale| scale as f32),
        line_positions: json["line_output"].as_str() == Some("positions"),
        exp_table: dir.join("exp-table.f64").is_file().then(|| {
            read(&dir.join("exp-table.f64"))
                .as_chunks::<16>()
                .0
                .iter()
                .map(|pair| {
                    let (a, b) = pair.split_at(8);
                    [
                        f64::from_le_bytes(a.try_into().unwrap()),
                        f64::from_le_bytes(b.try_into().unwrap()),
                    ]
                })
                .collect()
        }),
    };
    if let Some(table) = &layout.exp_table {
        assert_eq!(table.len(), 256, "exp-table.f64 holds 256 pairs");
    }
    let table = floats(&read(&dir.join("table.bin")));
    assert_eq!(table.len(), 256 * layout.table_width);
    let texts: Vec<Vec<u8>> = String::from_utf8(read(&dir.join("texts.jsonl")))
        .expect("texts.jsonl is UTF-8")
        .lines()
        .map(|line| {
            let text: String = serde_json::from_str(line).expect("a JSON string per line");
            let mut bytes = text.into_bytes();
            // Requirement 1.5: a line longer than the layout reads is cut at the byte.
            bytes.truncate(layout.input_bytes);
            bytes
        })
        .collect();
    assert_eq!(texts.len(), number("texts"));
    println!(
        "{TAG}: variant {}, patcher {} (setting {}), {} texts ({} of CSIC), byte graph {} rows \
         of {} bytes, line graph {} rows of {} patches",
        layout.variant,
        layout.patcher,
        layout.setting,
        texts.len(),
        layout.csic_texts,
        layout.byte_rows,
        layout.input_bytes,
        layout.patch_rows,
        layout.patch_limit
    );
    Some(Fixture {
        byte_model: read(&dir.join("byte.int8.onnx")),
        line_model: read(&dir.join("line.int8.onnx")),
        rig,
        dir,
        layout,
        table,
        texts,
    })
}
