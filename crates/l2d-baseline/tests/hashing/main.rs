//! Character n-gram hashing (task 1.5; requirements 2.1, 2.4, 2.6).
//!
//! The pinned bucket indices and signs in these tests were derived outside Rust, with
//! arbitrary-precision integer arithmetic, from the published FNV-1a 64-bit constants:
//!
//! | n-gram | FNV-1a 64            | low 32 bits mod 65,536 | one bits in high 32 | sign |
//! |--------|----------------------|------------------------|---------------------|------|
//! | `a`    | `0xaf63dc4c8601ec8c` | 60556                  | 18                  | `+`  |
//! | `b`    | `0xaf63df4c8601f1a5` | 61861                  | 20                  | `+`  |
//! | `ab`   | `0x089c4407b545986a` | 39018                  | 10                  | `+`  |
//! | `aa`   | `0x089c4307b54596b7` | 38583                  | 11                  | `-`  |
//! | `aaa`  | `0xe71cbc19053f4da2` | 19874                  | 17                  | `-`  |
//! | `G`    | `0xaf63fa4c86021f86` | 8070                   | 19                  | `-`  |
//! | `E`    | `0xaf63f84c86021c20` | 7200                   | 18                  | `+`  |
//! | `T`    | `0xaf64094c86023903` | 14595                  | 14                  | `+`  |
//! | `GE`   | `0x09021307b59bf859` | 63577                  | 9                   | `-`  |
//! | `ET`   | `0x08fb5e07b596591c` | 22812                  | 16                  | `+`  |
//! | `GET`  | `0xea7e631998067e17` | 32279                  | 18                  | `+`  |

use std::collections::BTreeMap;
use std::process::Command;

use l2d_baseline::hashing::{
    CharHasher, DEFAULT_BUCKETS, DEFAULT_NGRAM_MAX, HashingError, HashingSettings, MAX_BUCKETS,
    RoutingMode, SparseRow, fnv1a_64,
};
use l2d_core::adapters::csic2010::split_routing;

// `process_probe` keeps its root path for the `--exact` call in
// `determinism::rows_of_a_child_process`.
mod determinism;
mod feature_rules;
mod routing;

const GET_TEXT: &str =
    "GET http://localhost:8080/tienda1/publico/anadir.jsp?id=2&nombre=Jam%F3n+Ib%E9rico&precio=85";
const POST_TEXT: &str = "POST http://localhost:8080/tienda1/publico/autenticar.jsp\nmodo=entrar&login=bob&pwd=' OR '1'='1";
const NO_PAYLOAD_TEXT: &str = "GET http://localhost:8080/tienda1/index.jsp";
/// Layout of the mini fixture: a space, not a line feed, before the body.
const FIXTURE_POST_TEXT: &str =
    "POST http://localhost:8080/tienda1/publico/autenticar.jsp modo=entrar&login=hugo&pwd=clave191";
const ODD_TEXT: &str = "\u{0}\u{1}\t\r\u{7f}\u{80}\u{ff}é\u{fffd}😀 ñ\u{0}\u{0}";

fn hasher(routing: RoutingMode) -> CharHasher {
    CharHasher::new(HashingSettings {
        routing,
        ..HashingSettings::default()
    })
    .expect("default settings with a routing mode are valid")
}

fn sample_texts() -> Vec<String> {
    vec![
        "a".to_string(),
        "ab".to_string(),
        "aaa".to_string(),
        GET_TEXT.to_string(),
        POST_TEXT.to_string(),
        NO_PAYLOAD_TEXT.to_string(),
        FIXTURE_POST_TEXT.to_string(),
        ODD_TEXT.to_string(),
        "?".to_string(),
        "\n".to_string(),
        "a?".to_string(),
        "?a".to_string(),
        "x?y?z\nw".to_string(),
        long_text(),
    ]
}

fn long_text() -> String {
    let mut text = String::from("POST http://localhost:8080/t/a.jsp\n");
    let mut state: u32 = 12345;
    while text.len() < 200_000 {
        // A fixed linear congruential sequence: varied bytes without randomness.
        state = state.wrapping_mul(1_103_515_245).wrapping_add(12_345);
        let c = char::from_u32(0x20 + (state >> 16) % 0x250).unwrap_or('?');
        text.push(if c == '\n' || c == '?' { '_' } else { c });
    }
    text
}

/// The feature rule written a second time, on an ordered map, for comparison.
fn reference_counts(
    bytes: &[u8],
    buckets: u32,
    ngram_max: usize,
    offset: u32,
    counts: &mut BTreeMap<u32, i64>,
) {
    for n in 1..=ngram_max {
        if bytes.len() < n {
            break;
        }
        for start in 0..=bytes.len() - n {
            let mut hash: u64 = 14_695_981_039_346_656_037;
            for &byte in &bytes[start..start + n] {
                hash ^= byte as u64;
                hash = hash.wrapping_mul(1_099_511_628_211);
            }
            let bucket = ((hash % (1u64 << 32)) % buckets as u64) as u32;
            let sign = if (hash >> 32).count_ones() & 1 == 0 {
                1
            } else {
                -1
            };
            *counts.entry(bucket + offset).or_insert(0) += sign;
        }
    }
}

fn reference_row(counts: &BTreeMap<u32, i64>) -> (Vec<u32>, Vec<f64>) {
    let kept: Vec<(u32, i64)> = counts
        .iter()
        .filter(|(_, count)| **count != 0)
        .map(|(index, count)| (*index, *count))
        .collect();
    let squares: i64 = kept.iter().map(|(_, count)| count * count).sum();
    let norm = (squares as f64).sqrt();
    (
        kept.iter().map(|(index, _)| *index).collect(),
        kept.iter().map(|(_, count)| *count as f64 / norm).collect(),
    )
}

fn reference(text: &str, settings: HashingSettings) -> (Vec<u32>, Vec<f64>) {
    let mut counts = BTreeMap::new();
    let n = settings.ngram_max as usize;
    let split = split_routing(text);
    match settings.routing {
        RoutingMode::Keep => reference_counts(text.as_bytes(), settings.buckets, n, 0, &mut counts),
        RoutingMode::Strip => reference_counts(
            split.payload.as_bytes(),
            settings.buckets,
            n,
            0,
            &mut counts,
        ),
        RoutingMode::Isolate => {
            reference_counts(
                split.payload.as_bytes(),
                settings.buckets,
                n,
                0,
                &mut counts,
            );
            reference_counts(
                split.routing.as_bytes(),
                settings.buckets,
                n,
                settings.buckets,
                &mut counts,
            );
        }
    }
    reference_row(&counts)
}

fn bits(row: &SparseRow) -> Vec<u64> {
    row.values().iter().map(|value| value.to_bits()).collect()
}

fn assert_row(row: &SparseRow, indices: &[u32], values: &[f64]) {
    assert_eq!(row.indices(), indices);
    let expected: Vec<u64> = values.iter().map(|value| value.to_bits()).collect();
    assert_eq!(bits(row), expected, "values differ: {:?}", row.values());
}

fn squared_norm(row: &SparseRow) -> f64 {
    row.values().iter().map(|value| value * value).sum()
}

// ---------------------------------------------------------------------------------------
// Bit-identical rows across processes.
// ---------------------------------------------------------------------------------------

const PROBE_VARIABLE: &str = "L2D_BASELINE_HASHING_PROBE";
const PROBE_MARKER: &str = "L2D_HASHING_ROW ";

/// Every sample row in every mode as text: indices and the bit patterns of the values.
fn probe_lines() -> Vec<String> {
    let mut lines = Vec::new();
    for routing in [RoutingMode::Keep, RoutingMode::Strip, RoutingMode::Isolate] {
        let hasher = hasher(routing);
        for (position, text) in sample_texts().iter().enumerate() {
            let row = hasher.row(text);
            let entries: Vec<String> = row
                .iter()
                .map(|(index, value)| format!("{index:x}:{:016x}", value.to_bits()))
                .collect();
            lines.push(format!("{routing:?} {position} [{}]", entries.join(",")));
        }
    }
    lines
}

/// Prints the probe rows when started as a child of
/// `determinism::rows_are_bit_identical_across_processes`; does nothing in a normal test run.
#[test]
fn process_probe() {
    if std::env::var_os(PROBE_VARIABLE).is_none() {
        return;
    }
    println!();
    for line in probe_lines() {
        println!("{PROBE_MARKER}{line}");
    }
}
